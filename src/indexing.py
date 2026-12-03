from collections.abc import Iterator
from tqdm import tqdm
import os
from pathlib import Path
from .chunker import Chunker, Chunk
import sqlite3 as sql3
import chromadb
from sentence_transformers import SentenceTransformer


class Indexer:

    def _iter_repo(self, basepath: str) -> Iterator[Path]:

        INV_DIRS = {".git", ".github", "__pycache__", ".gemini", ".buildkite"}
        INCLUDE = {".py", ".md"}

        for root, dirs, files in os.walk(basepath):
            dirs[:] = [d for d in dirs if d not in INV_DIRS]
            for file in files:
                path = Path(root) / file
                if path.suffix in INCLUDE:
                    yield path

    def chunk(self, max_chunk_size: int) -> list[Chunk]:

        basepath = "data/raw/vllm-0.10.1"
        chunker = Chunker()
        chunks = []

        # listed first so tqdm knows the total and can show a progress bar
        files = list(self._iter_repo(basepath))
        for file in tqdm(files, desc="Chunking"):
            try:
                content = file.read_text(encoding="utf-8", errors="replace")
            except OSError as error:
                raise OSError(f"Failed to read file {file}") from error
            # repo-relative (data/raw/vllm-0.10.1/...), like dataset sources
            filepath = str(file)
            if file.suffix == ".py":
                chunks.extend(chunker.chunk_py_file(content, max_chunk_size, filepath))
            elif file.suffix == ".md":
                chunks.extend(chunker.chunk_md_file(content, max_chunk_size, filepath))
        return chunks

    def save_chunks(self, chunks: list[Chunk]) -> None:

        self.db = sql3.connect("data/processed/index.db")
        self.db.execute("CREATE TABLE IF NOT EXISTS chunks ("
                        "id INTEGER PRIMARY KEY,"
                        "hash TEXT,"
                        "file TEXT,"
                        "first_char INTEGER,"
                        "last_char INTEGER,"
                        "content TEXT,"
                        "context TEXT)")
        with self.db:
            self.db.execute("DELETE FROM chunks")
            self.db.executemany("INSERT INTO chunks (hash, file, first_char,"
                                "last_char, content, context)"
                                "VALUES (?, ?, ?, ?, ?, ?)",
                                [(chunk.hash, chunk.path,
                                  chunk.first_character_index,
                                  chunk.last_character_index,
                                  chunk.content, chunk.context)
                                 for chunk in chunks])

    def create_vector_index(self, batch_size=32) -> None:

        rows = self.db.execute("SELECT id, file, content, context FROM chunks ORDER BY id").fetchall()
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.vectordb = chromadb.PersistentClient(path="data/processed/chroma")

        try:
            self.vectordb.delete_collection("chunks")
        except Exception:
            pass
        collection = self.vectordb.create_collection("chunks", metadata={"hsnw:space": "cosine"})

        for i in tqdm(range(0, len(rows), batch_size), desc="Creating vector DB"):
            batch = rows[i:i + batch_size]
            texts = [f"{ctx}\n{content}" for _, _, ctx, content in batch]
            vectors = self.model.encode(texts, normalize_embeddings=True)
            collection.add(ids=[str(r[0]) for r in batch],
                           embeddings=vectors.tolist(),
                           metadatas=[{"file": r[1]} for r in batch])

# once the chunks have been made, lexical indexing and semantic embedding can start, caching is the last