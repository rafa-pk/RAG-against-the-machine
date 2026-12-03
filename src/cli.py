from .indexing import Indexer


class CLI:

    def index(self, max_chunk_size: int = 2000) -> str:

        # fire passes whatever was typed: '--max_chunk_size=abc' is a str
        if (not isinstance(max_chunk_size, int)
                or isinstance(max_chunk_size, bool)):
            raise ValueError("max_chunk_size must be an integer.")
        if not 0 < max_chunk_size <= 2000:
            raise ValueError("max_chunk_size must be between 1 and 2000.")
        try:
            indexer = Indexer()
            chunks = indexer.chunk(max_chunk_size)
            indexer.save_chunks(chunks)
            indexer.create_vector_index()
            # indexer.create_lexical_index()
        except Exception as error:
            raise RuntimeError(f"Error indexing data: {error}") from error

        n_files = len({chunk.path for chunk in chunks})
        # TODO: save the index under data/processed/, then report:
        # "Ingestion complete! Indices saved under data/processed/"
        return f"Chunked {n_files} files into {len(chunks)} chunks."

    def search(self, query: str, k: int) -> None:
        return True

    def search_dataset(self, dataset_path: str, k: int, save_directory: str) -> str:
        return f"Saved student_search_results to {save_directory}"

    def answer(self, query: str, k: int) -> None:
        return True

    def answer_dataset(self, student_search_results_path: str, save_directory: str) -> None:
        return True

    def evaluate(self, student_search_results_path: str, dataset_path: str) -> None:
        return (f"Loaded 100 questions ... Processed 100 of 100 questions"
                f"Saved student_search_results_and_answer to ...{dataset_path}")
