from dataclasses import dataclass
from functools import cached_property
import ast
import re
import os
import hashlib


@dataclass
class Chunk:
    
    content: str
    path: str
    first_character_index: int
    last_character_index: int 
    context: str = ""

    @property
    def embed_context(self) -> str:
        return f"{self.context}\n{self.content}"

    @cached_property
    def hash(self) -> str:
        return hashlib.sha256(self.embed_context.encode()).hexdigest() 


Span = tuple[int, int]
Scope = tuple[str, ...]


class Chunker:

    def _init_chunk(self, text: str, span: Span, path: str,
                    scope: Scope = ()) -> Chunk:

        start, end = span
        return Chunk(text[start:end], path, start, end, " > ".join(scope))

    def _spans_between(self, text: str, start: int, end: int,
                       cuts: list[int]) -> list[Span]:
        spans: list[Span] = []
        prev = start
        for cut in cuts + [end]:
            if text[prev:cut].strip():
                spans.append((prev, cut))
                prev = cut
        if spans and prev < end:
            spans[-1] = (spans[-1][0], end)
        return spans

    def _is_heading(self, text: str, span: Span) -> bool:
        piece = text[span[0]:span[1]].strip()
        return re.fullmatch(r'#{1,4}\s+[^\n]*', piece) is not None

    def _merge(self, text: str, spans: list[Span],
               max_chunk_size: int) -> list[Span]:
        merged: list[Span] = []
        cur_start, cur_end = spans[0]
        last_start = cur_start
        
        for start, end in spans[1:]:
            if end - cur_start <= max_chunk_size:
                cur_end = end
            elif (last_start > cur_start
                  and self._is_heading(text, (last_start, cur_end))
                  and end - last_start <= max_chunk_size):
                merged.append((cur_start, last_start))
                cur_start, cur_end = last_start, end
            else:
                merged.append((cur_start, cur_end))
                cur_start, cur_end = start, end
            last_start = start
        merged.append((cur_start, cur_end))
        return merged

    def _find_fences(self, text: str) -> list[Span]:
        fence = re.compile(r'(?ms)^[ \t]*(```|~~~).*?^[ \t]*\1')
        return [(m.start(), m.end()) for m in fence.finditer(text)]

    def _outside_fences(self, cuts: list[int],
                        fences: list[Span]) -> list[int]:
        return [c for c in cuts if not any(s < c < e for s, e in fences)]

    def _split_md_file(self, text: str, start: int, end: int,
                       max_chunk_size: int, fences: list[Span],
                       level: int = 1) -> list[Span]:
        if end - start <= max_chunk_size:
            return [(start, end)]

        for lvl in range(level, 5):
            heading = re.compile(rf'(?m)^#{{{lvl}}}\s')
            cuts = [m.start() for m in heading.finditer(text, start, end)]
            cuts = self._outside_fences(cuts, fences)
            spans = self._spans_between(text, start, end, cuts)
            if len(spans) > 1:
                return self._merge(text, [
                    part for s, e in spans
                    for part in self._split_md_file(
                        text, s, e, max_chunk_size, fences, lvl + 1)
                ], max_chunk_size)
        
        for pattern, in_fences in ((r'\n\s*\n', False),
                                   (r'\n\s*\n', True),
                                   (r'\n', True)):
            cut_re = re.compile(pattern)
            cuts = [m.end() for m in cut_re.finditer(text, start, end)]
            if not in_fences:
                cuts = self._outside_fences(cuts, fences)
            spans = self._spans_between(text, start, end, cuts)
            if len(spans) > 1:
                return self._merge(text, [
                    part for s, e in spans
                    for part in self._split_md_file(
                        text, s, e, max_chunk_size, fences, 5)
                ], max_chunk_size)
        return [(i, min(i + max_chunk_size, end))
                for i in range(start, end, max_chunk_size)]

    def chunk_md_file(self, content: str, chunk_size: int, file: str) -> list[Chunk]:

        file_chunks = []

        if content.strip():
            fences = self._find_fences(content)
            spans = self._split_md_file(content, 0, len(content), chunk_size,
                                        fences)
            file_chunks = [self._init_chunk(content, span, file)
                           for span in spans]
        return file_chunks

    def _line(self, text: str, lines: list[int], n: int) -> str:
        
        end = lines[n] if n < len(lines) else len(text)
        return text[lines[n - 1]:end]

    def _py_children(self, node: ast.AST) -> list[ast.AST]:
        
        children: list[ast.AST] = []
        for field in ("body", "orelse", "handlers", "finalbody", "cases"):
            value = getattr(node, field, None)
            if isinstance(value, list):
                children.extend(value)
        return sorted(children, key=self._py_first_line)

    def _py_first_line(self, node: ast.AST) -> int:
        if isinstance(node, ast.match_case):
            return node.pattern.lineno
        decorators = getattr(node, "decorator_list", None)
        if decorators:
            # '@property' belongs to the def under it
            return min(d.lineno for d in decorators)
        return getattr(node, "lineno")

    def _py_last_line(self, node: ast.AST) -> int:
        if isinstance(node, ast.match_case):
            return node.body[-1].end_lineno or 0
        return getattr(node, "end_lineno")

    def _py_cut_line(self, text: str, lines: list[int], node: ast.AST,
                     floor: int) -> int:
        
        line = self._py_first_line(node)
        attached = re.compile(r'\s*(#|else\s*:|finally\s*:)')
        while (line - 1 > floor
               and attached.match(self._line(text, lines, line - 1))):
            line -= 1
        return line

    def _py_label(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.ClassDef):
            return f"class {node.name}"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return f"def {node.name}"
        return None

    def _merge_scoped(self, text: str, parts: list[tuple[Span, Scope]],
                      max_chunk_size: int) -> list[tuple[Span, Scope]]:
        merged: list[tuple[Span, Scope]] = []
        i = 0
        for start, end in self._merge(text, [span for span, _ in parts],
                                      max_chunk_size):
            scopes = []
            while i < len(parts) and parts[i][0][0] < end:
                scopes.append(parts[i][1])
                i += 1
            merged.append(((start, end), tuple(os.path.commonprefix(scopes))))
        return merged

    def _split_py_file(self, text: str, lines: list[int], start: int,
                       end: int, node: ast.AST | None, scope: Scope,
                       max_chunk_size: int) -> list[tuple[Span, Scope]]:
        if end - start <= max_chunk_size:
            return [((start, end), scope)]

        label = self._py_label(node) if node else None
        inner = scope + (label,) if label else scope
        children = self._py_children(node) if node else []
        if len(children) == 1:
            return self._split_py_file(text, lines, start, end, children[0],
                                       inner, max_chunk_size)

        cut_at: dict[int, ast.AST] = {}
        for prev, child in zip(children, children[1:]):
            line = self._py_cut_line(text, lines, child,
                                     self._py_last_line(prev))
            cut_at[lines[line - 1]] = child
        cuts = sorted(c for c in cut_at if start < c < end)
        spans = self._spans_between(text, start, end, cuts)
        if len(spans) > 1:
            return self._merge_scoped(text, [
                part for s, e in spans
                for part in self._split_py_file(
                    text, lines, s, e, cut_at.get(s, children[0]), inner,
                    max_chunk_size)
            ], max_chunk_size)
        cuts = [m.end() for m in re.compile(r'\n').finditer(text, start, end)]
        spans = self._spans_between(text, start, end, cuts)
        if len(spans) > 1:
            return self._merge_scoped(text, [
                part for s, e in spans
                for part in self._split_py_file(
                    text, lines, s, e, None, inner, max_chunk_size)
            ], max_chunk_size)
        return [((i, min(i + max_chunk_size, end)), inner)
                for i in range(start, end, max_chunk_size)]

    def chunk_py_file(self, content: str, chunk_size: int, file: str) -> list[Chunk]:

        file_chunks = []

        if content.strip():
            lines = [0] + [m.end() for m in re.finditer(r'\n', content)]
            try:
                tree: ast.AST | None = ast.parse(content)
            except (SyntaxError, ValueError):
                tree = None 
            parts = self._split_py_file(content, lines, 0, len(content), tree,
                                        (), chunk_size)
            file_chunks = [self._init_chunk(content, span, file, scope)
                           for span, scope in parts]
        return file_chunks