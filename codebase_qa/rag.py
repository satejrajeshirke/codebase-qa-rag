"""Codebase indexing, retrieval, and grounded Q&A with file/line citations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Dict, Iterable, List, Sequence


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text.lower())


@dataclass
class CodeChunk:
    path: str
    start_line: int
    end_line: int
    content: str
    tokens: Counter[str]


@dataclass
class SearchHit:
    chunk: CodeChunk
    score: float

    @property
    def citation(self) -> str:
        return f"{self.chunk.path}#L{self.chunk.start_line}-L{self.chunk.end_line}"


class CodebaseQA:
    """Indexes source files into line-bounded chunks and answers queries with citations."""

    def __init__(self, chunk_lines: int = 40, overlap: int = 5) -> None:
        self.chunk_lines = chunk_lines
        self.overlap = overlap
        self.chunks: List[CodeChunk] = []
        self.idf: Dict[str, float] = {}

    def index_directory(
        self,
        root: str | Path,
        extensions: Sequence[str] = (".py", ".md", ".txt"),
    ) -> int:
        root_path = Path(root)
        self.chunks.clear()
        df: Counter[str] = Counter()

        for file_path in sorted(root_path.rglob("*")):
            if not file_path.is_file() or file_path.suffix not in extensions:
                continue
            if any(part.startswith(".") or part == "__pycache__" for part in file_path.parts):
                continue
            rel = str(file_path.relative_to(root_path)).replace("\\", "/")
            lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if not lines:
                continue

            step = max(1, self.chunk_lines - self.overlap)
            for idx in range(0, len(lines), step):
                block = lines[idx : idx + self.chunk_lines]
                text = "\n".join(block)
                toks = Counter(_tokenize(text))
                if not toks:
                    continue
                chunk = CodeChunk(
                    path=rel,
                    start_line=idx + 1,
                    end_line=idx + len(block),
                    content=text,
                    tokens=toks,
                )
                self.chunks.append(chunk)
                for term in toks.keys():
                    df[term] += 1

        n_docs = len(self.chunks) or 1
        self.idf = {
            term: math.log((n_docs + 1) / (freq + 1)) + 1.0
            for term, freq in df.items()
        }
        return len(self.chunks)

    def search(self, query: str, top_k: int = 3) -> List[SearchHit]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self.chunks:
            return []

        hits: List[SearchHit] = []
        for chunk in self.chunks:
            score = 0.0
            for qt in q_tokens:
                tf = chunk.tokens.get(qt, 0)
                if tf > 0:
                    score += (1.0 + math.log(tf)) * self.idf.get(qt, 1.0)
            if score > 0:
                hits.append(SearchHit(chunk=chunk, score=round(score, 4)))

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def answer(self, query: str, top_k: int = 3) -> Dict[str, object]:
        hits = self.search(query, top_k=top_k)
        if not hits:
            return {
                "query": query,
                "answer": "No relevant code found in the indexed repository.",
                "citations": [],
            }
        top = hits[0]
        preview = "\n".join(top.chunk.content.splitlines()[:6])
        return {
            "query": query,
            "answer": f"Top match in {top.citation} (score={top.score}):\n{preview}",
            "citations": [h.citation for h in hits],
        }
