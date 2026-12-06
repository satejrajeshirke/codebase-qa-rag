"""Runnable CLI example for CodebaseQA."""

from __future__ import annotations

from pathlib import Path
from .rag import CodebaseQA


def main() -> None:
    qa = CodebaseQA(chunk_lines=30, overlap=5)
    n_chunks = qa.index_directory(Path(__file__).resolve().parent.parent)
    result = qa.answer("How does index_directory compute idf?", top_k=2)
    print(f"Indexed {n_chunks} chunks.")
    print(result["answer"])
    print("Citations:", result["citations"])


if __name__ == "__main__":
    main()
