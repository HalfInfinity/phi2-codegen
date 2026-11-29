"""Embed chunks and store/retrieve them with ChromaDB (cosine distance).

Template: Chroma quickstart + sentence-transformers. Project parts: chunk metadata
(path, line span, symbol, kind), exclusion of a target's own span during evaluation,
token-budgeted context assembly.

    python -m phi2code.rag.store --repo path/to/repo --chunker ast --db rag_db
"""
from __future__ import annotations

import argparse
from dataclasses import asdict

from phi2code.rag.chunkers import Chunk, chunk_repo

DEFAULT_EMBEDDER = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, name: str = DEFAULT_EMBEDDER, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.name = name
        self.model = SentenceTransformer(name, device=device, trust_remote_code="jina" in name)

    def docs(self, texts: list[str]):
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=False).tolist()

    def query(self, text: str):
        q = BGE_QUERY_PREFIX + text if "bge" in self.name else text
        return self.model.encode([q], normalize_embeddings=True).tolist()[0]


class CodeIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, name: str = "code", db: str | None = None):
        import chromadb

        client = chromadb.PersistentClient(path=db) if db else chromadb.EphemeralClient()
        try:
            client.delete_collection(name)
        except Exception:
            pass
        self.col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
        self.embedder, self.chunks = embedder, chunks
        for s in range(0, len(chunks), 256):
            part = chunks[s:s + 256]
            self.col.add(
                ids=[str(s + i) for i in range(len(part))],
                documents=[c.text for c in part],
                embeddings=self.embedder.docs([c.text for c in part]),
                metadatas=[{"path": c.path, "start_line": c.start_line, "end_line": c.end_line,
                            "kind": c.kind, "symbol": c.symbol[:500], "lang": c.lang} for c in part],
            )

    def search(self, query: str, k: int = 5, exclude: tuple[str, int, int] | None = None,
               max_distance: float | None = None) -> list[tuple[Chunk, float]]:
        """Top-k chunks; `exclude=(path, start, end)` drops chunks overlapping that span."""
        n = min(len(self.chunks), k + (25 if exclude else 0))
        res = self.col.query(query_embeddings=[self.embedder.query(query)], n_results=n)
        out = []
        for cid, dist in zip(res["ids"][0], res["distances"][0]):
            c = self.chunks[int(cid)]
            if exclude and c.path == exclude[0] and c.start_line <= exclude[2] and c.end_line >= exclude[1]:
                continue
            if max_distance is not None and dist > max_distance:
                continue
            out.append((c, dist))
            if len(out) == k:
                break
        return out


def build_context(hits: list[tuple[Chunk, float]], max_tokens: int = 800, tokenizer=None) -> str:
    """Concatenate retrieved chunks (best first) under a token budget."""
    count = (lambda t: len(tokenizer(t).input_ids)) if tokenizer else (lambda t: len(t) // 4)
    parts, used = [], 0
    for c, _ in hits:
        block = f"// File: {c.path} (lines {c.start_line}-{c.end_line})\n{c.text.rstrip()}\n"
        n = count(block)
        if used + n > max_tokens:
            break
        parts.append(block)
        used += n
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--chunker", choices=["ast", "fixed"], default="ast")
    ap.add_argument("--budget", type=int, default=1500, help="max characters per chunk")
    ap.add_argument("--db", default="rag_db")
    ap.add_argument("--embedder", default=DEFAULT_EMBEDDER)
    ap.add_argument("--query", default=None, help="optional: run one query after indexing")
    args = ap.parse_args()

    chunks, defs = chunk_repo(args.repo, args.chunker, args.budget)
    print(f"{len(chunks)} chunks, {len(defs)} definitions")
    idx = CodeIndex(chunks, Embedder(args.embedder), name=f"code_{args.chunker}", db=args.db)
    if args.query:
        for c, d in idx.search(args.query, k=3):
            print(f"{d:.3f}", asdict(c)["path"], c.start_line, c.end_line, c.symbol)


if __name__ == "__main__":
    main()
