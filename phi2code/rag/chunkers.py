"""Two chunkers with the same size budget, so the comparison is fair.

* `fixed_chunks`: line windows up to `budget` characters (the usual baseline).
* `ast_chunks`: Tree-sitter definitions (functions, methods, classes, namespaces) are kept
  whole. A container too large for the budget is split at its child definitions, each
  prefixed with the container's header line for context. A single function larger than
  the budget is split at statement boundaries (and counted as fragmented by the metrics,
  so the comparison stays honest). Code between definitions (includes, globals) is
  grouped into "module" chunks. Tiny neighbouring chunks are merged.

Templates: LlamaIndex `CodeSplitter` (split at syntax nodes, recurse on oversized ones).
Project parts: definition-aware recursion, header context, symbol table for the metrics.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

EXT_LANG = {
    ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".h": "cpp",
    ".java": "java", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".jsx": "javascript", ".py": "python",
}
SKIP_DIRS = {".git", "node_modules", "build", "dist", "out", "target", ".venv", "venv", "__pycache__"}

# node type -> kind
DEF_TYPES = {
    "cpp": {"function_definition": "function", "class_specifier": "class", "struct_specifier": "class",
            "namespace_definition": "namespace", "template_declaration": "template"},
    "java": {"class_declaration": "class", "interface_declaration": "class", "enum_declaration": "class",
             "record_declaration": "class", "method_declaration": "function",
             "constructor_declaration": "function"},
    "javascript": {"function_declaration": "function", "generator_function_declaration": "function",
                   "class_declaration": "class", "method_definition": "function",
                   "export_statement": "export", "lexical_declaration": "maybe_fn",
                   "variable_declaration": "maybe_fn"},
    "python": {"function_definition": "function", "class_definition": "class",
               "decorated_definition": "decorated"},
}
BODY_FIELDS = ("body",)
BODY_TYPES = {"declaration_list", "field_declaration_list", "class_body", "block", "compound_statement",
              "statement_block", "enum_body", "interface_body"}
NAME_TYPES = {"identifier", "field_identifier", "qualified_identifier", "destructor_name",
              "operator_name", "type_identifier", "property_identifier", "namespace_identifier"}


@dataclass
class Definition:
    name: str
    kind: str          # function | class | namespace
    path: str
    start_line: int    # 1-based, inclusive
    end_line: int
    start_byte: int
    end_byte: int
    parent: str = ""
    body_byte: int = -1  # where the body starts (signature = src[start_byte:body_byte])


@dataclass
class Chunk:
    text: str
    path: str
    start_line: int
    end_line: int
    kind: str          # function | class | namespace | module | function_part | fixed
    symbol: str = ""
    lang: str = ""
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------- tree-sitter helpers
_PARSERS: dict = {}


def parser(lang: str):
    if lang not in _PARSERS:
        from tree_sitter_language_pack import get_parser

        _PARSERS[lang] = get_parser(lang)
    return _PARSERS[lang]


def _text(node, src: bytes) -> str:
    return src[node.start_byte:node.end_byte].decode("utf-8", "replace")


def _first_name(node, src: bytes, depth: int = 0) -> str:
    if node is None or depth > 6:
        return ""
    if node.type in NAME_TYPES:
        return _text(node, src)
    for f in ("name", "declarator"):
        c = node.child_by_field_name(f)
        if c is not None:
            n = _first_name(c, src, depth + 1)
            if n:
                return n
    for c in node.named_children:
        if c.type in NAME_TYPES or c.type.endswith("declarator"):
            n = _first_name(c, src, depth + 1)
            if n:
                return n
    return ""


def _resolve(node, lang: str):
    """Return (definition_node_for_kind, kind, span_node) or None if `node` is not a definition."""
    kind = DEF_TYPES[lang].get(node.type)
    if kind is None:
        if lang == "cpp" and node.type == "declaration":  # `class Foo {...};` at top level
            t = node.child_by_field_name("type")
            if t is not None and t.type in ("class_specifier", "struct_specifier") and \
                    t.child_by_field_name("body") is not None:
                return t, "class", node
        return None
    if kind in ("template", "decorated", "export"):
        inner = next((c for c in node.named_children if _resolve(c, lang)), None)
        if inner is None:
            return None
        d, k, _ = _resolve(inner, lang)
        return d, k, node
    if kind == "maybe_fn":  # const f = () => {...}
        decl = next((c for c in node.named_children if c.type == "variable_declarator"), None)
        val = decl.child_by_field_name("value") if decl is not None else None
        if val is not None and val.type in ("arrow_function", "function_expression", "function", "class"):
            return decl, ("class" if val.type == "class" else "function"), node
        return None
    if kind == "class" and node.child_by_field_name("body") is None and lang == "cpp":
        return None  # forward declaration `class Foo;`
    return node, kind, node


def _body(defnode):
    b = defnode.child_by_field_name("body")
    if b is not None:
        return b
    if defnode.type == "variable_declarator":
        v = defnode.child_by_field_name("value")
        return _body(v) if v is not None else None
    return next((c for c in defnode.named_children if c.type in BODY_TYPES), None)


def definitions(src: bytes, lang: str, path: str) -> list[Definition]:
    """Symbol table: every function/method/class/namespace, including nested ones."""
    out: list[Definition] = []

    def walk(node, parent: str):
        for c in node.named_children:
            r = _resolve(c, lang)
            if r is None:
                walk(c, parent) if c.type in BODY_TYPES or c.type == "declaration" else None
                continue
            d, kind, span = r
            name = _first_name(d, src) or "<anon>"
            body = _body(d)
            bb = -1 if body is None else (body.start_byte if lang == "python" else body.start_byte + 1)
            out.append(Definition(name, kind, path, span.start_point[0] + 1, span.end_point[0] + 1,
                                  span.start_byte, span.end_byte, parent, bb))
            if body is not None:
                walk(body, f"{parent}::{name}" if parent else name)

    walk(parser(lang).parse(src).root_node, "")
    return out


# ---------------------------------------------------------------- chunkers
def _line_of(src: bytes, byte: int) -> int:
    return src.count(b"\n", 0, byte) + 1


def _split_lines(src: bytes, start: int, end: int, budget: int, path: str, lang: str,
                 kind: str, symbol: str = "", prefix: str = "") -> list[Chunk]:
    """Greedy line packing of src[start:end] into pieces <= budget chars."""
    chunks, buf, buf_start = [], [], start
    pos = start
    for line in src[start:end].splitlines(keepends=True):
        if buf and sum(map(len, buf)) + len(line) + len(prefix) > budget:
            text = b"".join(buf).decode("utf-8", "replace")
            if text.strip():
                a, b = _content_lines(src, buf_start, pos)
                chunks.append(Chunk(prefix + text, path, a, b, kind, symbol, lang, {"prefix": prefix}))
            buf, buf_start = [], pos
        buf.append(line)
        pos += len(line)
    text = b"".join(buf).decode("utf-8", "replace")
    if text.strip():
        a, b = _content_lines(src, buf_start, end)
        chunks.append(Chunk(prefix + text, path, a, b, kind, symbol, lang, {"prefix": prefix}))
    return chunks


def _content_lines(src: bytes, a: int, b: int) -> tuple[int, int]:
    """Line span of the non-whitespace content in src[a:b].

    Gap pieces between definitions start on the previous definition's last line (after its
    `}`) and end on the next one's first line (its indentation); counting those lines would
    make a chunk look like it overlaps/cuts a function it doesn't contain.
    """
    while a < b and src[a] in b" \t\r\n":
        a += 1
    while b > a and src[b - 1] in b" \t\r\n":
        b -= 1
    return _line_of(src, a), _line_of(src, max(a, b - 1))


def fixed_chunks(src: bytes, lang: str, path: str, budget: int = 1500) -> list[Chunk]:
    return [Chunk(c.text, c.path, c.start_line, c.end_line, "fixed", "", lang)
            for c in _split_lines(src, 0, len(src), budget, path, lang, "fixed")]


def _header(src: bytes, defnode, span) -> str:
    """Container signature (`class Foo : public Bar {`) used as context for split children."""
    body = _body(defnode)
    end = body.start_byte + 1 if body is not None else span.end_byte
    return src[span.start_byte:end].decode("utf-8", "replace").strip()


def ast_chunks(src: bytes, lang: str, path: str, budget: int = 1500, min_chars: int = 250) -> list[Chunk]:
    out: list[Chunk] = []

    def scope(node, start: int, end: int, prefix: str, parent: str):
        """Chunk the children of `node` that lie in [start, end)."""
        gap_start = start
        for c in node.named_children:
            if c.start_byte < start or c.end_byte > end:
                continue
            r = _resolve(c, lang)
            if r is None:
                continue
            if c.start_byte > gap_start:
                out.extend(_split_lines(src, gap_start, c.start_byte, budget, path, lang,
                                        "module", parent, prefix))
            emit(c, *r, prefix=prefix, parent=parent)
            gap_start = c.end_byte
        if end > gap_start:
            out.extend(_split_lines(src, gap_start, end, budget, path, lang, "module", parent, prefix))

    def emit(c, d, kind, span, prefix: str, parent: str):
        name = _first_name(d, src) or "<anon>"
        qual = f"{parent}::{name}" if parent else name
        text = src[span.start_byte:span.end_byte].decode("utf-8", "replace")
        # the header prefix is short context metadata: a definition that fits stays whole
        if len(text) <= budget:
            out.append(Chunk(prefix + text, path, span.start_point[0] + 1, span.end_point[0] + 1,
                             kind, qual, lang, {"prefix": prefix}))
            return
        body = _body(d)
        if body is None:
            out.extend(_split_lines(src, span.start_byte, span.end_byte, budget, path, lang, kind, qual, prefix))
            return
        hdr = prefix + f"// in {path}\n{_header(src, d, span)}\n    // ...\n"
        if kind in ("class", "namespace"):
            # signature/prelude before the body stays attached to the first piece via the header
            scope(body, body.start_byte + 1, body.end_byte - 1, hdr, qual)
            return
        # oversized function: split at statement boundaries; every piece carries the signature
        pieces, cur, cur_start = [], [], body.start_byte + 1
        for st in body.named_children:
            if cur and (st.end_byte - cur_start) + len(hdr) > budget:
                pieces.append((cur_start, cur[-1].end_byte))
                cur, cur_start = [], st.start_byte
            cur.append(st)
        if cur:
            pieces.append((cur_start, body.end_byte))
        for a, b in pieces:
            if b - a + len(hdr) > budget:  # one giant statement: fall back to lines
                out.extend(_split_lines(src, a, b, budget, path, lang, "function_part", qual, hdr))
            else:
                out.append(Chunk(hdr + src[a:b].decode("utf-8", "replace"), path, _line_of(src, a),
                                 _line_of(src, b - 1), "function_part", qual, lang, {"prefix": hdr}))

    root = parser(lang).parse(src).root_node
    scope(root, 0, len(src), "", "")
    return _merge_small(sorted(out, key=lambda c: c.start_line), budget, min_chars)


def _merge_small(chunks: list[Chunk], budget: int, min_chars: int) -> list[Chunk]:
    """Merge adjacent small *complete* chunks (never parts of a split function)."""
    merged: list[Chunk] = []
    for c in chunks:
        p = merged[-1] if merged else None
        if p and p.kind != "function_part" and c.kind != "function_part" \
                and (len(p.text) < min_chars or len(c.text) < min_chars) \
                and len(p.text) + len(c.text) + 1 <= budget and c.start_line >= p.end_line:
            pre = c.meta.get("prefix", "")
            # header already present if the previous piece came from the same scope
            add = c.text[len(pre):] if pre and pre == p.meta.get("tail_prefix") else c.text
            p.text = p.text.rstrip("\n") + "\n" + add
            p.meta["tail_prefix"] = pre
            p.end_line = c.end_line
            p.symbol = ", ".join(s for s in (p.symbol, c.symbol) if s)
            p.kind = "group" if p.kind != c.kind or p.kind == "group" else p.kind
            continue
        merged.append(Chunk(c.text, c.path, c.start_line, c.end_line, c.kind, c.symbol, c.lang,
                            {**c.meta, "tail_prefix": c.meta.get("prefix", "")}))
    return merged


# ---------------------------------------------------------------- repo walking
def iter_repo(root: str, langs: set[str] | None = None, exclude: list[str] | None = None):
    """Yield (relative_path, lang, source_bytes). `exclude` = fnmatch globs on the relative path."""
    from fnmatch import fnmatch

    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("."))
        for f in sorted(files):
            lang = EXT_LANG.get(os.path.splitext(f)[1].lower())
            if lang is None or (langs and lang not in langs):
                continue
            full = os.path.join(d, f)
            rel = os.path.relpath(full, root).replace("\\", "/")
            if exclude and any(fnmatch(rel, g) for g in exclude):
                continue
            if os.path.getsize(full) > 1_000_000:  # generated / minified
                continue
            with open(full, "rb") as fh:
                yield rel, lang, fh.read()


def chunk_repo(root: str, method: str, budget: int = 1500, langs=None):
    chunks, defs = [], []
    for rel, lang, src in iter_repo(root, langs):
        chunks += (ast_chunks if method == "ast" else fixed_chunks)(src, lang, rel, budget)
        defs += definitions(src, lang, rel)
    return chunks, defs
