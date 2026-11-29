"""Metrics backing "preserving function/class boundaries, reducing context fragmentation/hallucinations".

1. Fragmentation: share of functions not contained whole in any single chunk, and share of
   chunk boundaries that fall inside a function.
2. Retrieval recall@k: does a top-k chunk contain the target function (strict = whole
   function in one chunk, lenient = any overlap)?
3. Hallucinated identifiers: names the generated code calls that exist nowhere in the
   repository, are not standard-library names, and are not defined in the generation.
   The allowlists are approximate, so flagged names are saved for manual audit. The same
   rule applies to every condition, so the *comparison* is fair even if absolute rates are rough.
"""
from __future__ import annotations

import builtins
import re
from collections import Counter

from phi2code.rag.chunkers import Chunk, Definition, parser


# ---------------------------------------------------------------- 1. fragmentation
def contains(c: Chunk, d: Definition) -> bool:
    return c.path == d.path and c.start_line <= d.start_line and c.end_line >= d.end_line


def overlaps(c: Chunk, d: Definition) -> bool:
    return c.path == d.path and c.start_line <= d.end_line and c.end_line >= d.start_line


def fragmentation(chunks: list[Chunk], defs: list[Definition], budget_lines_ok=None) -> dict:
    by_path: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_path.setdefault(c.path, []).append(c)
    funcs = [d for d in defs if d.kind == "function"]
    whole = [any(contains(c, d) for c in by_path.get(d.path, [])) for d in funcs]
    # functions small enough that a perfect chunker could keep them whole
    fits = [d for d in funcs if budget_lines_ok is None or budget_lines_ok(d)]
    whole_fit = [any(contains(c, d) for c in by_path.get(d.path, [])) for d in fits]
    cuts = 0
    for c in chunks:  # chunk ends strictly inside a function body
        if any(d.path == c.path and d.start_line <= c.end_line < d.end_line for d in funcs):
            cuts += 1
    pct_split = lambda ok: 100 * (1 - sum(ok) / len(ok)) if ok else None  # noqa: E731
    return {
        "functions": len(funcs),
        "functions_split_pct": pct_split(whole),
        "functions_that_fit": len(fits),
        "fitting_functions_split_pct": pct_split(whole_fit),
        "chunks": len(chunks),
        "chunk_ends_inside_function_pct": 100 * cuts / max(1, len(chunks)),
    }


# ---------------------------------------------------------------- 2. recall@k
def recall_at_k(index, queries: list[dict], defs_by_key: dict, ks=(1, 3, 5)) -> dict:
    """queries: [{"query", "path", "symbol"}]; defs_by_key[(path, symbol)] -> Definition."""
    strict = {k: 0 for k in ks}
    lenient = {k: 0 for k in ks}
    used = 0
    for q in queries:
        d = defs_by_key.get((q["path"], q["symbol"]))
        if d is None:
            continue
        used += 1
        hits = [c for c, _ in index.search(q["query"], k=max(ks))]
        for k in ks:
            strict[k] += any(contains(c, d) for c in hits[:k])
            lenient[k] += any(overlaps(c, d) for c in hits[:k])
    return {"queries": used,
            **{f"recall@{k}_whole_function": strict[k] / max(1, used) for k in ks},
            **{f"recall@{k}_any_overlap": lenient[k] / max(1, used) for k in ks}}


_DOC_LINE = re.compile(r"^\s*(//|/\*|\*|#)")


def doc_comment(src_lines: list[str], d: Definition) -> tuple[str, int, int]:
    """Comment block directly above a definition (or a Python docstring): (text, first, last line)."""
    i = d.start_line - 2
    last = i
    while i >= 0 and _DOC_LINE.match(src_lines[i]) and not src_lines[i].strip().startswith("#include"):
        i -= 1
    if i < last:
        text = "\n".join(src_lines[i + 1:last + 1])
        return text, i + 2, last + 1
    body = "\n".join(src_lines[d.start_line - 1:d.end_line])
    m = re.search(r'^\s*(?:"""|\'\'\')(.+?)(?:"""|\'\'\')', body.split(":", 1)[-1], re.S | re.M)
    if m:
        return m.group(1), 0, 0  # docstring: masked separately by the caller
    return "", 0, 0


def clean_comment(text: str) -> str:
    text = re.sub(r"\*/", " ", text)
    text = re.sub(r"^\s*(/\*\*?|\*|//+|#)", " ", text, flags=re.M)
    text = re.sub(r"\{@(?:code|link|linkplain|literal|value)\s+#?([^}]*)\}", r"\1", text)  # keep the word
    text = re.sub(r"@(?:param|throws|exception)\s+(?:\{[^}]*\}\s*)?[\w.<>]+", " ", text)  # tag + its name
    text = re.sub(r"@\w+", " ", text)  # @return, @since, ...
    text = re.sub(r"\{[\w.|<>\[\]*]+\}", " ", text)  # JSDoc {type}
    text = re.sub(r"</?\w+[^>]*>", " ", text)  # <p>, <code>, ...
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- 3. hallucinated identifiers
CPP_STD = """push_back emplace_back pop_back size begin end rbegin rend cbegin cend empty clear insert
erase find count at front back substr length c_str data append compare sort reverse max min swap
abs fabs sqrt pow floor ceil round to_string stoi stol stoll stod stof getline printf scanf puts
cout cin cerr endl memset memcpy strlen strcmp strcpy strcat malloc free exit time rand srand
make_pair make_shared make_unique move forward accumulate unique lower_bound upper_bound binary_search
fill iota transform for_each any_of all_of none_of count_if find_if remove remove_if replace
push pop top emplace resize reserve assign get first second tie next prev advance distance
isdigit isalpha isalnum isspace isupper islower toupper tolower atoi atof stringstream str
ignore good fail eof open close is_open read write seekg tellg localtime strftime difftime
mktime ctime asctime gmtime static_cast dynamic_cast reinterpret_cast const_cast sizeof typeid
vector string map set unordered_map unordered_set pair queue stack deque list array tuple
ifstream ofstream fstream ostringstream istringstream runtime_error exception invalid_argument
what system shared_ptr unique_ptr function optional value has_value value_or""".split()
JAVA_STD = """println print printf format equals equalsIgnoreCase hashCode toString compareTo
length charAt substring indexOf lastIndexOf contains startsWith endsWith isEmpty trim split
replace replaceAll toLowerCase toUpperCase toCharArray valueOf parseInt parseLong parseDouble
add addAll get set put putIfAbsent getOrDefault remove removeIf size clear containsKey
containsValue keySet values entrySet getKey getValue iterator hasNext next stream map filter
collect forEach reduce sorted sort asList of max min abs sqrt pow floor ceil round random
append insert reverse join getClass currentTimeMillis nanoTime arraycopy exit fill copyOf
toArray subList offer poll peek push pop isPresent orElse ifPresent Optional List ArrayList
HashMap HashSet LinkedList TreeMap Map Set Arrays Collections Math String StringBuilder
Integer Long Double Boolean Character Objects Exception RuntimeException IllegalArgumentException
IllegalStateException Scanner nextInt nextLine close requireNonNull isDigit isLetter
toList Collectors groupingBy counting joining mapToInt sum average orElseThrow count""".split()
JS_STD = """log error warn info push pop shift unshift slice splice concat join split map filter
reduce forEach find findIndex some every includes indexOf lastIndexOf keys values entries
assign freeze parse stringify toString toFixed parseInt parseFloat isNaN isArray from of
sort reverse fill flat flatMap trim trimStart trimEnd replace replaceAll toLowerCase
toUpperCase startsWith endsWith substring substr charAt charCodeAt padStart padEnd repeat
match test exec get set has delete add clear then catch finally resolve reject all race
setTimeout clearTimeout setInterval clearInterval require fetch json text max min abs floor
ceil round random sqrt pow now Object Array String Number Boolean Promise Map Set Date
Error TypeError RegExp JSON Math Symbol console module exports emit on once bind call apply
hasOwnProperty defineProperty getTime toISOString addEventListener querySelector""".split()
STD = {"cpp": set(CPP_STD), "java": set(JAVA_STD), "javascript": set(JS_STD),
       "python": set(dir(builtins)) | {"append", "extend", "pop", "get", "items", "keys", "values",
                                       "join", "split", "strip", "format", "startswith", "endswith",
                                       "lower", "upper", "replace", "update", "add", "sort", "copy"}}

_WRAP = {
    "cpp": ("void __w() {\n", ""), "java": ("class __W { void __w() {\n", "\n}"),
    "javascript": ("function __w() {\n", ""), "python": ("def __w():\n", ""),
}


def called_names(code_body: str, lang: str) -> list[str]:
    """Names of called functions/methods/constructors in a generated function body."""
    pre, post = _WRAP[lang]
    body = code_body
    if lang == "python":
        body = "\n".join("    " + line for line in code_body.splitlines())
    src = (pre + body + post).encode()
    names: list[str] = []

    def last_ident(n):
        t = src[n.start_byte:n.end_byte].decode("utf-8", "replace")
        return re.split(r"::|\.|->", t)[-1].split("<")[0].strip()

    def walk(n):
        t = n.type
        if lang == "cpp" and t == "call_expression":
            f = n.child_by_field_name("function")
            if f is not None:
                full = src[f.start_byte:f.end_byte].decode("utf-8", "replace")
                if not full.startswith("std::"):
                    names.append(last_ident(f))
        elif lang == "java" and t in ("method_invocation", "object_creation_expression"):
            f = n.child_by_field_name("name") or n.child_by_field_name("type")
            if f is not None:
                names.append(last_ident(f))
        elif lang == "javascript" and t in ("call_expression", "new_expression"):
            f = n.child_by_field_name("function") or n.child_by_field_name("constructor")
            if f is not None and f.type in ("identifier", "member_expression"):
                names.append(last_ident(f))
        elif lang == "python" and t == "call":
            f = n.child_by_field_name("function")
            if f is not None and f.type in ("identifier", "attribute"):
                names.append(last_ident(f))
        for c in n.children:
            walk(c)

    walk(parser(lang).parse(src).root_node)
    return [x for x in names if x and x != "__w"]


_DEFINED = re.compile(r"\b(?:auto|var|let|const|function|def|class|struct|lambda)\s+(\w+)|(\w+)\s*=\s*(?:\[|\(|lambda|function)")


def hallucinations(code_body: str, lang: str, repo_identifiers: set[str], prompt_text: str) -> dict:
    calls = called_names(code_body, lang)
    local = {a or b for a, b in _DEFINED.findall(code_body)}
    allowed = repo_identifiers | STD[lang] | local | set(re.findall(r"\w+", prompt_text))
    bad = [c for c in calls if c not in allowed]
    return {"calls": len(calls), "hallucinated": len(bad), "names": bad}


def summarize(rows: list[dict]) -> dict:
    calls = sum(r["calls"] for r in rows)
    bad = sum(r["hallucinated"] for r in rows)
    return {"generations": len(rows), "calls": calls, "hallucinated_calls": bad,
            "hallucinated_call_rate_pct": 100 * bad / max(1, calls),
            "generations_with_any_pct": 100 * sum(r["hallucinated"] > 0 for r in rows) / max(1, len(rows)),
            "top_flagged": Counter(n for r in rows for n in r["names"]).most_common(15)}
