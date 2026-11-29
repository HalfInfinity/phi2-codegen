"""Chunker + metric checks (needs tree-sitter-language-pack; no GPU, no embedder)."""
import pytest

pytest.importorskip("tree_sitter_language_pack")

from phi2code.rag.chunkers import ast_chunks, definitions, fixed_chunks  # noqa: E402
from phi2code.rag.metrics import called_names, fragmentation, hallucinations  # noqa: E402

CPP = b"""#include <vector>
using namespace std;

class Shelf {
public:
    int count() const { return n; }
    void add(int x) {
        items.push_back(x);
        n++;
    }
private:
    vector<int> items;
    int n = 0;
};

int total(const vector<int>& v) {
    int s = 0;
    for (int x : v) {
        s += x;
    }
    return s;
}
"""

JAVA = b"""class Bank {
    private int balance;
    public void deposit(int amt) {
        if (amt <= 0) throw new IllegalArgumentException("bad");
        balance += amt;
    }
    public int getBalance() { return balance; }
}
"""

JS = b"""export function area(r) {
  return Math.PI * r * r;
}
const perimeter = (r) => {
  return 2 * Math.PI * r;
};
class Circle { grow(k) { this.r *= k; } }
"""


def test_definitions_found():
    names = {(d.name, d.kind) for d in definitions(CPP, "cpp", "a.cpp")}
    assert {("Shelf", "class"), ("count", "function"), ("add", "function"), ("total", "function")} <= names
    js = {d.name for d in definitions(JS, "javascript", "a.js") if d.kind == "function"}
    assert js == {"area", "perimeter", "grow"}
    java = {d.name for d in definitions(JAVA, "java", "B.java") if d.kind == "function"}
    assert java == {"deposit", "getBalance"}


@pytest.mark.parametrize("budget", [120, 200, 400])
def test_ast_never_splits_functions_that_fit(budget):
    for src, lang, path in [(CPP, "cpp", "a.cpp"), (JAVA, "java", "B.java"), (JS, "javascript", "a.js")]:
        defs = definitions(src, lang, path)
        frag = fragmentation(ast_chunks(src, lang, path, budget, min_chars=0), defs,
                             lambda d: d.end_byte - d.start_byte <= budget - 80)  # leave room for header
        assert frag["fitting_functions_split_pct"] in (0.0, None), (lang, budget)  # None = nothing fits
        if budget == 400:
            assert frag["functions_that_fit"] > 0


def test_fixed_chunker_does_split_at_small_budget():
    defs = definitions(CPP, "cpp", "a.cpp")
    frag = fragmentation(fixed_chunks(CPP, "cpp", "a.cpp", 120), defs)
    assert frag["functions_split_pct"] > 0


def test_chunks_cover_all_lines():
    for fn in (ast_chunks, fixed_chunks):
        chunks = fn(CPP, "cpp", "a.cpp", 150)
        covered = {ln for c in chunks for ln in range(c.start_line, c.end_line + 1)}
        nonblank = {i + 1 for i, line in enumerate(CPP.decode().splitlines()) if line.strip()}
        assert nonblank <= covered, fn.__name__


def test_called_names_all_languages():
    assert set(called_names("  items.push_back(x); helper(y); std::sort(a, b);\n}\n", "cpp")) == {"push_back", "helper"}
    assert set(called_names("  list.add(x); Util.magic(y); new Foo();\n}", "java")) == {"add", "magic", "Foo"}
    assert set(called_names("  arr.map(f); doThing(1); new Widget();\n}\n", "javascript")) == {"map", "doThing", "Widget"}
    assert set(called_names("return len(xs) + helper(xs).run()", "python")) == {"len", "helper", "run"}


def test_hallucination_flags_only_unknown_names():
    repo = {"Shelf", "add", "count", "total"}
    body = "  int t = total(v);\n  vec.push_back(t);\n  makeReport(t);\n}\n"
    h = hallucinations(body, "cpp", repo, prompt_text="int f(vector<int> v) {")
    assert h["names"] == ["makeReport"] and h["calls"] == 3
