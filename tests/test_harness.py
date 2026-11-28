"""Local checks for the judge: sandbox, truncation, program assembly, pass@k.

These need g++, javac/java and node on PATH (no GPU). Prompts below mimic the
HumanEval-X / MultiPL-E formats.
"""
import shutil

import pytest

from phi2code import postprocess as pp
from phi2code.passk import pass_at_k
from phi2code.programs import humanevalx_program, multipl_e_program
from phi2code.sandbox import COMPILE_ERROR, FAILED, PASSED, execute

needs = {
    "cpp": pytest.mark.skipif(not shutil.which("g++"), reason="no g++"),
    "java": pytest.mark.skipif(not shutil.which("javac"), reason="no javac"),
    "js": pytest.mark.skipif(not shutil.which("node"), reason="no node"),
}

CPP_PROMPT = """/*
Return the sum of a vector. sum({1,2}) == 3
*/
#include<stdio.h>
#include<vector>
using namespace std;
int sum_vec(vector<int> v){
"""
CPP_TEST = """#undef NDEBUG
#include<assert.h>
int main(){
    assert (sum_vec({1,2,3}) == 6);
    assert (sum_vec({}) == 0);
}
"""
JAVA_PROMPT = """import java.util.*;
import java.lang.*;

class Solution {
    public int sumList(List<Integer> v) {
"""
JAVA_TEST = """public class Main {
    public static void main(String[] args) {
        Solution s = new Solution();
        if (s.sumList(Arrays.asList(1, 2, 3)) != 6) throw new AssertionError();
    }
}
"""
JS_PROMPT = """/* Sum of an array */
const sumArr = (v) => {
"""
JS_TEST = """const assert = require('node:assert');
assert.deepEqual(sumArr([1, 2, 3]), 6);
"""


# ------------------------------------------------------------------ truncation
def test_cpp_truncation_drops_trailing_main():
    gen = "    int s = 0; // }}} braces in comment\n    for (int x : v) s += x;\n    return s;\n}\n\nint main() { return 0; }\n"
    body = pp.truncate_balanced(CPP_PROMPT, gen, "cpp")
    assert body == "    int s = 0; // }}} braces in comment\n    for (int x : v) s += x;\n    return s;\n}\n"


def test_braces_in_strings_ignored():
    gen = '    printf("{{{");\n    char c = \'}\';\n    return 0;\n}\nextra'
    body = pp.truncate_balanced(CPP_PROMPT, gen, "cpp")
    assert body.rstrip().endswith("}") and "extra" not in body


def test_js_template_literal():
    gen = "  const s = `${v.map(x => { return x; }).length} }`;\n  return v.reduce((a, b) => a + b, 0);\n};\nconsole.log(1)"
    body = pp.truncate_balanced(JS_PROMPT, gen, "js")
    assert "console.log" not in body and "reduce" in body


def test_unfinished_generation_gets_closed():
    body = pp.truncate_balanced(JAVA_PROMPT, "        return 0;", "java")
    assert body.count("}") == 2  # closes method and class


def test_global_stop():
    gen = "    return 1;\n}\n```\nInstruct: something"
    assert "Instruct" not in pp.truncate_balanced(CPP_PROMPT, gen, "cpp")


# ------------------------------------------------------------------ sandbox end-to-end
@needs["cpp"]
def test_cpp_pass_fail_compile_error():
    good = pp.truncate_balanced(CPP_PROMPT, "    int s=0; for(int x: v) s+=x; return s;\n}\n", "cpp")
    wrong = pp.truncate_balanced(CPP_PROMPT, "    return 1;\n}\n", "cpp")
    broken = pp.truncate_balanced(CPP_PROMPT, "    return s\n}\n", "cpp")
    assert execute(humanevalx_program(CPP_PROMPT, good, CPP_TEST, "cpp"), "cpp").status == PASSED
    assert execute(humanevalx_program(CPP_PROMPT, wrong, CPP_TEST, "cpp"), "cpp").status == FAILED
    assert execute(humanevalx_program(CPP_PROMPT, broken, CPP_TEST, "cpp"), "cpp").status == COMPILE_ERROR


@needs["java"]
def test_java_pass_and_compile_error():
    good = pp.truncate_balanced(JAVA_PROMPT, "        int s = 0; for (int x : v) s += x; return s;\n    }\n}\n", "java")
    broken = pp.truncate_balanced(JAVA_PROMPT, "        return v.size()\n    }\n}\n", "java")
    assert execute(humanevalx_program(JAVA_PROMPT, good, JAVA_TEST, "java"), "java").status == PASSED
    assert execute(humanevalx_program(JAVA_PROMPT, broken, JAVA_TEST, "java"), "java").status == COMPILE_ERROR


@needs["js"]
def test_js_pass_and_fail():
    good = pp.truncate_balanced(JS_PROMPT, "  return v.reduce((a, b) => a + b, 0);\n}\n", "js")
    wrong = pp.truncate_balanced(JS_PROMPT, "  return 0;\n}\n", "js")
    assert execute(humanevalx_program(JS_PROMPT, good, JS_TEST, "js"), "js").status == PASSED
    assert execute(humanevalx_program(JS_PROMPT, wrong, JS_TEST, "js"), "js").status == FAILED


@needs["java"]
def test_multipl_e_java_needs_ea():
    # MultiPL-E style: tests close the method and the class themselves; asserts need -ea.
    prompt = "import java.util.*;\nclass Problem {\n    public static long add(long a, long b) {\n"
    tests = "    }\n    public static void main(String[] args) {\n    assert(add((2l), (3l)) == (5l));\n    }\n\n}\n"
    stops = ["\n    }\n"]
    good = pp.truncate_multipl_e("        return a + b;\n    }\n    // more", stops)
    wrong = pp.truncate_multipl_e("        return a - b;\n    }\n", stops)
    assert execute(multipl_e_program(prompt, good, tests), "java").status == PASSED
    assert execute(multipl_e_program(prompt, wrong, tests), "java").status == FAILED


@needs["java"]
@needs["cpp"]
def test_mbpp_balanced_java_and_cpp():
    from phi2code.programs import mbpp_balanced

    jp = "import java.util.*;\nclass Problem {\n    public static long add(long a, long b) {\n"
    jt = "    }\n    public static void main(String[] args) {\n    assert(add((2l), (3l)) == (5l));\n    }\n\n}\n"
    prog, train = mbpp_balanced(jp, "        return a + b;\n    }\n}\nclass Junk {}", jt, "java")
    assert execute(prog, "java").status == PASSED
    assert "Junk" not in train and train.count("}") == 2  # closes method + class, like HumanEval-X

    cp = "#include<assert.h>\n#include<bits/stdc++.h>\nlong add(long a, long b) {\n"
    ct = "}\nint main() {\n    auto candidate = add;\n    assert(candidate((2), (3)) == (5));\n}\n"
    prog, train = mbpp_balanced(cp, "    return a + b;\n}\nint main(){}", ct, "cpp")
    assert execute(prog, "cpp").status == PASSED and "main" not in train


# ------------------------------------------------------------------ pass@k
def test_pass_at_k_reference_values():
    assert pass_at_k(10, 3, 1) == pytest.approx(0.30)
    assert pass_at_k(10, 3, 5) == pytest.approx(1 - 21 / 252)
    assert pass_at_k(1, 1, 1) == 1.0 and pass_at_k(1, 0, 1) == 0.0
