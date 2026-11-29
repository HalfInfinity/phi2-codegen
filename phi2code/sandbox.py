"""Compile-and-run sandbox for C++ / Java / JavaScript programs.

This is the "judge" for both evaluation (pass@k) and DPO pair labelling.
Each program runs in a fresh temp dir with a wall-clock timeout; on Linux it also gets
CPU/memory rlimits. For extra isolation run the whole job inside Docker.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

CPP_STD = os.environ.get("PHI2CODE_CPP_STD", "c++17")
COMPILE_TIMEOUT = 60
RUN_TIMEOUT = 10

PASSED, COMPILE_ERROR, FAILED, TIMEOUT = "passed", "compile_error", "failed", "timeout"


@dataclass
class Result:
    status: str
    stderr: str = ""

    @property
    def passed(self) -> bool:
        return self.status == PASSED


def _limits():  # pragma: no cover - linux only
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))  # 2 GB address space
    resource.setrlimit(resource.RLIMIT_CPU, (RUN_TIMEOUT + 5, RUN_TIMEOUT + 5))
    os.setsid()


_NODE_ENV: dict | None = None


def _node_env() -> dict:
    """Let `require('js-md5')` (HumanEval-X JavaScript/162) find globally installed modules."""
    global _NODE_ENV
    if _NODE_ENV is None:
        env = dict(os.environ)
        if "NODE_PATH" not in env and shutil.which("npm"):
            try:
                root = subprocess.run("npm root -g", shell=True, capture_output=True, text=True, timeout=30)
                env["NODE_PATH"] = root.stdout.strip()
            except Exception:
                pass
        _NODE_ENV = env
    return _NODE_ENV


def _run(cmd: list[str], cwd: str, timeout: int, limit: bool) -> subprocess.CompletedProcess | None:
    kwargs = {"env": _node_env()} if cmd and cmd[0] == "node" else {}
    if limit and sys.platform.startswith("linux"):
        kwargs["preexec_fn"] = _limits
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                              errors="replace", **kwargs)
    except subprocess.TimeoutExpired:
        return None


def java_main_class(src: str) -> str:
    m = re.search(r"public\s+(?:final\s+)?class\s+(\w+)", src)
    if m:
        return m.group(1)
    main_at = src.find("static void main")
    names = [(m.start(), m.group(1)) for m in re.finditer(r"\bclass\s+(\w+)", src)]
    before = [n for pos, n in names if pos < main_at]
    return before[-1] if before else (names[0][1] if names else "Main")


def execute(program: str, lang: str) -> Result:
    tmp = tempfile.mkdtemp(prefix=f"phi2code_{lang}_")
    try:
        if lang == "cpp":
            src, exe = os.path.join(tmp, "main.cpp"), os.path.join(tmp, "main.exe")
            open(src, "w", encoding="utf-8").write(program)
            libs = ["-lcrypto"] if "openssl/" in program else []  # HumanEval-X CPP/162 (md5)
            c = _run(["g++", f"-std={CPP_STD}", "-O1", src, "-o", exe, *libs], tmp, COMPILE_TIMEOUT, False)
            if c is None:
                return Result(TIMEOUT, "compile timeout")
            if c.returncode != 0:
                return Result(COMPILE_ERROR, c.stderr[-4000:])
            r = _run([exe], tmp, RUN_TIMEOUT, True)
        elif lang == "java":
            cls = java_main_class(program)
            open(os.path.join(tmp, f"{cls}.java"), "w", encoding="utf-8").write(program)
            c = _run(["javac", "-nowarn", f"{cls}.java"], tmp, COMPILE_TIMEOUT, False)
            if c is None:
                return Result(TIMEOUT, "compile timeout")
            if c.returncode != 0:
                return Result(COMPILE_ERROR, c.stderr[-4000:])
            # -ea: MultiPL-E Java tests use `assert`, which is a no-op without it.
            r = _run(["java", "-ea", "-Xmx512m", "-cp", tmp, cls], tmp, RUN_TIMEOUT, False)
        elif lang == "js":
            src = os.path.join(tmp, "main.js")
            open(src, "w", encoding="utf-8").write(program)
            # Syntax check first so "doesn't parse" is labelled like a compile error.
            c = _run(["node", "--check", src], tmp, COMPILE_TIMEOUT, False)
            if c is None:
                return Result(TIMEOUT, "check timeout")
            if c.returncode != 0:
                return Result(COMPILE_ERROR, c.stderr[-4000:])
            r = _run(["node", src], tmp, RUN_TIMEOUT, True)
        elif lang == "python":
            src = os.path.join(tmp, "main.py")
            open(src, "w", encoding="utf-8").write(program)
            c = _run([sys.executable, "-I", "-m", "py_compile", src], tmp, COMPILE_TIMEOUT, False)
            if c is None:
                return Result(TIMEOUT, "check timeout")
            if c.returncode != 0:
                return Result(COMPILE_ERROR, c.stderr[-4000:])
            r = _run([sys.executable, "-I", src], tmp, RUN_TIMEOUT, True)
        else:
            raise ValueError(lang)

        if r is None:
            return Result(TIMEOUT, "run timeout")
        return Result(PASSED if r.returncode == 0 else FAILED, r.stderr[-4000:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def execute_many(items: list[tuple[str, str]], workers: int | None = None) -> list[Result]:
    """items = [(program, lang)]; threads are fine because the work is in subprocesses."""
    from concurrent.futures import ThreadPoolExecutor

    workers = workers or max(1, (os.cpu_count() or 2))
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda it: execute(*it), items))
