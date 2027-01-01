#!/usr/bin/env python3
"""Every test of a `serial` target takes the shared serial guard.

The targets read process-global counters, so one test without the guard makes
another one fail now and then. libtest has no hook around each test, hence
this check of the sources.
"""

import re
import sys
from pathlib import Path

TEST = re.compile(r"^( *)#\[test\]\n(?:\1#\[.*\n|\1//.*\n)*\1(?:pub )?fn (\$?\w+)", re.M)
# `CpuEngine::serial()` is an engine, not the guard. An isolated test runs its
# body alone in a child process.
GUARD = re.compile(r"(?<!Engine::)\b\w*serial\(\)|\brun_isolated_or_return\(")
MODULE = re.compile(r'(?:#\[path = "([^"]+)"\]\n)?^ *(?:pub )?mod (\w+);', re.M)


def module_files(file, directory):
    yield file
    for path, name in MODULE.findall(file.read_text()):
        if path:
            child = file.parent / path
        else:
            child = directory / f"{name}.rs"
            if not child.exists():
                child = directory / name / "mod.rs"
        root = child.name in ("mod.rs", "main.rs") or path
        yield from module_files(child, child.parent if root else child.with_suffix(""))


missing = []
tests = 0
for root in sorted(Path(__file__).parent.parent.glob("*/tests/serial.rs")):
    for file in module_files(root, root.parent):
        source = file.read_text()
        for test in TEST.finditer(source):
            tests += 1
            end = source.index(f"\n{test[1]}}}", test.end())
            if not GUARD.search(source, test.end(), end):
                missing.append(f"{file}: {test[2]} takes no serial guard")
if missing or not tests:
    sys.exit("\n".join(missing) or "no test found")
print(f"{tests} tests take the serial guard")
