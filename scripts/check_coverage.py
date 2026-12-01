"""Run backend tests and require 100% executable-line coverage using stdlib trace."""
from __future__ import annotations

import dis
from pathlib import Path
import sys
import trace
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def executable_lines(path: Path) -> set[int]:
    lines: set[int] = set()

    def visit(code: types.CodeType) -> None:
        lines.update(line for _, line in dis.findlinestarts(code) if line > 0)
        for value in code.co_consts:
            if isinstance(value, types.CodeType):
                visit(value)

    visit(compile(path.read_text(), str(path), "exec"))
    return lines


def run_tests():
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    return unittest.TextTestRunner(verbosity=1).run(suite)


def main() -> int:
    tracer = trace.Trace(count=True, trace=False, ignoredirs=[sys.prefix, sys.exec_prefix])
    result = tracer.runfunc(run_tests)
    counts = tracer.results().counts
    total = hit_total = 0
    for path in sorted((ROOT / "app").glob("*.py")):
        executable = executable_lines(path)
        hit = {line for (name, line), count in counts.items() if Path(name).resolve() == path and count}
        missing = sorted(executable - hit)
        covered = len(executable) - len(missing)
        total += len(executable)
        hit_total += covered
        print(f"{path.relative_to(ROOT)}: {covered}/{len(executable)} lines" +
              (f"; missing {missing}" if missing else ""))
    print(f"Backend line coverage: {hit_total}/{total} ({hit_total / total:.0%})")
    return 0 if result.wasSuccessful() and hit_total == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
