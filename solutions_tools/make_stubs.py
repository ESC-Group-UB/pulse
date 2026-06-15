"""Generate the handed-out (stubbed) notebooks from the worked solutions.

In the solution notebooks, each exercise is a normal function definition whose body is
wrapped in markers::

    def seconds_to_frames(...):
        \"\"\"docstring / spec\"\"\"
        # BEGIN SOLUTION
        ...the answer...
        # END SOLUTION

This script replaces each solution body with a `raise NotImplementedError(...)`, keeping the
signature, docstring, and everything else (and the surrounding `assert` self-checks). Run it
from the `solutions` branch; it writes stubbed copies to argv[1] (default /tmp/pulse_stubs):

    python solutions_tools/make_stubs.py /tmp/pulse_stubs
"""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "notebooks"
DST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/pulse_stubs")
DST.mkdir(parents=True, exist_ok=True)

STUB = 'raise NotImplementedError("👉 your code here — fill in this function (see the docstring above)")'

for nb in sorted(SRC.glob("*.py")):
    out, in_sol, n = [], False, 0
    for line in nb.read_text().splitlines():
        s = line.strip()
        if s == "# BEGIN SOLUTION":
            indent = line[: len(line) - len(line.lstrip())]
            out.append(indent + STUB)
            in_sol, n = True, n + 1
            continue
        if s == "# END SOLUTION":
            in_sol = False
            continue
        if in_sol:
            continue
        out.append(line)
    (DST / nb.name).write_text("\n".join(out) + "\n")
    print(f"{nb.name}: {n} exercise(s) stubbed")
