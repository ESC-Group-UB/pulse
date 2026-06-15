"""Generate the student (stubbed) `pulse/exercises.py` from the worked solution.

The worked `pulse/exercises.py` (on the `solutions` branch) wraps each function body like::

    def foo(...):
        \"\"\"docstring / spec\"\"\"
        # BEGIN SOLUTION
        ...the answer...
        # END SOLUTION

This script keeps the signature + docstring and replaces the solution body with a
`raise NotImplementedError(...)`, producing the handout version. Run it from the
`solutions` branch:

    python solutions_tools/make_stubs.py > /tmp/exercises_stub.py

Then commit that as `pulse/exercises.py` on `main`. (The notebooks are identical on both
branches — only this one file differs.)
"""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "pulse" / "exercises.py"

out, in_sol, replaced = [], False, False
for line in SRC.read_text().splitlines():
    s = line.strip()
    if s == "# BEGIN SOLUTION":
        in_sol, replaced = True, False
        indent = line[: len(line) - len(line.lstrip())]
        out.append(f'{indent}raise NotImplementedError("implement me — see the docstring above")')
        replaced = True
        continue
    if s == "# END SOLUTION":
        in_sol = False
        continue
    if in_sol:
        continue          # drop the solution body
    out.append(line)

sys.stdout.write("\n".join(out) + "\n")
