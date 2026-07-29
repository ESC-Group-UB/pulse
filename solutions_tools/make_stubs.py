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

It also fixes up the Colab bootstrap for the student branch: the `PULSE_BRANCH = "solutions"`
line in each notebook is rewritten to `PULSE_BRANCH = "main"`, so the committed `.ipynb`
copies (and the "Open in Colab" badges) on `main` clone the student branch.

Finally it pairs each stubbed `.py` with an `.ipynb` (via `jupytext --to notebook`) so the
generated student notebooks are ready to commit on `main`. On the `solutions` branch, just
run `jupytext --sync notebooks/*.py` directly — the branch value already reads "solutions".
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "notebooks"
DST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/pulse_stubs")
DST.mkdir(parents=True, exist_ok=True)

STUB = 'raise NotImplementedError("👉 your code here — fill in this function (see the docstring above)")'


def _retarget_branch(line: str) -> str:
    """Point the Colab bootstrap at the student branch in the generated stubs."""
    if line.strip().startswith("PULSE_BRANCH ") and '"solutions"' in line:
        return line.replace('"solutions"', '"main"')
    return line


for nb in sorted(SRC.glob("*.py")):
    out, in_sol, n = [], False, 0
    for line in nb.read_text(encoding="utf-8").splitlines():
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
        out.append(_retarget_branch(line))
    dst_py = DST / nb.name
    # newline="\n": without it, Python rewrites every \n as \r\n on Windows, so a build run
    # there would rewrite all of main's notebooks to CRLF (a whole-file diff per notebook).
    dst_py.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    subprocess.run(["jupytext", "--to", "notebook", str(dst_py)], check=True)
    print(f"{nb.name}: {n} exercise(s) stubbed -> {dst_py.name} + {dst_py.stem}.ipynb")
