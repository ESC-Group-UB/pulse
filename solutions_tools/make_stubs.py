"""Generate the handed-out (stubbed) notebooks from the worked solutions.

A solution notebook marks each student exercise like this::

    # TODO: <hint, possibly spanning several # comment lines>
    <one or more solution lines>
    # END TODO

This script keeps the `# TODO:` hint comments, replaces the solution lines with a
`raise NotImplementedError(...)`, and drops the `# END TODO` marker. Run it from the
`solutions` branch; it writes stubbed copies to the path you pass as argv[1].

    python solutions_tools/make_stubs.py /tmp/pulse_stubs
"""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "notebooks"
DST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/pulse_stubs")
DST.mkdir(parents=True, exist_ok=True)

for nb in sorted(SRC.glob("*.py")):
    out, in_todo, replaced = [], False, False
    for line in nb.read_text().splitlines():
        s = line.strip()
        if s.startswith("# TODO:"):
            in_todo, replaced = True, False
            out.append(line)
            continue
        if in_todo and s == "# END TODO":
            in_todo = False
            continue
        if in_todo:
            if s.startswith("#"):
                out.append(line)            # keep multi-line hint
            elif not replaced:
                indent = line[: len(line) - len(line.lstrip())]
                out.append(f'{indent}raise NotImplementedError("👆 your code here — see the TODO above")')
                replaced = True             # skip remaining solution lines
            continue
        out.append(line)
    (DST / nb.name).write_text("\n".join(out) + "\n")
    print(f"stubbed {nb.name}  ({sum(1 for l in out if 'NotImplementedError' in l)} TODOs)")
