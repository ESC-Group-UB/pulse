"""PULSE — pose-based ultrasound speech evaluation, as a hands-on teaching package.

This little library is the "plumbing" for the notebooks: file readers, the
polar→Cartesian transform, the CPU pose model, feature math, classification, and
plotting. The notebooks (00-08) call into here; the *ideas* are left as small TODOs
in the notebooks.

Everything is in pixel coordinates — there is no millimetre / fan-rectification step.
See the README for why.
"""

from . import (  # noqa: F401
    audio,
    classify,
    dlc,
    exercises,
    features,
    fetch,
    io,
    ldi,
    paths,
    poses,
    segment,
    transforms,
    viz,
)

__all__ = [
    "audio", "classify", "dlc", "exercises", "features", "fetch", "io", "ldi",
    "paths", "poses", "segment", "transforms", "viz",
]

__version__ = "0.1.0"
