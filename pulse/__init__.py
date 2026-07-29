"""PULSE — pose-based ultrasound speech evaluation, as a hands-on teaching package.

This is the "plumbing" for the notebooks. The raw-file I/O and the polar→Cartesian
transform come from the dataset's own toolkit (the vendored ``ustools`` package, top
level of the repo). This ``pulse`` package adds what we build *on top*: the CPU pose
model, label parsing, feature math, classification, the LDI analysis, and plotting.

The notebooks (00-08) call into here; the feature-engineering and ML *ideas* are the
exercises you write in the notebooks themselves (notebooks 03-08).

Everything is in pixel coordinates — there is no millimetre / fan-rectification step.
See the README for why.
"""

from . import (  # noqa: F401
    audio,
    classify,
    dlc,
    features,
    fetch,
    io,
    ldi,
    paths,
    poses,
    prepare,
    segment,
    viz,
)

__all__ = [
    "audio", "classify", "dlc", "features", "fetch", "io", "ldi",
    "paths", "poses", "prepare", "segment", "viz",
]

__version__ = "0.1.0"
