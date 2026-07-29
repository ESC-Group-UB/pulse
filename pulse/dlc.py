"""Finding the tongue: running the pose model on the CPU.

The tongue keypoints come from a convolutional network (a DeepLabCut ResNet-50)
exported to ONNX. We run it with plain ``onnxruntime`` on the CPU — no GPU, no
TensorFlow, no DeepLabCut install needed.

The network does NOT output keypoint coordinates directly. For each of the 16
keypoints it outputs a little **heatmap** (where is this part of the tongue likely
to be?) plus a small **location refinement** offset. Decoding is intuitive and is
the TODO in notebook 02:

    keypoint = the (x, y) of the brightest pixel in its heatmap channel,
               nudged by the sub-pixel refinement offset.

This is a CPU-only port of `ultrasuite_analysis.pose.inference.OnnxPoseModel`
(with the CUDA/TensorRT machinery stripped out).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# DLC decode constants (from the model's pose_cfg.yaml).
STRIDE = 8.0          # the heatmap is 8x smaller than the input image
LOCREF_STDEV = 7.2801  # scale of the sub-pixel refinement offsets

_HEATMAP = "pose/part_pred/block4/BiasAdd:0"     # (B, H', W', 16) part heatmaps
_LOCREF = "pose/locref_pred/block4/BiasAdd:0"    # (B, H', W', 32) x/y offsets


def decode_heatmaps(heatmap: np.ndarray, locref: np.ndarray) -> np.ndarray:
    """Turn raw network outputs into keypoints. ``-> (B, 16, 3)`` of ``[x, y, conf]``.

    For every keypoint channel: find the argmax pixel (its grid location), scale it
    back up by the stride, and add the refinement offset. Confidence is the sigmoid
    of the peak heatmap value.
    """
    hm = heatmap.astype(np.float32, copy=False)
    lr = locref.astype(np.float32, copy=False)
    B, Hp, Wp, K = hm.shape

    flat = hm.reshape(B, Hp * Wp, K)
    idx = flat.argmax(axis=1)                       # brightest pixel per (frame, keypoint)
    conf = 1.0 / (1.0 + np.exp(-flat.max(axis=1)))  # sigmoid -> [0, 1]
    ys, xs = idx // Wp, idx % Wp

    lr_r = lr.reshape(B, Hp, Wp, K, 2)
    b_i = np.arange(B)[:, None]
    k_i = np.arange(K)[None, :]
    off = lr_r[b_i, ys, xs, k_i, :]

    x = xs * STRIDE + 0.5 * STRIDE + off[..., 0] * LOCREF_STDEV
    y = ys * STRIDE + 0.5 * STRIDE + off[..., 1] * LOCREF_STDEV
    return np.stack([x, y, conf], axis=-1).astype(np.float32)


class PoseModel:
    """A tongue-pose estimator you can run on a laptop CPU.

    >>> model = PoseModel()                     # loads data/weights/tongue_resnet50.onnx
    >>> poses = model.predict(frames)           # (T, H, W) uint8 -> (T, 16, 3)
    """

    def __init__(self, weight_path: str | Path | None = None):
        if weight_path is None:
            from .paths import POSE_WEIGHT
            weight_path = POSE_WEIGHT
        self.weight_path = Path(weight_path)
        if not self.weight_path.exists():
            raise FileNotFoundError(
                f"Pose weight not found at {self.weight_path}. "
                "Run `git lfs pull` to download it (it is stored with Git LFS)."
            )
        if self.weight_path.stat().st_size < 1_000_000:
            # A clone without git-lfs leaves a ~130-byte text pointer here instead of the
            # 94 MB model; catch that now rather than inside onnxruntime.
            raise FileNotFoundError(
                f"{self.weight_path} is a Git LFS pointer, not the real 94 MB model. "
                "Run `git lfs pull` to download it."
            )
        self._sess = None

    def _session(self):
        if self._sess is None:
            import onnxruntime as ort

            self._sess = ort.InferenceSession(
                str(self.weight_path), providers=["CPUExecutionProvider"]
            )
        return self._sess

    def predict(self, frames: np.ndarray, batch_size: int = 16, progress: bool = False) -> np.ndarray:
        """Run the model on Cartesian frame(s). ``(H,W)`` or ``(T,H,W)`` -> ``(T, 16, 3)``.

        Keypoints are in the **pixel coordinates of the input frame** ``[x, y, confidence]``.
        Set ``progress=True`` to show a tqdm progress bar (handy for a whole recording).
        """
        sess = self._session()
        if frames.ndim == 2:
            frames = frames[np.newaxis, ...]
        n = len(frames)
        out = np.empty((n, 16, 3), dtype=np.float32)
        steps = range(0, n, batch_size)
        if progress:
            from tqdm.auto import tqdm
            steps = tqdm(steps, total=(n + batch_size - 1) // batch_size,
                         desc="finding the tongue", unit="batch")
        for i in steps:
            batch = frames[i : i + batch_size]
            rgb = np.repeat(batch[..., None], 3, axis=-1).astype(np.float32)  # (b,H,W,3)
            hm, lr = sess.run([_HEATMAP, _LOCREF], {"Placeholder:0": rgb})
            out[i : i + len(batch)] = decode_heatmaps(hm, lr)
        return out
