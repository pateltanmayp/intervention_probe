#!/usr/bin/env python3
"""Determinism, content-addressing, and environment fingerprinting.

The experiments in this repo split cleanly into two halves with very different
reproducibility guarantees, and this module exists to keep that boundary honest:

*Training* (score curves) is only *seed*-reproducible. Even with every seed
pinned, cuDNN autotuning, TF32 matmuls, and non-deterministic reduction kernels
mean two runs on the same machine can differ in the last few bits — and across
GPU models or library versions they differ much more. :func:`enable_full_determinism`
closes most of that gap, at a real speed cost.

*Evaluation* (threshold sweep → frozen decision rule → counts) is pure
arithmetic on cached curves. Given identical input curves it is bit-exact,
forever, on any machine. So the reproducible unit is not "the run" but
"the curves plus the deterministic function applied to them", and the curves
are pinned by content hash rather than by re-deriving them.

Hashes are computed over *semantic* content, not file bytes: ``torch.save``
embeds pickle protocol details and dict ordering that can shift between
versions without the underlying numbers changing at all.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
def enable_full_determinism(seed: int, *, warn_only: bool = False) -> dict[str, Any]:
    """Pin every RNG and disable non-deterministic GPU kernels.

    Must run *before* any CUDA context is created — ``CUBLAS_WORKSPACE_CONFIG``
    is read by cuBLAS at init, so setting it afterwards silently does nothing.

    Returns the applied settings so a run can record what it actually enforced
    (a manifest claiming determinism is worthless if the flags failed to apply).
    """
    import torch

    # Must precede CUDA init: cuBLAS reads this once, at context creation.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Autotuning picks whichever conv algorithm is fastest on the day; that
    # choice changes numerics. Determinism requires the fixed-algorithm path.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # TF32 silently truncates matmul mantissas — same math, different bits.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    applied = {
        "seed": seed,
        "cudnn.benchmark": False,
        "cudnn.deterministic": True,
        "cuda.matmul.allow_tf32": False,
        "cudnn.allow_tf32": False,
        "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }
    try:
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
        applied["use_deterministic_algorithms"] = True
    except Exception as exc:  # noqa: BLE001 - older torch / unsupported op
        applied["use_deterministic_algorithms"] = f"unavailable: {exc}"
    return applied


# --------------------------------------------------------------------------- #
# Content addressing
# --------------------------------------------------------------------------- #
def _hash_float_array(h: "hashlib._Hash", arr: Sequence[float] | np.ndarray) -> None:
    """Feed an array to a hash at fixed width and byte order.

    float64 + little-endian is forced so the digest does not depend on the
    dtype the array happened to be stored in or on the host's endianness.
    """
    a = np.ascontiguousarray(np.asarray(arr, dtype="<f8"))
    h.update(a.tobytes())


def hash_score_curves(folds: Iterable[dict[str, Any]]) -> str:
    """Content hash of a cached score-curve set.

    Covers exactly the fields the evaluation consumes — fold identity, episode
    identity, times, scores, and the human marker. Anything else in the cache
    (window counts, training config) is deliberately excluded: it does not
    affect a single downstream number, so including it would make the hash
    churn for reasons that cannot change results.
    """
    h = hashlib.sha256()
    for fold in folds:
        h.update(f"fold:{fold.get('held_out_task')}:{fold.get('tag')}\n".encode())
        for split in ("val", "test"):
            h.update(f"split:{split}\n".encode())
            # Sort by episode name so cache write-order never moves the digest.
            for row in sorted(fold.get(split) or [], key=lambda r: str(r["name"])):
                h.update(f"ep:{row['name']}:{row.get('task')}\n".encode())
                hf = row.get("human_first_sec")
                h.update(b"human:none\n" if hf is None else f"human:{float(hf):.9f}\n".encode())
                h.update(f"window:{float(row.get('window_sec', 0.0)):.9f}\n".encode())
                _hash_float_array(h, row["times"])
                _hash_float_array(h, row["scores"])
    return h.hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_json_obj(obj: Any) -> str:
    """Hash a JSON-able object under a canonical encoding.

    ``sort_keys`` + no whitespace makes the digest depend on values only, so
    two runs that agree numerically agree on the hash regardless of dict order.
    """
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def env_fingerprint() -> dict[str, Any]:
    """Versions and hardware that could move a floating-point result."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        info["torch"] = "unavailable"
    try:
        import matplotlib

        info["matplotlib"] = matplotlib.__version__
    except Exception:  # noqa: BLE001
        pass
    return info


# --------------------------------------------------------------------------- #
# Byte-stable artifacts
# --------------------------------------------------------------------------- #
def write_json_stable(path: str | Path, obj: Any) -> str:
    """Write JSON deterministically; return the content hash.

    Sorted keys and a trailing newline mean an unchanged result produces a
    byte-identical file, so ``git diff`` / ``cmp`` is a valid repro check.
    """
    payload = json.dumps(obj, indent=2, sort_keys=True, default=str)
    Path(path).write_text(payload + "\n", encoding="utf-8")
    return hashlib.sha256((payload + "\n").encode()).hexdigest()


# PNG writers stamp creation time by default, which breaks byte-comparison of
# figures that are otherwise identical. Passing these as ``savefig(metadata=)``
# suppresses the volatile fields.
PNG_STABLE_METADATA = {"Software": None, "Creation Time": None}
