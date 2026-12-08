"""FEMNIST (LEAF): handwritten digits and letters, 62 classes, naturally partitioned by writer.

Builds ``FemnistDataset``, a ``FederatedDataset`` (see ``base.py``) whose silos are writers or
deterministic groups of writers. Each writer's samples are split into train / held-out test
before any grouping, so a silo's test split is always from the same writers as its train split.

Data come from a local cache made by ``scripts/get_femnist.py`` (source: the Hugging Face dataset
``flwrlabs/femnist``, BSD-2-Clause, LEAF; Caldas et al. 2018, arXiv:1812.01097). Location:
the ``data_dir`` argument, else the ``FEMNIST_DIR`` env var, else ``data/femnist`` under the
current directory.

Cache format (``CACHE_VERSION``), all plain ``.npy`` so loading is a memory map:
    images.npy          uint8 (N, 28, 28), rows grouped by writer (writers in sorted id order,
                        original order kept within a writer)
    labels.npy          uint8 (N,), in [0, 62): 0-9 digits, 10-35 'A'-'Z', 36-61 'a'-'z'
    writer_offsets.npy  int64 (W + 1,), writer w owns rows offsets[w]:offsets[w + 1]
    writer_ids.npy      unicode (W,), the dataset's writer_id strings, sorted
    meta.json           source, sha256 of the download, counts, cache version

Axes the constructor varies: ``n_silos`` (None = one silo per writer), ``max_writers``
(deterministic subsample), ``test_fraction``, ``min_samples_per_writer``, ``seed``.
Determinism: the same arguments give identical silos. A writer's train/test split depends only
on ``(seed, writer id)``, not on which other writers were kept or how they are grouped.
"""
from __future__ import annotations

import dataclasses
import json
import os
import zlib
from pathlib import Path
from typing import Literal

import numpy as np

from parley.data.base import Silo

CACHE_VERSION = 1
N_CLASSES = 62
IMAGE_SHAPE = (28, 28)
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
"""Label i is the character CLASSES[i] (the class_label order of flwrlabs/femnist)."""

_CACHE_FILES = ("images.npy", "labels.npy", "writer_offsets.npy", "writer_ids.npy", "meta.json")


def default_dir() -> Path:
    """``$FEMNIST_DIR`` if set, else ``./data/femnist``."""
    return Path(os.environ.get("FEMNIST_DIR", "data/femnist")).expanduser()


def cache_present(data_dir: str | os.PathLike | None = None) -> bool:
    d = Path(data_dir) if data_dir is not None else default_dir()
    return all((d / f).exists() for f in _CACHE_FILES)


# --------------------------------------------------------------------------- cache I/O


def write_cache(
    out_dir: str | os.PathLike,
    images: np.ndarray,
    labels: np.ndarray,
    writer_ids: np.ndarray,
    meta: dict | None = None,
) -> None:
    """Write per-sample arrays to the cache format, grouping rows by writer.

    ``images`` uint8 (N, 28, 28); ``labels`` ints in [0, 62); ``writer_ids`` strings (N,).
    Rows are stably sorted by writer id, so the result does not depend on the input row order
    of different writers. ``meta.json`` is written last: its presence marks a complete cache.
    """
    images = np.asarray(images)
    labels = np.asarray(labels)
    writer_ids = np.asarray(writer_ids).astype(str)
    n = len(labels)
    if images.shape != (n, *IMAGE_SHAPE) or images.dtype != np.uint8:
        raise ValueError(f"images must be uint8 (N, 28, 28), got {images.dtype} {images.shape}")
    if writer_ids.shape != (n,):
        raise ValueError(f"writer_ids must have shape ({n},), got {writer_ids.shape}")
    if n and (labels.min() < 0 or labels.max() >= N_CLASSES):
        raise ValueError(f"labels must lie in [0, {N_CLASSES}), got [{labels.min()}, {labels.max()}]")

    order = np.argsort(writer_ids, kind="stable")
    sorted_ids = writer_ids[order]
    uniq, starts = np.unique(sorted_ids, return_index=True)
    offsets = np.append(starts, n).astype(np.int64)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").unlink(missing_ok=True)
    np.save(out / "images.npy", images[order])
    np.save(out / "labels.npy", labels[order].astype(np.uint8))
    np.save(out / "writer_offsets.npy", offsets)
    np.save(out / "writer_ids.npy", uniq)
    full_meta = {
        "cache_version": CACHE_VERSION,
        "n_samples": int(n),
        "n_writers": int(len(uniq)),
        "n_classes": N_CLASSES,
        **(meta or {}),
    }
    (out / "meta.json").write_text(json.dumps(full_meta, indent=2) + "\n")


@dataclasses.dataclass(frozen=True)
class FemnistArrays:
    """The raw cache, memory-mapped. Writer w owns rows ``offsets[w]:offsets[w+1]``."""

    images: np.ndarray
    labels: np.ndarray
    offsets: np.ndarray
    writer_ids: np.ndarray
    meta: dict

    @property
    def n_writers(self) -> int:
        return len(self.writer_ids)

    @property
    def counts(self) -> np.ndarray:
        return np.diff(self.offsets)


def load_cache(data_dir: str | os.PathLike | None = None) -> FemnistArrays:
    """Memory-map the cache. Raises FileNotFoundError naming the download script if missing."""
    d = Path(data_dir) if data_dir is not None else default_dir()
    missing = [f for f in _CACHE_FILES if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"FEMNIST cache not found in {d.resolve()} (missing: {', '.join(missing)}). "
            f"Run `python scripts/get_femnist.py --out {d}`, "
            "or set FEMNIST_DIR to the directory that holds it."
        )
    meta = json.loads((d / "meta.json").read_text())
    if meta.get("cache_version") != CACHE_VERSION:
        raise ValueError(
            f"FEMNIST cache in {d} has version {meta.get('cache_version')}, expected "
            f"{CACHE_VERSION}; delete it and re-run scripts/get_femnist.py"
        )
    return FemnistArrays(
        images=np.load(d / "images.npy", mmap_mode="r"),
        labels=np.load(d / "labels.npy", mmap_mode="r"),
        offsets=np.load(d / "writer_offsets.npy"),
        writer_ids=np.load(d / "writer_ids.npy"),
        meta=meta,
    )


def arrays_from_parquet(path: str | os.PathLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a flwrlabs/femnist parquet file -> (images uint8 (N,28,28), labels, writer_ids).

    Needs pyarrow and pillow. Columns: ``image`` (struct with PNG ``bytes``),
    ``writer_id`` (str), ``character`` (int class label, order ``CLASSES``).
    """
    import io

    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(path, columns=["image", "writer_id", "character"])
    pngs = table.column("image").combine_chunks().field("bytes").to_pylist()
    images = np.empty((len(pngs), *IMAGE_SHAPE), dtype=np.uint8)
    for i, b in enumerate(pngs):
        im = Image.open(io.BytesIO(b))
        if im.mode != "L":
            im = im.convert("L")
        arr = np.asarray(im)
        if arr.shape != IMAGE_SHAPE:
            raise ValueError(f"row {i}: image shape {arr.shape}, expected {IMAGE_SHAPE}")
        images[i] = arr
    labels = np.asarray(table.column("character").to_numpy(), dtype=np.int64)
    writer_ids = np.asarray(table.column("writer_id").to_pylist(), dtype=str)
    return images, labels, writer_ids


# --------------------------------------------------------------------------- dataset


def _writer_seed(seed: int, writer_id: str) -> list[int]:
    """Per-writer RNG seed from (seed, writer id): independent of which writers are kept."""
    return [seed, zlib.crc32(writer_id.encode())]


def split_writer(n: int, test_fraction: float, seed: int, writer_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Local row indices (train, test) for one writer with ``n`` samples.

    ``n_test = round(test_fraction * n)`` clipped to [1, n - 1] when ``test_fraction > 0`` and
    ``n >= 2``; 0 when ``test_fraction == 0``. Both index arrays are sorted.
    """
    if test_fraction <= 0:
        return np.arange(n), np.arange(0)
    n_test = min(max(int(round(test_fraction * n)), 1), n - 1)
    perm = np.random.default_rng(_writer_seed(seed, writer_id)).permutation(n)
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


class FemnistDataset:
    """FEMNIST as a ``FederatedDataset``: silos are writers, or groups of writers.

    Args:
        n_silos: None -> one silo per kept writer. int -> kept writers are shuffled (by ``seed``)
            and cut into ``n_silos`` groups of near-equal writer count.
        max_writers: keep this many writers, chosen uniformly at random (by ``seed``) among those
            with at least ``min_samples_per_writer`` samples. None keeps all of them.
        test_fraction: per-writer held-out fraction in [0, 1).
        min_samples_per_writer: drop writers with fewer samples. Must be >= 2 if test_fraction > 0
            (each kept writer then has >= 1 train and >= 1 test sample).
        seed: controls writer subsampling, grouping and the per-writer splits.
        data_dir: cache location; default ``$FEMNIST_DIR`` or ``data/femnist``.

    Inputs are float32 in [0, 1], shape (28, 28, 1), pixel = stored byte / 255 (as stored by the
    source: background is white, i.e. close to 1). Labels int32 in [0, 62), see ``CLASSES``.
    ``silo(i)`` is built on first access and cached, so repeated calls return the same object.
    """

    input_shape: tuple[int, ...] = (*IMAGE_SHAPE, 1)
    n_outputs: int = N_CLASSES
    task: Literal["classification", "regression"] = "classification"

    def __init__(
        self,
        n_silos: int | None = None,
        max_writers: int | None = None,
        test_fraction: float = 0.2,
        min_samples_per_writer: int = 10,
        seed: int = 0,
        data_dir: str | os.PathLike | None = None,
    ) -> None:
        if not 0 <= test_fraction < 1:
            raise ValueError(f"test_fraction must be in [0, 1), got {test_fraction}")
        if test_fraction > 0 and min_samples_per_writer < 2:
            raise ValueError("min_samples_per_writer must be >= 2 when test_fraction > 0")
        self._arrays = load_cache(data_dir)
        self.test_fraction = test_fraction
        self.seed = seed
        counts = self._arrays.counts

        eligible = np.flatnonzero(counts >= min_samples_per_writer)
        rng = np.random.default_rng(seed)
        if max_writers is not None:
            if not 1 <= max_writers <= len(eligible):
                raise ValueError(
                    f"max_writers={max_writers}, but {len(eligible)} writers have >= "
                    f"{min_samples_per_writer} samples"
                )
            eligible = np.sort(rng.choice(eligible, size=max_writers, replace=False))
        if len(eligible) == 0:
            raise ValueError(f"no writer has >= {min_samples_per_writer} samples")
        self.writers = eligible
        """Indices (into the cache's sorted writer list) of the kept writers, sorted."""

        if n_silos is None:
            groups = [eligible[i : i + 1] for i in range(len(eligible))]
        else:
            if not 1 <= n_silos <= len(eligible):
                raise ValueError(f"n_silos={n_silos} must be in [1, {len(eligible)}] (kept writers)")
            groups = [np.sort(g) for g in np.array_split(rng.permutation(eligible), n_silos)]
        self.silo_writers: list[np.ndarray] = groups
        """``silo_writers[i]``: cache writer indices that make up silo i."""
        self.n_silos = len(groups)

        self._train_rows: list[np.ndarray] = []
        self._test_rows: list[np.ndarray] = []
        for g in groups:
            tr, te = [], []
            for w in g:
                start = self._arrays.offsets[w]
                a, b = split_writer(int(counts[w]), test_fraction, seed, str(self._arrays.writer_ids[w]))
                tr.append(start + a)
                te.append(start + b)
            self._train_rows.append(np.concatenate(tr))
            self._test_rows.append(np.concatenate(te))
        self._silos: dict[int, Silo] = {}

    def _xy(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(self._arrays.images[rows], dtype=np.float32)[..., None] / np.float32(255)
        y = np.asarray(self._arrays.labels[rows], dtype=np.int32)
        return x, y

    def silo(self, i: int) -> Silo:
        if not 0 <= i < self.n_silos:
            raise IndexError(f"silo {i} out of range [0, {self.n_silos})")
        if i not in self._silos:
            x_train, y_train = self._xy(self._train_rows[i])
            x_test, y_test = self._xy(self._test_rows[i])
            self._silos[i] = Silo(x_train, y_train, x_test, y_test)
        return self._silos[i]

    def silo_rows(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Cache row indices (train, test) of silo i; for tests and diagnostics."""
        return self._train_rows[i], self._test_rows[i]

    def central_test(self) -> tuple[np.ndarray, np.ndarray]:
        """All silos' test splits, concatenated in silo order."""
        return self._xy(np.concatenate(self._test_rows))
