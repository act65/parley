"""Download FEMNIST and convert it to the cache read by ``parley.data.femnist``.

    pip install -e .                  # or: uv sync
    python scripts/get_femnist.py     # -> data/femnist/ (or $FEMNIST_DIR, or --out DIR)

Source: Hugging Face dataset ``flwrlabs/femnist`` at a pinned revision: one parquet file,
814,277 samples with per-writer ids, 62 classes. License BSD-2-Clause. Cite LEAF (Caldas et al.,
"LEAF: A Benchmark for Federated Settings", arXiv:1812.01097); see parley/data/README.md.

The download is checked against the size and sha256 recorded below. Idempotent: does nothing if
a complete cache already exists (``--force`` rebuilds). The raw parquet is kept in
``<out>/raw/`` unless ``--delete-raw``.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parley.data import femnist  # noqa: E402

REPO = "flwrlabs/femnist"
REVISION = "df739a2b09df2b5cc1ec93107659b9a9a8566487"  # dataset commit, 2024-04-24
FILES = {
    # path in repo: (size in bytes, sha256), from the HF API (LFS oid) at REVISION
    "data/train-00000-of-00001.parquet": (
        200734290,
        "cdb389c8d41d5facab79a4a8d452724c30d9c629a1c1e0b1e9ae9de2c633522b",
    ),
}
N_SAMPLES = 814277  # dataset card, split "train"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(rel: str, dest: Path, size: int, digest: str) -> None:
    if dest.exists() and dest.stat().st_size == size and sha256(dest) == digest:
        print(f"ok (cached): {dest}")
        return
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{rel}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url} ({size / 1e6:.0f} MB)")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    got_size, got = tmp.stat().st_size, sha256(tmp)
    if got_size != size or got != digest:
        tmp.unlink()
        raise RuntimeError(f"{rel}: size {got_size} sha256 {got}, expected size {size} sha256 {digest}")
    tmp.rename(dest)
    print(f"ok: {dest} (sha256 verified)")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=None, help="cache dir (default $FEMNIST_DIR or data/femnist)")
    p.add_argument("--force", action="store_true", help="rebuild the cache even if present")
    p.add_argument("--delete-raw", action="store_true", help="delete the parquet after converting")
    args = p.parse_args(argv)
    out = (args.out or femnist.default_dir()).expanduser()

    if femnist.cache_present(out) and not args.force:
        print(f"FEMNIST cache already present in {out.resolve()}; nothing to do (--force to rebuild)")
        return

    t0 = time.time()
    raw = out / "raw"
    parts = []
    for rel, (size, digest) in FILES.items():
        dest = raw / Path(rel).name
        download(rel, dest, size, digest)
        print(f"decoding {dest.name} ...")
        parts.append(femnist.arrays_from_parquet(dest))
    images, labels, writer_ids = (np.concatenate(c) for c in zip(*parts))
    if len(labels) != N_SAMPLES:
        raise RuntimeError(f"decoded {len(labels)} samples, dataset card says {N_SAMPLES}")
    femnist.write_cache(
        out,
        images,
        labels,
        writer_ids,
        meta={
            "source": f"https://huggingface.co/datasets/{REPO}",
            "revision": REVISION,
            "files": {rel: {"size": s, "sha256": d} for rel, (s, d) in FILES.items()},
            "license": "BSD-2-Clause",
            "citation": "Caldas et al., LEAF: A Benchmark for Federated Settings, arXiv:1812.01097",
        },
    )
    if args.delete_raw:
        for rel in FILES:
            (raw / Path(rel).name).unlink()
    a = femnist.load_cache(out)
    print(
        f"wrote {out.resolve()}: {a.meta['n_samples']} samples, {a.n_writers} writers "
        f"in {time.time() - t0:.0f}s"
    )


if __name__ == "__main__":
    main()
