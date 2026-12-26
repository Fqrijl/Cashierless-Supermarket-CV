"""Download RPC and RetailAction dataset artifacts strictly onto Drive D:.

All Hugging Face caches, Xet caches, and temporary directories are explicitly
redirected to `D:\\.vscode\\tugas\\SM5\\PCD\\UAS\\.cache` before importing
`huggingface_hub`, ensuring Drive C: is never used for caches or downloads.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(r"D:\.vscode\tugas\SM5\PCD\UAS")
CACHE_ROOT = PROJECT_ROOT / ".cache"
HF_HOME = CACHE_ROOT / "hf"
HF_HUB_CACHE = HF_HOME / "hub"
HF_XET_CACHE = HF_HOME / "xet"
HF_ASSETS_CACHE = HF_HOME / "assets"
TMP_DIR = CACHE_ROOT / "tmp"

for _d in (CACHE_ROOT, HF_HOME, HF_HUB_CACHE, HF_XET_CACHE, HF_ASSETS_CACHE, TMP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Must be set BEFORE importing huggingface_hub
os.environ["XDG_CACHE_HOME"] = str(CACHE_ROOT)
os.environ["HF_HOME"] = str(HF_HOME)
os.environ["HF_HUB_CACHE"] = str(HF_HUB_CACHE)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_HUB_CACHE)
os.environ["HF_XET_CACHE"] = str(HF_XET_CACHE)
os.environ["HF_ASSETS_CACHE"] = str(HF_ASSETS_CACHE)
os.environ["HF_HUB_DISABLE_XET"] = os.environ.get("HF_HUB_DISABLE_XET", "1")
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)

from huggingface_hub import hf_hub_download  # noqa: E402

RPC_REPO = "benjamintli/retail-product-checkout"
RPC_DIR = PROJECT_ROOT / "data" / "rpc" / "raw"
RPC_FILES = [
    "README.md",
    "data/validation-00000-of-00003.parquet",
    "data/validation-00001-of-00003.parquet",
    "data/validation-00002-of-00003.parquet",
    "data/test-00000-of-00011.parquet",
    "data/test-00001-of-00011.parquet",
    "data/test-00002-of-00011.parquet",
    "data/train-00000-of-00019.parquet",
]

RETAILACTION_REPO = "standard-cognition/RetailAction"
RETAILACTION_DIR = PROJECT_ROOT / "data" / "retailaction" / "raw"
RETAILACTION_PHASE1_FILES = [
    "LICENSE",
    "README.md",
    "data/validation.tar",
    "data/test.tar",
]
RETAILACTION_PHASE2_FILES = [
    "data/train.tar",
]


def print_disk_status(tag: str = "") -> tuple[float, float]:
    c_free = shutil.disk_usage("C:\\").free / (1024**3)
    d_free = shutil.disk_usage("D:\\").free / (1024**3)
    prefix = f"[{tag}] " if tag else ""
    print(f"{prefix}Disk Free -> C: {c_free:.2f} GB | D: {d_free:.2f} GB", flush=True)
    return c_free, d_free


def download_file(
    repo_id: str,
    filename: str,
    local_dir: Path,
    retries: int = 3,
) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    target = local_dir / filename
    already_exists = target.exists()
    t0 = time.perf_counter()
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            print(
                f"-> Downloading {repo_id} :: {filename} (attempt {attempt}/{retries})...",
                flush=True,
            )
            out_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                local_dir=str(local_dir),
                cache_dir=str(HF_HUB_CACHE),
            )
            elapsed = time.perf_counter() - t0
            p = Path(out_path)
            size_bytes = p.stat().st_size
            size_mb = size_bytes / (1024**2)
            speed = size_mb / elapsed if elapsed > 0 else 0.0
            status = "verified/resumed" if already_exists else "downloaded"
            print(
                f"   OK ({status}): {p} | {size_bytes:,} bytes ({size_mb:.2f} MB) "
                f"in {elapsed:.1f}s ({speed:.2f} MB/s)",
                flush=True,
            )
            return p
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"   WARN attempt {attempt} failed: {exc!r}", flush=True)
            if attempt < retries:
                time.sleep(3 * attempt)

    raise RuntimeError(f"Failed to download {repo_id}/{filename}") from last_err


def run_phase1() -> None:
    print("=== PHASE 1: RPC shards + RetailAction validation/test ===", flush=True)
    for fname in RPC_FILES:
        download_file(RPC_REPO, fname, RPC_DIR)
    for fname in RETAILACTION_PHASE1_FILES:
        download_file(RETAILACTION_REPO, fname, RETAILACTION_DIR)


def run_phase2(min_free_gb: float) -> None:
    print("=== PHASE 2: RetailAction train.tar (~24.87 GB) ===", flush=True)
    _, d_free = print_disk_status("Pre-Phase2")
    if d_free < min_free_gb:
        raise RuntimeError(
            f"Aborting Phase 2: Drive D: free space ({d_free:.2f} GB) < required {min_free_gb:.2f} GB"
        )
    for fname in RETAILACTION_PHASE2_FILES:
        download_file(RETAILACTION_REPO, fname, RETAILACTION_DIR, retries=5)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download RPC & RetailAction datasets onto Drive D:")
    parser.add_argument(
        "--phase",
        choices=["1", "2", "all"],
        default="1",
        help="1 = RPC + RetailAction val/test, 2 = RetailAction train.tar, all = both",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=80.0,
        help="Minimum free GB on Drive D: required before downloading train.tar (default: 80)",
    )
    args = parser.parse_args()

    print(f"HF_HOME      = {os.environ['HF_HOME']}", flush=True)
    print(f"HF_HUB_CACHE = {os.environ['HF_HUB_CACHE']}", flush=True)
    print(f"HF_XET_CACHE = {os.environ['HF_XET_CACHE']}", flush=True)
    print(f"TEMP / TMP   = {os.environ['TEMP']}", flush=True)
    print_disk_status("Start")

    if args.phase in ("1", "all"):
        run_phase1()
    if args.phase in ("2", "all"):
        run_phase2(min_free_gb=args.min_free_gb)

    print_disk_status("End")
    return 0


if __name__ == "__main__":
    sys.exit(main())
