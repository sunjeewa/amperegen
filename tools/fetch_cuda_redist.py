#!/usr/bin/env python3
"""Fetch and assemble a minimal official NVIDIA CUDA Toolkit SDK from redistrib manifests.

Supports fast, deterministic CI builds on Windows x64, Windows ARM64 (RTX Spark),
and Linux x86_64/ARM64 without running the 4 GB GUI installer.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://developer.download.nvidia.com/compute/cuda/redist/"

# Minimal component set required to compile & link amperegen (nvcc + cudart + cuBLAS/cuBLASLt + CCCL).
DEFAULT_COMPONENTS_CU13 = [
    "cuda_nvcc",
    "libnvvm",
    "cuda_crt",
    "cuda_cudart",
    "cccl",
    "libcublas",
]

DEFAULT_COMPONENTS_CU12 = [
    "cuda_nvcc",
    "cuda_cudart",
    "cuda_cccl",
    "libcublas",
]


def download_and_verify(url: str, expected_sha256: str | None) -> bytes:
    with urllib.request.urlopen(url, timeout=180) as resp:
        data = resp.read()
    if expected_sha256:
        got = hashlib.sha256(data).hexdigest().lower()
        if got != expected_sha256.lower():
            raise RuntimeError(f"SHA256 mismatch for {url}: got {got}, expected {expected_sha256}")
    return data


def extract_archive(data: bytes, filename: str, dest: Path) -> int:
    count = 0
    if filename.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for info in zf.infolist():
                parts = Path(info.filename).parts
                if len(parts) <= 1:
                    continue
                rel = Path(*parts[1:])
                out_path = dest / rel
                if info.is_dir():
                    out_path.mkdir(parents=True, exist_ok=True)
                else:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    count += 1
    elif filename.endswith((".tar.xz", ".tar.gz", ".tgz")):
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
            for member in tf.getmembers():
                parts = Path(member.name).parts
                if len(parts) <= 1:
                    continue
                rel = Path(*parts[1:])
                out_path = dest / rel
                if member.isdir():
                    out_path.mkdir(parents=True, exist_ok=True)
                elif member.issym():
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    if out_path.exists() or out_path.is_symlink():
                        out_path.unlink()
                    os.symlink(member.linkname, out_path)
                    count += 1
                elif member.isfile():
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is not None:
                        with src, open(out_path, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        os.chmod(out_path, member.mode)
                        count += 1
    else:
        raise RuntimeError(f"Unsupported archive format: {filename}")
    return count


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch minimal NVIDIA CUDA redistributable SDK")
    ap.add_argument("--version", default="13.4.3", help="CUDA redistrib version (e.g. 13.4.3, 12.8.1)")
    ap.add_argument("--platform", required=True,
                    choices=["windows-x86_64", "windows-arm64", "linux-x86_64", "linux-sbsa"],
                    help="Target NVIDIA redistrib platform")
    ap.add_argument("--dest", required=True, help="Output CUDA_PATH directory")
    ap.add_argument("--components", nargs="*", default=None, help="Override component list")
    args = ap.parse_args()

    dest = Path(args.dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    manifest_url = f"{BASE_URL}redistrib_{args.version}.json"
    print(f"[cuda-redist] Fetching {manifest_url}", flush=True)
    manifest = json.loads(urllib.request.urlopen(manifest_url, timeout=60).read())

    major = int(args.version.split(".")[0])
    components = args.components or (DEFAULT_COMPONENTS_CU13 if major >= 13 else DEFAULT_COMPONENTS_CU12)

    tasks: list[tuple[str, str, str | None]] = []
    for comp in components:
        entry = manifest.get(comp)
        if not isinstance(entry, dict) or args.platform not in entry:
            raise RuntimeError(f"Component '{comp}' missing for platform '{args.platform}' in CUDA {args.version}")
        plat = entry[args.platform]
        rel_path = plat["relative_path"]
        sha256 = plat.get("sha256")
        tasks.append((comp, rel_path, sha256))

    def fetch_one(item: tuple[str, str, str | None]) -> tuple[str, str, bytes]:
        comp, rel_path, sha256 = item
        url = BASE_URL + rel_path
        print(f"[cuda-redist] Downloading {comp}: {rel_path}", flush=True)
        data = download_and_verify(url, sha256)
        print(f"[cuda-redist] Verified {comp} ({len(data) / 1e6:.1f} MB)", flush=True)
        return comp, rel_path, data

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(tasks))) as pool:
        downloaded = list(pool.map(fetch_one, tasks))

    total_files = 0
    for comp, rel_path, data in downloaded:
        n = extract_archive(data, rel_path, dest)
        print(f"[cuda-redist] Extracted {comp}: {n} files", flush=True)
        total_files += n

    # Write minimal version.json for tools/CMake inspection
    (dest / "version.json").write_text(json.dumps({
        "cuda": {"name": "CUDA SDK", "version": args.version},
        "platform": args.platform,
    }, indent=2), encoding="utf-8")

    print(f"[cuda-redist] Ready at {dest} ({total_files} files)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
