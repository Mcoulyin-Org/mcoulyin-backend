"""Download and extract a prebuilt on-disk Qdrant index archive into data/qdrant.

Usage:
    INDEX_URL=https://example.org/jo_passages_qdrant.tar.gz uv run python scripts/fetch_index.py
    uv run python scripts/fetch_index.py --url /path/to/qdrant.tar.zst --dest data/qdrant
    make fetch-index INDEX_URL=https://example.org/jo_passages_qdrant.tar.gz

Supports .tar.gz, .tgz, .tar, and .tar.zst (requires ``zstd`` on PATH for .tar.zst).
Verifies optional SHA-256, extracts into a staging directory, checks that ``meta.json``
declares the expected Qdrant collection, and swaps into place atomically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = ROOT / "data" / "qdrant"
DEFAULT_COLLECTION = "jo_passages"


class FetchIndexError(RuntimeError):
    """Raised when downloading, verifying, or extracting the index fails."""


def _is_remote(url: str) -> bool:
    return urlparse(url).scheme in {"http", "https"}


def _local_path(url: str) -> Path:
    parsed = urlparse(url)
    if parsed.scheme == "file":
        return Path(parsed.path)
    return Path(url)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _has_valid_index(dest: Path, collection: str) -> bool:
    meta = dest / "meta.json"
    if not meta.is_file():
        return False
    try:
        payload = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    collections = payload.get("collections")
    return isinstance(collections, dict) and collection in collections


def _download(url: str, target: Path, *, timeout_s: float) -> str:
    """Stream ``url`` to ``target`` and return its SHA-256 hex digest."""
    digest = hashlib.sha256()
    downloaded = 0
    next_report = 50 * 1024 * 1024  # report every 50 MiB
    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            total_hdr = resp.headers.get("content-length")
            total = int(total_hdr) if total_hdr and total_hdr.isdigit() else None
            with target.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1 << 20):
                    fh.write(chunk)
                    digest.update(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        mb = downloaded / (1024 * 1024)
                        if total:
                            pct = 100.0 * downloaded / total
                            print(
                                f"  downloaded {mb:.1f} MiB ({pct:.1f}%)",
                                file=sys.stderr,
                                flush=True,
                            )
                        else:
                            print(f"  downloaded {mb:.1f} MiB", file=sys.stderr, flush=True)
                        next_report += 50 * 1024 * 1024
    return digest.hexdigest()


def _extract_zst(archive: Path, staging: Path) -> None:
    zstd = shutil.which("zstd")
    tar = shutil.which("tar")
    if not zstd or not tar:
        raise FetchIndexError("extracting .tar.zst requires both `zstd` and `tar` on PATH")
    # Inspect member paths first so traversal entries are rejected before extraction.
    listing = subprocess.run(
        [tar, "--use-compress-program=zstd", "-tf", str(archive)],
        capture_output=True,
        text=True,
        check=False,
    )
    if listing.returncode != 0:
        raise FetchIndexError(f"failed to list .tar.zst archive: {listing.stderr.strip()}")
    for raw in listing.stdout.splitlines():
        member = raw.strip()
        if not member:
            continue
        p = Path(member)
        if p.is_absolute() or ".." in p.parts:
            raise FetchIndexError(f"unsafe archive member path: {member!r}")

    proc = subprocess.run(
        [tar, "--use-compress-program=zstd", "-xf", str(archive), "-C", str(staging)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise FetchIndexError(f"failed to extract .tar.zst archive: {proc.stderr.strip()}")


def _extract_archive(archive: Path, staging: Path, *, source_name: str) -> None:
    lower = source_name.lower()
    if lower.endswith((".tar.zst", ".tzst")):
        _extract_zst(archive, staging)
        return
    try:
        with tarfile.open(archive, mode="r:*") as tf:
            tf.extractall(staging, filter="data")
    except (tarfile.TarError, OSError) as exc:
        raise FetchIndexError(f"failed to extract archive {source_name!r}: {exc}") from exc


def _locate_qdrant_root(staging: Path, collection: str) -> Path:
    """Find the extracted directory containing ``meta.json`` with ``collection``."""
    candidates = sorted(staging.rglob("meta.json"), key=lambda p: len(p.parts))
    for meta in candidates:
        parent = meta.parent
        if _has_valid_index(parent, collection):
            return parent
    if candidates:
        raise FetchIndexError(
            f"archive contains meta.json ({candidates[0].relative_to(staging)}), "
            f"but collection {collection!r} is missing"
        )
    raise FetchIndexError("archive does not contain a Qdrant meta.json file")


def fetch_index(
    url: str,
    dest: Path = DEFAULT_DEST,
    *,
    sha256: str = "",
    collection: str = DEFAULT_COLLECTION,
    force: bool = False,
    timeout_s: float = 600.0,
) -> Path:
    """Fetch and extract a prebuilt Qdrant index tarball into ``dest``."""
    dest = dest.resolve()
    if not force and _has_valid_index(dest, collection):
        print(
            f"index already present at {dest} (collection={collection}); pass --force to replace",
            file=sys.stderr,
        )
        return dest

    if not url.strip():
        raise FetchIndexError(
            "INDEX_URL is not set. Run `make fetch-index INDEX_URL=<url-to-qdrant-tarball>` "
            "or build locally with `make corpus`."
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    part = dest.parent / f".{dest.name}.download.{pid}.part"
    staging = dest.parent / f".{dest.name}.staging.{pid}"
    backup = dest.parent / f".{dest.name}.backup.{pid}"

    expected_sha = sha256.strip().lower()
    source_name = urlparse(url).path if _is_remote(url) else str(_local_path(url))

    try:
        if _is_remote(url):
            print(f"fetching index from {url} ...", file=sys.stderr)
            try:
                actual_sha = _download(url, part, timeout_s=timeout_s)
            except httpx.HTTPError as exc:
                raise FetchIndexError(f"download failed for {url}: {exc}") from exc
            archive_path = part
        else:
            archive_path = _local_path(url).expanduser().resolve()
            if not archive_path.is_file():
                raise FetchIndexError(f"local archive not found: {archive_path}")
            actual_sha = _sha256_file(archive_path) if expected_sha else ""

        if expected_sha and actual_sha != expected_sha:
            raise FetchIndexError(f"sha256 mismatch: expected {expected_sha}, got {actual_sha}")

        staging.mkdir(parents=True, exist_ok=True)
        print(f"extracting {Path(source_name).name} ...", file=sys.stderr)
        _extract_archive(archive_path, staging, source_name=source_name)

        qdrant_root = _locate_qdrant_root(staging, collection)

        if dest.exists():
            if backup.exists():
                shutil.rmtree(backup)
            dest.rename(backup)
        try:
            shutil.move(str(qdrant_root), str(dest))
        except BaseException:
            if backup.exists() and not dest.exists():
                backup.rename(dest)
            raise
        if backup.exists():
            shutil.rmtree(backup)

        print(f"index ready at {dest} (collection={collection})", file=sys.stderr)
        return dest
    finally:
        part.unlink(missing_ok=True)
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch and extract a prebuilt on-disk Qdrant index archive."
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("INDEX_URL", ""),
        help="HTTP(S) URL or local path to a .tar.gz / .tar.zst archive (env: INDEX_URL)",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(os.environ.get("INDEX_DEST", str(DEFAULT_DEST))),
        help="Destination Qdrant directory (default: data/qdrant, env: INDEX_DEST)",
    )
    parser.add_argument(
        "--sha256",
        default=os.environ.get("INDEX_SHA256", ""),
        help="Optional expected SHA-256 hex digest (env: INDEX_SHA256)",
    )
    parser.add_argument(
        "--collection",
        default=os.environ.get("RUN_PASSAGES_COLLECTION", DEFAULT_COLLECTION),
        help=f"Expected Qdrant collection name in meta.json (default: {DEFAULT_COLLECTION})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing valid index directory",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="HTTP download timeout in seconds (default: 600)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        fetch_index(
            args.url,
            args.dest,
            sha256=args.sha256,
            collection=args.collection,
            force=args.force,
            timeout_s=args.timeout,
        )
    except FetchIndexError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
