"""Fetch a prebuilt corpus release or on-disk Qdrant tarball and load it into Qdrant.

Two modes:

1. **Release mode (default — matches P1's GitHub Releases, e.g. ``h4.2-corpus-layout``):**
   Downloads ``SHA256SUMS``, ``passages_full.tar.gz``, and ``vectors_baai_bge-m3_full.tar``
   over plain HTTPS (no GitHub auth required), verifies every SHA-256 checksum, extracts into
   ``data/passages`` and ``data/vectors/baai_bge-m3``, and loads Qdrant via
   ``scripts/jo_index.py --from-cache --recreate`` (no GPU, no re-embedding).

       make fetch-index
       INDEX_RELEASE=h4.2-corpus-layout QDRANT_URL=http://localhost:6333 make fetch-index
       uv run python scripts/fetch_index.py --release h4.2-corpus-layout --qdrant-path data/qdrant

2. **Direct Qdrant tarball mode (when ``INDEX_URL`` / ``--url`` is set):**
   Downloads and atomically extracts a prebuilt ``data/qdrant`` archive (``.tar.gz``,
   ``.tgz``, ``.tar``, or ``.tar.zst``) into ``--dest`` (default ``data/qdrant``), verifying
   optional ``INDEX_SHA256`` and checking ``meta.json`` for ``jo_passages``.

       INDEX_URL=https://example.org/jo_passages_qdrant.tar.gz make fetch-index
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
import tempfile
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = ROOT / "data" / "qdrant"
DEFAULT_COLLECTION = "jo_passages"
DEFAULT_REPO = "Mcoulyin-Org/qanun-backend"
DEFAULT_RELEASE = "h4.2-corpus-layout"
DEFAULT_MODEL = "BAAI/bge-m3"
DEFAULT_QDRANT_URL = "http://localhost:6333"
RELEASE_ASSETS = ("passages_full.tar.gz", "vectors_baai_bge-m3_full.tar")


class FetchIndexError(RuntimeError):
    """Raised when downloading, verifying, extracting, or loading the index fails."""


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


def _parse_sha256sums(text: str) -> dict[str, str]:
    """Parse ``sha256sum`` output lines (``<hex>  <filename>``) into ``{basename: hex}``."""
    sums: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise FetchIndexError(f"malformed SHA256SUMS line: {raw!r}")
        digest, name = parts[0].lower(), Path(parts[1].lstrip("*").strip()).name
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise FetchIndexError(f"invalid sha256 digest in SHA256SUMS for {name!r}")
        sums[name] = digest
    return sums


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
    """Fetch and extract a prebuilt on-disk Qdrant tarball into ``dest``."""
    dest = dest.resolve()
    if not force and _has_valid_index(dest, collection):
        print(
            f"index already present at {dest} (collection={collection}); pass --force to replace",
            file=sys.stderr,
        )
        return dest

    if not url.strip():
        raise FetchIndexError(
            "INDEX_URL is not set. Pass --release <tag> (default) or --url <tarball-url>."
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


def _release_asset_url(repo: str, release: str, asset: str) -> str:
    return f"https://github.com/{repo}/releases/download/{release}/{asset}"


def fetch_release(
    release: str = DEFAULT_RELEASE,
    *,
    repo: str = DEFAULT_REPO,
    root: Path = ROOT,
    qdrant_url: str | None = None,
    qdrant_path: Path | None = None,
    collection: str = DEFAULT_COLLECTION,
    model: str = DEFAULT_MODEL,
    recreate: bool = True,
    skip_index: bool = False,
    timeout_s: float = 600.0,
) -> Path:
    """Download P1's passages + cached vectors release, verify SHA256SUMS, and load Qdrant."""
    root = root.resolve()
    data_dir = root / "data"
    passages_dir = data_dir / "passages"
    vectors_dir = data_dir / "vectors" / "baai_bge-m3"
    data_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="fetch-release-") as tmp:
        tmp_dir = Path(tmp)
        sums_path = tmp_dir / "SHA256SUMS"
        sums_url = _release_asset_url(repo, release, "SHA256SUMS")
        print(f"fetching SHA256SUMS for release {release} ({repo}) ...", file=sys.stderr)
        try:
            _download(sums_url, sums_path, timeout_s=timeout_s)
        except httpx.HTTPError as exc:
            raise FetchIndexError(f"failed to download {sums_url}: {exc}") from exc
        expected = _parse_sha256sums(sums_path.read_text(encoding="utf-8"))

        downloaded_assets: dict[str, Path] = {}
        for asset in RELEASE_ASSETS:
            if asset not in expected:
                raise FetchIndexError(f"{asset!r} missing from SHA256SUMS for release {release}")
            asset_url = _release_asset_url(repo, release, asset)
            asset_path = tmp_dir / asset
            print(f"fetching {asset} ...", file=sys.stderr)
            try:
                actual_sha = _download(asset_url, asset_path, timeout_s=timeout_s)
            except httpx.HTTPError as exc:
                raise FetchIndexError(f"failed to download {asset_url}: {exc}") from exc
            if actual_sha != expected[asset]:
                raise FetchIndexError(
                    f"sha256 mismatch for {asset}: expected {expected[asset]}, got {actual_sha}"
                )
            downloaded_assets[asset] = asset_path

        # Replace passages + cached vectors cleanly so stale H4.1 files never linger.
        if passages_dir.exists():
            shutil.rmtree(passages_dir)
        if vectors_dir.exists():
            shutil.rmtree(vectors_dir)

        for asset, archive_path in downloaded_assets.items():
            print(f"extracting {asset} into {root} ...", file=sys.stderr)
            _extract_archive(archive_path, root, source_name=asset)

    if not passages_dir.is_dir():
        raise FetchIndexError(f"expected {passages_dir} after extracting passages archive")

    if skip_index:
        print(f"extracted passages + vectors for {release} (--skip-index)", file=sys.stderr)
        return passages_dir

    cmd = [
        sys.executable,
        str(root / "scripts" / "jo_index.py"),
        "--passages",
        str(passages_dir),
        "--model",
        model,
        "--collection",
        collection,
        "--priority-first",
        "--from-cache",
    ]
    if recreate:
        cmd.append("--recreate")
    if qdrant_path is not None:
        cmd.extend(["--qdrant-path", str(qdrant_path)])
    else:
        cmd.extend(["--qdrant-url", qdrant_url or DEFAULT_QDRANT_URL])

    print(f"loading Qdrant: {' '.join(cmd)}", file=sys.stderr)
    proc = subprocess.run(cmd, cwd=str(root), check=False)
    if proc.returncode != 0:
        raise FetchIndexError(f"jo_index.py exited with status {proc.returncode}")
    return qdrant_path.resolve() if qdrant_path is not None else passages_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch a prebuilt corpus release (passages + vectors) or Qdrant tarball."
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("INDEX_URL", ""),
        help="Direct HTTP(S) URL or local path to a data/qdrant tarball (env: INDEX_URL)",
    )
    parser.add_argument(
        "--release",
        default=os.environ.get("INDEX_RELEASE", DEFAULT_RELEASE),
        help=(
            f"GitHub Release tag for passages+vectors "
            f"(default: {DEFAULT_RELEASE}, env: INDEX_RELEASE)"
        ),
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("INDEX_REPO", DEFAULT_REPO),
        help=f"GitHub owner/repo hosting releases (default: {DEFAULT_REPO}, env: INDEX_REPO)",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(os.environ.get("INDEX_DEST", str(DEFAULT_DEST))),
        help="Destination Qdrant directory for --url mode (default: data/qdrant, env: INDEX_DEST)",
    )
    parser.add_argument(
        "--sha256",
        default=os.environ.get("INDEX_SHA256", ""),
        help="Optional expected SHA-256 hex digest for --url mode (env: INDEX_SHA256)",
    )
    parser.add_argument(
        "--qdrant-url",
        default=os.environ.get("QDRANT_URL", ""),
        help=(
            f"Qdrant server URL for --release mode (default: {DEFAULT_QDRANT_URL}, env: QDRANT_URL)"
        ),
    )
    parser.add_argument(
        "--qdrant-path",
        type=Path,
        default=Path(os.environ["RUN_QDRANT_PATH"]) if os.environ.get("RUN_QDRANT_PATH") else None,
        help="On-disk Qdrant directory for --release mode (env: RUN_QDRANT_PATH)",
    )
    parser.add_argument(
        "--collection",
        default=os.environ.get("RUN_PASSAGES_COLLECTION", DEFAULT_COLLECTION),
        help=f"Qdrant collection name (default: {DEFAULT_COLLECTION})",
    )
    parser.add_argument(
        "--no-recreate",
        action="store_true",
        help="Do not pass --recreate to jo_index.py (resume an interrupted upsert)",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Only download, verify, and extract passages + vectors (skip jo_index.py)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing valid index directory in --url mode",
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
        if args.url.strip():
            fetch_index(
                args.url,
                args.dest,
                sha256=args.sha256,
                collection=args.collection,
                force=args.force,
                timeout_s=args.timeout,
            )
        else:
            qdrant_url = args.qdrant_url.strip() or None
            fetch_release(
                args.release,
                repo=args.repo,
                qdrant_url=qdrant_url,
                qdrant_path=args.qdrant_path,
                collection=args.collection,
                recreate=not args.no_recreate,
                skip_index=args.skip_index,
                timeout_s=args.timeout,
            )
    except FetchIndexError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
