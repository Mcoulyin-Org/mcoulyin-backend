"""Tests for scripts/fetch_index.py (prebuilt Qdrant index fetcher)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location("fetch_index", ROOT / "scripts" / "fetch_index.py")
assert _SPEC is not None and _SPEC.loader is not None
fetch_index_mod = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = fetch_index_mod
_SPEC.loader.exec_module(fetch_index_mod)


def _make_index_tarball(
    archive: Path,
    *,
    prefix: str = "",
    collection: str = "jo_passages",
    marker: str = "v1",
) -> str:
    """Create a .tar.gz containing a minimal Qdrant directory and return its SHA-256."""
    src_root = archive.parent / f"src_{archive.stem}"
    target_dir = src_root / prefix if prefix else src_root
    (target_dir / "collection" / collection).mkdir(parents=True, exist_ok=True)
    meta = {"collections": {collection: {"vectors": {"dense": {"size": 1024}}}}, "aliases": {}}
    (target_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (target_dir / "collection" / collection / "storage.sqlite").write_text(marker, encoding="utf-8")

    with tarfile.open(archive, "w:gz") as tf:
        for item in sorted(src_root.rglob("*")):
            tf.add(item, arcname=item.relative_to(src_root))

    return hashlib.sha256(archive.read_bytes()).hexdigest()


def test_fetch_index_extracts_nested_tarball_and_verifies_sha(tmp_path: Path) -> None:
    archive = tmp_path / "index.tar.gz"
    sha = _make_index_tarball(archive, prefix="data/qdrant")
    dest = tmp_path / "out" / "qdrant"

    result = fetch_index_mod.fetch_index(str(archive), dest, sha256=sha)

    assert result == dest.resolve()
    assert (dest / "meta.json").is_file()
    assert (dest / "collection" / "jo_passages" / "storage.sqlite").read_text() == "v1"


def test_fetch_index_idempotent_unless_forced(tmp_path: Path) -> None:
    archive_v1 = tmp_path / "v1.tar.gz"
    archive_v2 = tmp_path / "v2.tar.gz"
    _make_index_tarball(archive_v1, marker="v1")
    _make_index_tarball(archive_v2, marker="v2")
    dest = tmp_path / "qdrant"

    fetch_index_mod.fetch_index(str(archive_v1), dest)
    # Without --force, existing valid index is kept even if URL points to v2.
    fetch_index_mod.fetch_index(str(archive_v2), dest)
    assert (dest / "collection" / "jo_passages" / "storage.sqlite").read_text() == "v1"

    # With --force, it is replaced cleanly.
    fetch_index_mod.fetch_index(str(archive_v2), dest, force=True)
    assert (dest / "collection" / "jo_passages" / "storage.sqlite").read_text() == "v2"


def test_fetch_index_rejects_bad_sha_without_clobbering(tmp_path: Path) -> None:
    archive = tmp_path / "index.tar.gz"
    _make_index_tarball(archive, marker="v1")
    dest = tmp_path / "qdrant"
    fetch_index_mod.fetch_index(str(archive), dest)

    with pytest.raises(fetch_index_mod.FetchIndexError, match="sha256 mismatch"):
        fetch_index_mod.fetch_index(str(archive), dest, sha256="0" * 64, force=True)

    assert (dest / "collection" / "jo_passages" / "storage.sqlite").read_text() == "v1"


def test_fetch_index_rejects_missing_collection(tmp_path: Path) -> None:
    archive = tmp_path / "wrong.tar.gz"
    _make_index_tarball(archive, collection="other_collection")
    dest = tmp_path / "qdrant"

    with pytest.raises(fetch_index_mod.FetchIndexError, match="jo_passages"):
        fetch_index_mod.fetch_index(str(archive), dest)

    assert not dest.exists()


def test_fetch_index_cli_missing_url_returns_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("INDEX_URL", raising=False)
    rc = fetch_index_mod.main(["--dest", str(tmp_path / "qdrant")])
    assert rc == 2
