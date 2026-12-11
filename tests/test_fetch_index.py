"""Tests for scripts/fetch_index.py (corpus release + Qdrant tarball fetcher)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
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


def _make_release_assets(tmp_path: Path) -> tuple[dict[str, Path], str]:
    """Create fake P1 release tarballs (passages + vectors) and SHA256SUMS."""
    stage = tmp_path / "release_src"
    (stage / "data" / "passages").mkdir(parents=True)
    (stage / "data" / "vectors" / "baai_bge-m3").mkdir(parents=True)
    (stage / "data" / "passages" / "F2020001.jsonl").write_text('{"id":"p1"}\n', encoding="utf-8")
    (stage / "data" / "vectors" / "baai_bge-m3" / "F2020001.npy").write_bytes(b"NPY")

    passages_tar = tmp_path / "passages_full.tar.gz"
    with tarfile.open(passages_tar, "w:gz") as tf:
        tf.add(stage / "data" / "passages", arcname="data/passages")

    vectors_tar = tmp_path / "vectors_baai_bge-m3_full.tar"
    with tarfile.open(vectors_tar, "w") as tf:
        tf.add(stage / "data" / "vectors" / "baai_bge-m3", arcname="data/vectors/baai_bge-m3")

    p_sha = hashlib.sha256(passages_tar.read_bytes()).hexdigest()
    v_sha = hashlib.sha256(vectors_tar.read_bytes()).hexdigest()
    sums_text = f"{p_sha}  passages_full.tar.gz\n{v_sha}  vectors_baai_bge-m3_full.tar\n"
    sums_file = tmp_path / "SHA256SUMS"
    sums_file.write_text(sums_text, encoding="utf-8")

    return {
        "SHA256SUMS": sums_file,
        "passages_full.tar.gz": passages_tar,
        "vectors_baai_bge-m3_full.tar": vectors_tar,
    }, sums_text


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
    fetch_index_mod.fetch_index(str(archive_v2), dest)
    assert (dest / "collection" / "jo_passages" / "storage.sqlite").read_text() == "v1"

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


def test_parse_sha256sums_handles_standard_and_binary_marker() -> None:
    h1 = "a" * 64
    h2 = "b" * 64
    parsed = fetch_index_mod._parse_sha256sums(f"{h1}  passages_full.tar.gz\n{h2} *dir/vec.tar\n")
    assert parsed == {"passages_full.tar.gz": h1, "vec.tar": h2}


def test_fetch_release_verifies_extracts_and_invokes_jo_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets, _ = _make_release_assets(tmp_path)
    repo_root = tmp_path / "repo"
    (repo_root / "scripts").mkdir(parents=True)
    (repo_root / "data" / "passages").mkdir(parents=True)
    (repo_root / "data" / "passages" / "stale.jsonl").write_text("old", encoding="utf-8")

    def fake_download(url: str, target: Path, *, timeout_s: float) -> str:
        name = url.rsplit("/", 1)[-1]
        shutil.copyfile(assets[name], target)
        return hashlib.sha256(target.read_bytes()).hexdigest()

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], *, cwd: str, check: bool) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(fetch_index_mod, "_download", fake_download)
    monkeypatch.setattr(fetch_index_mod.subprocess, "run", fake_run)

    fetch_index_mod.fetch_release(
        "h4.2-corpus-layout",
        root=repo_root,
        qdrant_url="http://localhost:6333",
    )

    assert not (repo_root / "data" / "passages" / "stale.jsonl").exists()
    assert (repo_root / "data" / "passages" / "F2020001.jsonl").is_file()
    assert (repo_root / "data" / "vectors" / "baai_bge-m3" / "F2020001.npy").is_file()
    assert len(recorded_cmds) == 1
    cmd = recorded_cmds[0]
    assert "--from-cache" in cmd
    assert "--recreate" in cmd
    assert "--qdrant-url" in cmd and "http://localhost:6333" in cmd


def test_fetch_release_rejects_checksum_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets, _ = _make_release_assets(tmp_path)
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    def fake_download(url: str, target: Path, *, timeout_s: float) -> str:
        name = url.rsplit("/", 1)[-1]
        shutil.copyfile(assets[name], target)
        if name == "passages_full.tar.gz":
            return "f" * 64
        return hashlib.sha256(target.read_bytes()).hexdigest()

    monkeypatch.setattr(fetch_index_mod, "_download", fake_download)

    with pytest.raises(fetch_index_mod.FetchIndexError, match="sha256 mismatch"):
        fetch_index_mod.fetch_release("h4.2-corpus-layout", root=repo_root, skip_index=True)
