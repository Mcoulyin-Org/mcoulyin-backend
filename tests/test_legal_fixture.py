"""The fictional passage fixture stays valid, in sync with its generator and fit for the agents."""

import importlib.util

from tests.legal_helpers import PASSAGES_JSONL, fixture_passages, passage


def _generator():
    path = PASSAGES_JSONL.parent / "make_passages.py"
    spec = importlib.util.spec_from_file_location("make_passages", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_file_matches_its_generator():
    assert list(fixture_passages()) == _generator().build()


def test_passage_ids_are_unique():
    ids = [p.passage_id for p in fixture_passages()]
    assert len(ids) == len(set(ids))


def test_every_twin_exists_and_points_back():
    by_id = {p.passage_id: p for p in fixture_passages()}
    twinned = [p for p in fixture_passages() if p.twin_id]
    assert twinned
    for p in twinned:
        twin = by_id[p.twin_id]
        assert twin.twin_id == p.passage_id
        assert twin.language != p.language
        assert (twin.text_key, twin.article, twin.part) == (p.text_key, p.article, p.part)


def test_the_cases_the_agents_need_are_present():
    assert passage("f2025090.loi-25-9001.pre.0").article is None
    assert passage("a2025090.loi-25-9001.art1.0").article_label == "المادة الأولى"
    assert passage("f2025090.loi-25-9001.art12bis.0").article == "12 bis"
    assert passage("f2025090.loi-25-9001.art20.1").part_count == 2
    assert passage("f2025090.dex-25-9002.art3.0").amends == ("loi-25-9001",)
    arrete = passage("f2025090.arr-20251113-1.art2.0")
    assert arrete.text_number is None and arrete.twin_id is None
    assert passage("a2025090.loi-25-9001.art5.0").citation_text == "القانون رقم 25-9001"


def test_every_title_says_it_is_fictional():
    for p in fixture_passages():
        assert "fictif" in p.text_title or "وهمي" in p.text_title
