"""PassageRetriever on the fictional gazette: metadata survives, filters, articles and twins."""

import pytest

from tests.legal_helpers import fixture_passages, make_passage_retriever, passage
from workbench.retrieval.passages import (
    PassageFilter,
    point_id,
    upsert_passages,
)

COLLECTION = "passages_test"


@pytest.fixture
async def retriever(tmp_path):
    retriever = await make_passage_retriever(tmp_path, COLLECTION)
    yield retriever
    await retriever.client.close()


async def test_every_passage_is_indexed_once_and_a_rewrite_overwrites(retriever):
    count = await retriever.client.count(COLLECTION, exact=True)
    assert count.count == len(fixture_passages())
    await upsert_passages(
        retriever.client, COLLECTION, fixture_passages(), retriever.dense, retriever.sparse
    )
    assert (await retriever.client.count(COLLECTION, exact=True)).count == count.count


def test_point_ids_are_stable_and_distinct():
    ids = [point_id(p.passage_id) for p in fixture_passages()]
    assert len(set(ids)) == len(ids)
    assert point_id("f2025090.loi-25-9001.art5.0") == point_id("f2025090.loi-25-9001.art5.0")


async def test_a_hit_carries_the_whole_passage(retriever):
    hits = await retriever.retrieve("durée maximale du contrat à durée déterminée")
    assert hits[0].passage == passage("f2025090.dex-25-9002.art3.0")
    top = {h.passage.passage_id for h in hits[:2]}
    assert top == {"f2025090.dex-25-9002.art3.0", "f2025090.loi-25-9001.art5.0"}
    assert hits[0].passage.page_start == 9
    assert hits[0].passage.source_url.endswith("F2025090.pdf#page=9")


async def test_rerank_keeps_top_n_best_first(retriever):
    hits = await retriever.retrieve("période d'essai des cadres", top_n=3)
    assert len(hits) == 3
    assert hits[0].passage.passage_id == "f2025090.loi-25-9001.art12bis.0"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


@pytest.mark.parametrize("with_title", [False, True])
async def test_the_reranker_header_starts_with_the_citation_or_the_full_title(
    retriever, with_title
):
    retriever.settings = retriever.settings.model_copy(update={"rerank_title": with_title})
    hits = await retriever.search("période d'essai des cadres")
    await retriever.rerank("période d'essai des cadres", hits)
    _, texts = retriever.reranker.calls[-1]
    for hit, text in zip(hits, texts, strict=False):
        p = hit.passage
        header = text.split("\n\n", 1)[0]
        assert header.startswith(p.text_title if with_title else p.citation_text)


async def test_filters_restrict_the_search(retriever):
    arabic = await retriever.search("عقد العمل", where=PassageFilter(language="ar"))
    assert arabic and {h.passage.language for h in arabic} == {"ar"}
    decree = await retriever.search("contrat", where=PassageFilter(text_keys=("dex-25-9002",)))
    assert {h.passage.text_key for h in decree} == {"dex-25-9002"}
    typed = await retriever.search("registre", where=PassageFilter(text_types=("arrete",)))
    assert {h.passage.text_type for h in typed} == {"arrete"}
    assert await retriever.search("contrat", where=PassageFilter(issue_years=(2021,))) == []


async def test_a_language_arm_only_adds_passages_of_its_language(retriever):
    where = PassageFilter(text_keys=("arr-20251113-1",))  # French only: no Arabic twin
    hits = await retriever.search("registre", arms=[("سجل المستخدمين", "ar")], where=where)
    assert {h.passage.language for h in hits} == {"fr"}


async def test_expand_returns_whole_articles_in_hit_order(retriever):
    second_part = passage("f2025090.loi-25-9001.art20.1")
    art5 = passage("f2025090.loi-25-9001.art5.0")
    hits = await retriever.search("entretien préalable licenciement")
    by_id = {h.passage.passage_id: h for h in hits}
    expanded = await retriever.expand([by_id[second_part.passage_id], by_id[art5.passage_id]])
    assert [p.passage_id for p in expanded] == [
        "f2025090.loi-25-9001.art20.0",
        "f2025090.loi-25-9001.art20.1",
        "f2025090.loi-25-9001.art5.0",
    ]


async def test_twins_and_lookup_by_id(retriever):
    art5 = passage("f2025090.loi-25-9001.art5.0")
    arrete = passage("f2025090.arr-20251113-1.art2.0")
    twins = await retriever.twins([art5, arrete])
    assert twins == {"a2025090.loi-25-9001.art5.0": passage("a2025090.loi-25-9001.art5.0")}
    found = await retriever.get([art5.passage_id, "f2025090.loi-25-9001.art99.0"])
    assert found == {art5.passage_id: art5}
    assert await retriever.get([]) == {}


async def test_lookup_fetches_named_articles_without_a_search(retriever):
    found = await retriever.lookup(["loi-25-9001"], ["20", "12 bis"], "fr")
    assert [p.passage_id for p in found] == [
        "f2025090.loi-25-9001.art20.0",
        "f2025090.loi-25-9001.art20.1",
        "f2025090.loi-25-9001.art12bis.0",
    ]
    both = await retriever.lookup(["loi-25-9001"], ["5"])
    assert {p.language for p in both} == {"fr", "ar"}
    # French only: no Arabic version to fetch, the caller then asks without a language
    assert await retriever.lookup(["arr-20251113-1"], ["2"], "ar") == []
    assert await retriever.lookup(["loi-25-9001"], []) == []
    assert await retriever.lookup(["loi-25-9001"], ["99"], "fr") == []


async def test_a_named_text_scope_can_include_the_texts_that_amend_it(retriever):
    query = "durée maximale du contrat de travail à durée déterminée"
    narrow = await retriever.search(query, where=PassageFilter(text_keys=("loi-25-9001",)))
    wide = await retriever.search(
        query, where=PassageFilter(text_keys=("loi-25-9001",), amending=True)
    )
    assert {h.passage.text_key for h in narrow} == {"loi-25-9001"}
    assert {h.passage.text_key for h in wide} == {"loi-25-9001", "dex-25-9002"}


async def test_amendments_lists_the_amending_passages(retriever):
    both = await retriever.amendments(["loi-25-9001"])
    assert {p.passage_id for p in both} == {
        "f2025090.dex-25-9002.art3.0",
        "a2025090.dex-25-9002.art3.0",
    }
    french = await retriever.amendments(["loi-25-9001"], "fr")
    assert [p.passage_id for p in french] == ["f2025090.dex-25-9002.art3.0"]
    assert await retriever.amendments(["dex-25-9002"]) == []
    assert await retriever.amendments([]) == []
