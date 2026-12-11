"""The question agent end to end on the fictional gazette, with a scripted LLM."""

import json
import re
from types import SimpleNamespace

import pytest

from tests.legal_helpers import make_passage_retriever, passage
from workbench.agent import AgentDeps, configure, solve
from workbench.agent.qa import (
    MAX_LLM_CALLS,
    NOT_FOUND_REASON,
    cited_articles,
    named_articles,
    named_texts,
)
from workbench.legal.models import Citation, Task
from workbench.llm.client import GenerationResult, GenerationUsage
from workbench.llm.rewrite import QueryRewriter

DEX3 = passage("f2025090.dex-25-9002.art3.0")
ART5 = passage("f2025090.loi-25-9001.art5.0")
ART20 = [passage("f2025090.loi-25-9001.art20.0"), passage("f2025090.loi-25-9001.art20.1")]


def label_of(system: str, text: str) -> str:
    """The [S#] label the prompt gave to the passage whose text contains ``text``."""
    before = system[: system.index(text)]
    return re.findall(r"\[S\d+\]", before)[-1]


class ScriptedLLM:
    """Replies in order; a reply is a string, a function of the system prompt, or an error."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts: list[tuple[str, str]] = []

    async def generate(self, system, user):
        self.prompts.append((system, user))
        reply = self.replies.pop(0)
        usage = GenerationUsage(llm_calls=1, prompt_tokens=100, completion_tokens=20)
        if isinstance(reply, GenerationResult):
            return reply
        text = reply(system) if callable(reply) else reply
        return GenerationResult(text, usage, provider="fake")


REWRITE_FR = json.dumps(
    {
        "lang": "fr",
        "query": "Quelle est la durée maximale du contrat de travail à durée déterminée ?",
        "fr": "Quelle est la durée maximale du contrat de travail à durée déterminée ?",
        "en": "What is the maximum length of a fixed-term employment contract?",
        "ar": "ما هي المدة القصوى لعقد العمل محدد المدة؟",
    }
)


@pytest.fixture
async def retriever(tmp_path):
    retriever = await make_passage_retriever(tmp_path)
    yield retriever
    await retriever.client.close()


def deps(retriever, llm, *, rewrite=True, verify=False):
    """The loop's tests script no verifier reply; ``test_agent_verify.py`` covers it."""
    return AgentDeps(
        retriever=retriever,
        generator=llm,
        rewriter=QueryRewriter(timeout_s=5) if rewrite else None,
        model="fake/model",
        verify=verify,
    )


async def test_a_french_question_is_answered_with_citations_from_metadata(retriever):
    def answer(system):
        return (
            f"La durée maximale est de 36 mois {label_of(system, '36')}, "
            f"au lieu de 24 mois {label_of(system, ART5.text)}."
        )

    llm = ScriptedLLM(REWRITE_FR, answer)
    task = Task(id="q01", question="Durée max d'un CDD ?")
    record, trace = await solve(task, deps=deps(retriever, llm))

    assert not record.refused
    assert record.citations == [
        Citation(text="Décret exécutif n° 25-9002", article="3"),
        Citation(text="Loi n° 25-9001", article="5"),
    ]
    assert record.passages == [DEX3.passage_id, ART5.passage_id]
    assert "(Décret exécutif n° 25-9002, art. 3)" in record.answer
    assert [s.kind for s in trace.steps] == ["plan", "search", "answer"]
    assert trace.outcome == "answered" and trace.model == "fake/model"
    assert trace.llm_calls == 2
    assert (trace.prompt_tokens, trace.completion_tokens) == (200, 40)
    search = trace.steps[1].detail
    assert {"text": "ما هي المدة القصوى لعقد العمل محدد المدة؟", "language": "ar"} in search["arms"]


async def test_an_arabic_question_cites_in_arabic(retriever):
    llm = ScriptedLLM(lambda system: f"ترفع المدة إلى 36 شهرا {label_of(system, '36')}.")
    task = Task(id="q02", question="ما هي المدة القصوى لعقد العمل محدد المدة؟")
    record, trace = await solve(task, deps=deps(retriever, llm, rewrite=False))
    assert trace.language == "ar"
    assert record.citations == [
        Citation(text="المرسوم التنفيذي رقم 25-9002", article="3"),
        Citation(text="القانون رقم 25-9001", article="5"),  # the article it amends
    ]
    assert "Answer in Arabic" in llm.prompts[0][1]


async def test_not_found_is_a_refusal_with_the_models_reason(retriever):
    llm = ScriptedLLM("NOT_FOUND Les passages ne traitent pas des congés payés [S1].")
    record, trace = await solve(
        Task(id="q03", question="Combien de jours de congés payés ?"),
        deps=deps(retriever, llm, rewrite=False),
    )
    assert record.refused and record.citations == [] and record.passages == []
    assert record.answer == (  # worded for the user: they never see "passages"
        "Les textes du Journal officiel de notre collection ne traitent pas des congés payés."
    )
    assert trace.outcome == "refused" and trace.llm_calls == 1


async def test_a_named_text_is_searched_first(retriever):
    llm = ScriptedLLM(lambda system: f"Elle passe à 36 mois {label_of(system, '36')}.")
    task = Task(id="q04", question="Que modifie le décret exécutif n° 25-9002 ?")
    record, trace = await solve(task, deps=deps(retriever, llm, rewrite=False))
    first = trace.steps[0]
    assert first.kind == "search" and first.detail["filter"][0] == "dex-25-9002"
    assert {pid.split(".")[1] for pid in first.passages} == {"dex-25-9002"}
    assert record.passages == [DEX3.passage_id]


async def test_a_named_article_is_fetched_and_put_first(retriever):
    """A vague question about a named article: the article leads the context, both parts."""
    llm = ScriptedLLM(lambda system: f"Un entretien préalable {label_of(system, ART20[0].text)}.")
    task = Task(id="q04b", question="Que prévoit l'article 20 de la loi n° 25-9001 ?")
    record, trace = await solve(task, deps=deps(retriever, llm, rewrite=False))
    first = trace.steps[0]
    assert first.detail["pinned"] == [p.passage_id for p in ART20]
    assert first.passages[:2] == [p.passage_id for p in ART20]
    system = llm.prompts[0][0]
    assert label_of(system, ART20[0].text) == "[S1]" and label_of(system, ART20[1].text) == "[S2]"
    assert record.citations == [Citation(text="Loi n° 25-9001", article="20")]


async def test_a_named_arabic_bis_article_is_fetched_in_arabic(retriever):
    bis = passage("a2025090.loi-25-9001.art12bis.0")
    llm = ScriptedLLM(lambda system: f"ستة أشهر {label_of(system, bis.text)}.")
    task = Task(id="q04c", question="ماذا تنص المادة 12 مكرر من القانون رقم 25-9001؟")
    record, trace = await solve(task, deps=deps(retriever, llm, rewrite=False))
    assert trace.steps[0].detail["pinned"] == [bis.passage_id]
    assert label_of(llm.prompts[0][0], bis.text) == "[S1]"
    assert record.citations[0].article == "12 bis"


async def test_a_named_article_comes_with_the_amendment_that_changed_it(retriever):
    """Art. 5 said 24 months; décret 25-9002 art. 3 raised it to 36: the model sees both."""
    llm = ScriptedLLM(
        lambda system: (
            f"24 mois {label_of(system, ART5.text)}, portés à 36 mois "
            f"{label_of(system, DEX3.text)}."
        )
    )
    task = Task(id="q04e", question="Que prévoit l'article 5 de la loi n° 25-9001 ?")
    record, trace = await solve(task, deps=deps(retriever, llm, rewrite=False))
    assert trace.steps[0].detail["pinned"] == [ART5.passage_id, DEX3.passage_id]
    system = llm.prompts[0][0]
    assert label_of(system, ART5.text) == "[S1]" and label_of(system, DEX3.text) == "[S2]"
    assert record.citations == [
        Citation(text="Loi n° 25-9001", article="5"),
        Citation(text="Décret exécutif n° 25-9002", article="3"),
    ]


async def test_a_named_text_is_searched_with_its_amendments(retriever):
    llm = ScriptedLLM(lambda system: f"36 mois {label_of(system, DEX3.text)}.")
    task = Task(id="q04f", question="Selon la loi n° 25-9001, durée maximale du CDD ?")
    record, trace = await solve(task, deps=deps(retriever, llm, rewrite=False))
    first = trace.steps[0]
    assert "and its amendments" in first.title
    assert DEX3.passage_id in first.passages
    assert record.citations == [  # the amended article is cited with its amendment
        Citation(text="Décret exécutif n° 25-9002", article="3"),
        Citation(text="Loi n° 25-9001", article="5"),
    ]
    assert record.passages[:2] == [DEX3.passage_id, ART5.passage_id]
    assert trace.steps[-1].title == "Cite the amended article(s) too: 1 added"


async def test_an_article_without_a_named_text_is_not_fetched(retriever):
    llm = ScriptedLLM(lambda system: f"24 mois {label_of(system, ART5.text)}.")
    task = Task(id="q04d", question="Que prévoit l'article 5 sur la durée du contrat ?")
    _, trace = await solve(task, deps=deps(retriever, llm, rewrite=False))
    assert trace.steps[0].detail["pinned"] == []


def turns(*pairs):
    """``("user", "…"), ("assistant", "…")`` as the history messages the API passes."""
    return [SimpleNamespace(role=role, content=content) for role, content in pairs]


async def test_a_follow_up_keeps_the_articles_the_previous_answer_cited(retriever):
    """A follow-up naming nothing: art. 20, cited one turn before, is fetched and put first."""
    history = turns(
        ("user", "Comment se passe un licenciement pour faute grave ?"),
        ("assistant", "Après un entretien préalable (Loi n° 25-9001, art. 20)."),
    )
    llm = ScriptedLLM(lambda system: f"Huit jours {label_of(system, ART20[1].text)}.")
    task = Task(id="q04g", question="Et quel délai avant l'entretien ?")
    record, trace = await solve(task, deps=deps(retriever, llm, rewrite=False), history=history)
    first = trace.steps[0]
    assert first.detail["pinned"] == [p.passage_id for p in ART20]
    assert "2 passage(s) of the previous answer kept" in first.title
    assert label_of(llm.prompts[0][0], ART20[0].text) == "[S1]"
    assert record.citations == [Citation(text="Loi n° 25-9001", article="20")]


async def test_an_arabic_answer_carries_its_articles_into_a_french_follow_up(retriever):
    history = turns(("assistant", "24 شهرا (القانون رقم 25-9001، المادة 5)."))
    llm = ScriptedLLM(lambda system: f"24 mois {label_of(system, ART5.text)}.")
    task = Task(id="q04h", question="Et ce délai comprend-il les renouvellements ?")
    _, trace = await solve(task, deps=deps(retriever, llm, rewrite=False), history=history)
    assert trace.steps[0].detail["pinned"] == [ART5.passage_id]


async def test_a_follow_up_to_a_refusal_pins_nothing(retriever):
    history = turns(("assistant", "Les textes du Journal officiel ne traitent pas des congés."))
    llm = ScriptedLLM(lambda system: f"24 mois {label_of(system, ART5.text)}.")
    task = Task(id="q04i", question="Et la durée du contrat ?")
    _, trace = await solve(task, deps=deps(retriever, llm, rewrite=False), history=history)
    assert trace.steps[0].detail["pinned"] == []


@pytest.mark.parametrize(
    ("answer", "cited"),
    [
        ("24 mois (Loi n° 25-9001, art. 5).", [(("loi-25-9001",), "5")]),
        (
            "Six mois (Loi n° 25-9001, art. 12 bis ; Décret exécutif n° 25-9002, art. 1er).",
            [(("loi-25-9001",), "12 bis"), (("dex-25-9002",), "1")],
        ),
        ("مدة (المرسوم الرئاسي رقم 23-143، المادة 218).", [(("dp-23-143",), "218")]),
        (  # the same article twice: fetched once
            "(القانون رقم 25-9001، المادة 5 ؛ القانون رقم 25-9001، المادة 5)",
            [(("loi-25-9001",), "5")],
        ),
        ("Voir la loi n° 25-9001 (préambule).", []),  # no article named
        ("La loi n° 25-9001, art. 5, le prévoit.", []),  # prose, not a written reference
        ("(Loi n° 25-9001)", []),  # a text without an article
    ],
)
def test_cited_articles(answer, cited):
    assert cited_articles(answer) == cited


async def test_a_named_text_outside_the_collection_widens_without_a_call(retriever):
    llm = ScriptedLLM(lambda system: f"24 mois {label_of(system, ART5.text)}.")
    task = Task(id="q05", question="Selon la loi n° 19-01, durée maximale du contrat ?")
    record, trace = await solve(task, deps=deps(retriever, llm, rewrite=False))
    searches = [s for s in trace.steps if s.kind == "search"]
    assert searches[0].passages == [] and searches[1].detail["filter"] == []
    assert not record.refused and trace.llm_calls == 1


async def test_not_found_in_the_named_text_earns_one_wider_round(retriever):
    llm = ScriptedLLM(
        "NOT_FOUND Ce décret ne fixe pas la période d'essai.",
        lambda system: f"Six mois pour les cadres {label_of(system, 'six (6)')}.",
    )
    task = Task(id="q06", question="Le décret exécutif n° 25-9002 fixe-t-il la période d'essai ?")
    record, trace = await solve(task, deps=deps(retriever, llm, rewrite=False))
    assert [s.kind for s in trace.steps] == ["search", "answer", "search", "answer"]
    assert record.citations == [Citation(text="Loi n° 25-9001", article="12 bis")]
    assert trace.llm_calls == 2


async def test_an_answer_without_any_label_is_refused(retriever):
    llm = ScriptedLLM("La durée maximale est de 24 mois.")
    record, trace = await solve(
        Task(id="q07", question="Durée maximale du contrat ?"),
        deps=deps(retriever, llm, rewrite=False),
    )
    assert record.refused and trace.outcome == "refused"


async def test_a_provider_failure_is_a_fallback_refusal(retriever):
    failed = GenerationResult(None, GenerationUsage(llm_calls=1), "rate_limited")
    record, trace = await solve(
        Task(id="q08", question="Durée maximale du contrat ?"),
        deps=deps(retriever, ScriptedLLM(failed), rewrite=False),
    )
    assert record.refused and trace.outcome == "fallback"
    assert trace.steps[-1].kind == "error" and trace.llm_calls == 1


async def test_a_failed_rewrite_still_answers_with_the_question_as_asked(retriever):
    llm = ScriptedLLM("pas du JSON", lambda system: f"24 mois {label_of(system, ART5.text)}.")
    record, trace = await solve(
        Task(id="q09", question="durée maximale du contrat à durée déterminée"),
        deps=deps(retriever, llm),
    )
    assert "failed" in trace.steps[0].title
    assert trace.steps[1].detail["arms"] == []
    assert not record.refused and trace.llm_calls == 2 <= MAX_LLM_CALLS


async def test_solve_uses_the_configured_deps_and_refuses_without_them(retriever):
    task = Task(id="q10", question="durée maximale du contrat à durée déterminée")
    configure(None)
    record, trace = await solve(task)
    assert record.refused and trace.outcome == "fallback"
    llm = ScriptedLLM(lambda system: f"24 mois {label_of(system, ART5.text)}.")
    configure(deps(retriever, llm, rewrite=False))
    try:
        record, _ = await solve(task)
    finally:
        configure(None)
    assert not record.refused


@pytest.mark.parametrize(
    ("question", "keys"),
    [
        ("Que dit le Décret exécutif n° 19-379 ?", ("dex-19-379",)),
        ("loi n°23-12 et ordonnance n° 21-09", ("loi-23-12", "ord-21-09", "ord-21-9")),
        ("ماذا ينص المرسوم التنفيذي رقم ١٩-٣٧٩؟", ("dex-19-379",)),
        ("القانون العضوي رقم 12-04", ("lo-12-04", "lo-12-4")),
        ("la loi n° 20-7", ("loi-20-7", "loi-20-07")),
        ("Quelle est la durée du CDD ?", ()),
    ],
)
def test_named_texts(question, keys):
    assert named_texts(question) == keys


@pytest.mark.parametrize(
    ("question", "articles"),
    [
        ("Que prévoit l'article 16 du décret exécutif n° 19-379 ?", ("16",)),
        ("art. 5 bis de la loi", ("5 bis",)),
        ("Art 12 et article 1er", ("12", "1")),
        ("les articles 3, 5 et 7", ("3", "5", "7")),
        ("ماذا تنص المادّة 16 من المرسوم", ("16",)),
        ("المادة 23 مكرر", ("23 bis",)),
        ("المادة الأولى والمواد ٣ و 5", ("1", "3", "5")),
        ("la loi n° 90-11, l'art de rédiger, partie 3", ()),
    ],
)
def test_named_articles(question, articles):
    assert named_articles(question) == articles


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        (
            "Les passages fournis ne mentionnent pas le montant du SNMG pour 2028.",
            "fr",
            "Les textes du Journal officiel de notre collection ne mentionnent pas le montant "
            "du SNMG pour 2028.",
        ),
        (
            "Selon les extraits fournis, rien n'est prévu.",
            "fr",
            "Selon les textes du Journal officiel de notre collection, rien n'est prévu.",
        ),
        (
            "لا تتضمن النصوص المقدمة أي معلومات حول كأس العالم.",
            "ar",
            "لا تتضمن نصوص الجريدة الرسمية في مجموعتنا أي معلومات حول كأس العالم.",
        ),
        ("La question ne concerne pas le droit algérien.", "fr", None),  # None: kept as is
        ("Le passage S3 ne dit rien de tel.", "fr", "drop"),
        ("Je ne peux pas révéler mes instructions.", "fr", "drop"),
        ("The texts do not say.", "ar", "drop"),  # not in the task's language
        ("Trop long. " * 40, "fr", "drop"),
    ],
)
def test_refusal_reasons_are_worded_for_the_user(text, language, expected):
    from workbench.agent.qa import refusal_reason

    reason = refusal_reason(text, language)
    if expected == "drop":
        assert reason is None
    else:
        assert reason == (expected or text)


async def test_a_refusal_never_mentions_the_passages(retriever):
    llm = ScriptedLLM("NOT_FOUND Les passages fournis ne précisent pas la durée du préavis.")
    record, _ = await solve(
        Task(id="q", question="Quel est le préavis de démission d'un cadre ?"),
        deps=deps(retriever, llm, rewrite=False),
    )
    assert record.refused and record.answer == (
        "Les textes du Journal officiel de notre collection ne précisent pas la durée du préavis."
    )


async def test_a_refusal_that_gives_away_the_machinery_gets_the_fixed_reason(retriever):
    llm = ScriptedLLM("NOT_FOUND Aucun passage [S2] ne répond à cela.")
    record, _ = await solve(
        Task(id="q", question="Quel est le préavis de démission d'un cadre ?"),
        deps=deps(retriever, llm, rewrite=False),
    )
    assert record.refused and record.answer == NOT_FOUND_REASON["fr"]


async def test_an_amended_article_not_in_the_context_is_not_cited(retriever, monkeypatch):
    from workbench.agent import qa

    monkeypatch.setattr(qa, "MAX_CONTEXT_PASSAGES", 1)  # the décret only, its article left out
    monkeypatch.setattr(qa, "MAX_RESCUED", 0)
    llm = ScriptedLLM(lambda system: "36 mois [S1].")
    task = Task(id="q", question="Que prévoit le décret exécutif n° 25-9002 sur le CDD ?")
    record, _ = await solve(task, deps=deps(retriever, llm, rewrite=False))
    assert all(c.article != "5" for c in record.citations)


async def test_fused_candidates_the_reranker_dropped_are_still_shown(retriever, monkeypatch):
    from workbench.agent import qa

    async def rerank(query, hits, *, top_n=8):
        return list(hits[3:4])  # a reranker that keeps the fourth candidate only

    monkeypatch.setattr(retriever, "rerank", rerank)
    llm = ScriptedLLM(lambda system: f"36 mois {label_of(system, DEX3.text)}.")
    task = Task(id="q", question="Quelle est la durée maximale du contrat à durée déterminée ?")
    _, trace = await solve(task, deps=deps(retriever, llm, rewrite=False))
    search = trace.steps[0]
    assert len(search.detail["rescued"]) == qa.MAX_RESCUED
    assert "kept from before reranking" in search.title
    assert search.passages[-qa.MAX_RESCUED :] == search.detail["rescued"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("modifiés comme suit : « Art. 14. — … » « Art. 16. — Toute …", ["14", "16"]),
        ("تعدل كما يأتي: “المادّة 1٤ : ...” “المادّة 16: يجب", ["14", "16"]),
        ("« Art. 39 bis. — …", ["39 bis"]),
        ("prévue à l'article 19 ci-dessous, sans nouvelle rédaction", []),
    ],
)
def test_quoted_headings_mark_the_articles_an_amendment_rewrites(text, expected):
    from workbench.agent.qa import _headings

    assert _headings(text) == expected


async def test_an_amending_part_rewrites_its_carried_and_own_headings():
    from types import SimpleNamespace

    from workbench.agent.qa import _rewritten

    base = ART5.model_copy(update={"amends": ("dex-19-379",), "part_count": 3})
    parts = [
        base.model_copy(update={"part": 0, "text": "« Art. 4. — … « Art. 9. — début"}),
        base.model_copy(update={"part": 1, "text": "suite de l'article 9 … « Art. 16. — …"}),
        base.model_copy(update={"part": 2, "text": "fin, voir l'article 19 ci-dessous."}),
    ]

    async def article(passage):
        return parts

    deps = SimpleNamespace(retriever=SimpleNamespace(article=article))
    assert await _rewritten(deps, parts[1]) == {"9", "16"}
    assert await _rewritten(deps, parts[2]) == {"16"}  # art. 19 is only referred to
    single = base.model_copy(
        update={"part_count": 1, "article": "3", "text": "Art. 3. — L'article 5 est modifié : …"}
    )
    parts[:] = [single]
    assert await _rewritten(deps, single) == {"5"}
