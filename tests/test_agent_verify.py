"""The verifier: claims, verdicts, what gets dropped, and how the Q&A loop uses it."""

import json

import pytest

from tests.legal_helpers import make_passage_retriever, passage
from tests.test_agent_qa import ScriptedLLM, deps, label_of
from workbench.agent import solve
from workbench.agent.verify import parse_verdicts, split_claims, verify_reply
from workbench.legal.models import Citation, Task
from workbench.llm.client import GenerationResult, GenerationUsage

ART5 = passage("f2025090.loi-25-9001.art5.0")
DEX3 = passage("f2025090.dex-25-9002.art3.0")
ART12BIS = passage("f2025090.loi-25-9001.art12bis.0")
PASSAGES = [ART5, DEX3, ART12BIS]


def verdict(*supported):
    return json.dumps({"claims": [{"id": i, "supported": s} for i, s in enumerate(supported, 1)]})


class OneCall:
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    async def __call__(self, system, user):
        self.prompts.append((system, user))
        if isinstance(self.reply, GenerationResult):
            return self.reply
        return GenerationResult(self.reply, GenerationUsage(llm_calls=1))


def test_claims_rejoin_to_the_reply_and_carry_their_labels():
    reply = "Voici la règle :\n- 24 mois [S1].\n- Puis 36 mois. [S2] Six mois d'essai [S3, S9]."
    claims = split_claims(reply, 3)
    assert "".join(c.text for c in claims) == reply
    assert [c.labels for c in claims] == [(), (1,), (2,), (3,)]


def test_french_spacing_does_not_split_a_question_mark_from_its_sentence():
    claims = split_claims("Quelle durée ? 24 mois [S1].", 1)
    assert [c.labels for c in claims] == [(), (1,)]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (verdict(True, False), {1: True, 2: False}),
        ('Voici : {"claims": [{"id": "2", "supported": "non"}]}', {2: False}),
        ('{"claims": [{"id": 1, "supported": "peut-être"}]}', None),
        ("pas de JSON", None),
        ('{"claims": "oui"}', None),
    ],
)
def test_parse_verdicts(reply, expected):
    assert parse_verdicts(reply) == expected


async def test_unsupported_claims_are_dropped_and_the_rest_kept():
    reply = (
        "Introduction.\n24 mois au plus [S1]. Le contrat est gratuit [S2]. Essai de six mois [S3]."
    )
    call = OneCall(verdict(True, False, True))
    checked = await verify_reply(reply, PASSAGES, call)
    assert checked.reply == "Introduction.\n24 mois au plus [S1]. Essai de six mois [S3]."
    assert checked.dropped == ["Le contrat est gratuit."]
    assert checked.checked == 3 and checked.kept_any


async def test_the_prompt_shows_only_cited_passages_under_their_answer_labels():
    call = OneCall(verdict(True))
    await verify_reply("Six mois d'essai [S3].", PASSAGES, call)
    system, user = call.prompts[0]
    assert "[S3]" in system and ART12BIS.text in system
    assert ART5.text not in system and DEX3.text not in system
    assert "1. Six mois d'essai. (cites S3)" in user


async def test_a_label_after_the_full_stop_survives_when_the_next_claim_goes():
    checked = await verify_reply(
        "24 mois. [S1] Gratuit [S2].", PASSAGES, OneCall(verdict(True, False))
    )
    assert checked.reply == "24 mois. [S1]"


TWO_CLAIMS = "Le CDD dure dix ans. [S1] La période d'essai est de six mois. [S2]"


async def test_a_dropped_claims_trailing_label_does_not_move_to_the_next_claim():
    checked = await verify_reply(TWO_CLAIMS, PASSAGES, OneCall(verdict(False, True)))
    assert checked.reply == "La période d'essai est de six mois. [S2]"


async def test_a_dropped_last_claim_takes_its_trailing_label_with_it():
    checked = await verify_reply(TWO_CLAIMS, PASSAGES, OneCall(verdict(True, False)))
    assert checked.reply == "Le CDD dure dix ans. [S1]"


async def test_no_label_is_left_when_every_claim_is_dropped():
    checked = await verify_reply(TWO_CLAIMS, PASSAGES, OneCall(verdict(False, False)))
    assert checked.reply == ""


async def test_nothing_to_check_costs_no_call():
    call = OneCall(verdict(True))
    checked = await verify_reply("Aucune étiquette ici.", PASSAGES, call)
    assert checked.checked == 0 and call.prompts == []


@pytest.mark.parametrize(
    "reply",
    ["pas de JSON", GenerationResult(None, GenerationUsage(llm_calls=1), "rate_limited")],
)
async def test_an_unusable_verdict_keeps_the_reply(reply):
    checked = await verify_reply("24 mois [S1].", PASSAGES, OneCall(reply))
    assert checked.reply == "24 mois [S1]." and checked.error and checked.dropped == []


async def test_a_claim_missing_from_the_verdict_is_kept():
    checked = await verify_reply("24 mois [S1]. 36 mois [S2].", PASSAGES, OneCall(verdict(False)))
    assert checked.reply == "36 mois [S2]."


# --- in the Q&A loop ------------------------------------------------------------------------


@pytest.fixture
async def retriever(tmp_path):
    retriever = await make_passage_retriever(tmp_path)
    yield retriever
    await retriever.client.close()


async def test_the_loop_answers_with_only_the_supported_claims(retriever):
    def answer(system):
        dex, art5 = label_of(system, "36"), label_of(system, ART5.text)
        return f"36 mois {dex}. Le CDD est renouvelable sans limite {art5}."

    llm = ScriptedLLM(answer, verdict(True, False))
    record, trace = await solve(
        Task(id="q01", question="durée maximale du contrat à durée déterminée"),
        deps=deps(retriever, llm, rewrite=False, verify=True),
    )
    assert record.citations == [Citation(text="Décret exécutif n° 25-9002", article="3")]
    assert record.passages == [DEX3.passage_id]
    assert "renouvelable" not in record.answer
    step = trace.steps[-1]
    assert step.kind == "verify" and step.detail["dropped"] == [
        "Le CDD est renouvelable sans limite."
    ]
    assert trace.llm_calls == 2


async def test_the_loop_refuses_when_no_claim_holds_up(retriever):
    llm = ScriptedLLM(
        lambda system: f"Le CDD dure dix ans {label_of(system, ART5.text)}.", verdict(False)
    )
    record, trace = await solve(
        Task(id="q02", question="durée maximale du contrat à durée déterminée"),
        deps=deps(retriever, llm, rewrite=False, verify=True),
    )
    assert record.refused and trace.outcome == "refused"


async def test_a_label_after_the_full_stop_does_not_outlive_its_dropped_claim(retriever):
    llm = ScriptedLLM(
        lambda system: f"Le CDD dure dix ans. {label_of(system, ART5.text)}", verdict(False)
    )
    record, trace = await solve(
        Task(id="q04", question="durée maximale du contrat à durée déterminée"),
        deps=deps(retriever, llm, rewrite=False, verify=True),
    )
    assert record.refused and record.citations == []
    assert trace.outcome == "refused"


async def test_the_loop_keeps_the_answer_when_the_verifier_fails(retriever):
    failed = GenerationResult(None, GenerationUsage(llm_calls=1), "provider_5xx")
    llm = ScriptedLLM(lambda system: f"24 mois {label_of(system, ART5.text)}.", failed)
    record, trace = await solve(
        Task(id="q03", question="durée maximale du contrat à durée déterminée"),
        deps=deps(retriever, llm, rewrite=False, verify=True),
    )
    assert not record.refused
    assert "skipped" in trace.steps[-1].title


def test_list_items_are_verified_with_their_lead_in():
    from workbench.agent.verify import in_context, split_claims

    reply = (
        "Ils ne peuvent exercer [S1].\n"
        "Pendant deux (2) ans, il leur est interdit :\n"
        "- d'exercer une activité [S1].\n"
        "2) d'avoir des intérêts [S1].\n"
        "Le délai court dès la fin des fonctions [S2].\n"
        "- un tiret sans introduction [S2]."
    )
    lead = "(context, not judged: Pendant deux (2) ans, il leur est interdit :)"
    assert in_context(split_claims(reply, 2)) == [
        "Ils ne peuvent exercer.",
        "Pendant deux (2) ans, il leur est interdit :",
        f"{lead} - d'exercer une activité.",
        f"{lead} 2) d'avoir des intérêts.",
        "Le délai court dès la fin des fonctions.",
        "- un tiret sans introduction.",
    ]


async def test_a_dropped_list_item_leaves_its_lead_in():
    reply = "Il est interdit :\n- d'exercer [S1].\n- de voler [S1]."
    call = OneCall(verdict(True, False))
    checked = await verify_reply(reply, PASSAGES, call)
    assert checked.reply == "Il est interdit :\n- d'exercer [S1]."
    claim = "1. (context, not judged: Il est interdit :) - d'exercer. (cites S1)"
    assert claim in call.prompts[0][1]


async def test_a_claim_is_judged_with_the_other_parts_of_its_article():
    part1 = ART5.model_copy(update={"passage_id": "f2025090.loi-25-9001.art5.1", "text": "suite"})
    passages = [ART5, DEX3, part1]
    call = OneCall(verdict(True, True))
    await verify_reply("Trois exemplaires [S1]. Le décret dit autre chose [S2].", passages, call)
    system, user = call.prompts[0]
    assert "1. Trois exemplaires. (cites S1, S3)" in user  # part .1 of the same article
    assert "2. Le décret dit autre chose. (cites S2)" in user  # another text: alone
    assert "[S3]" in system and "suite" in system
