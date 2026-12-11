"""render_legal: citations, inline references and passage IDs come from metadata, not the model."""

import pytest

from tests.legal_helpers import fixture_passages, passage
from workbench.answer import article_reference, citation_text, render_legal
from workbench.legal.models import AnswerRecord, Citation

ART5 = passage("f2025090.loi-25-9001.art5.0")
ART12BIS = passage("f2025090.loi-25-9001.art12bis.0")
ART20_0 = passage("f2025090.loi-25-9001.art20.0")
ART20_1 = passage("f2025090.loi-25-9001.art20.1")
DEX3 = passage("f2025090.dex-25-9002.art3.0")
PRE = passage("f2025090.loi-25-9001.pre.0")
ARRETE = passage("f2025090.arr-20251113-1.art2.0")
AR_ART5 = passage("a2025090.loi-25-9001.art5.0")
AR_ART1 = passage("a2025090.loi-25-9001.art1.0")
TWINS = {p.passage_id: p for p in fixture_passages()}


def test_a_label_becomes_the_text_and_article_of_its_passage():
    out = render_legal("La durée maximale est de 24 mois [S1].", [ART5], "fr")
    assert out.answer == "La durée maximale est de 24 mois (Loi n° 25-9001, art. 5)."
    assert out.citations == [Citation(text="Loi n° 25-9001", article="5")]
    assert out.passages == ["f2025090.loi-25-9001.art5.0"]
    assert out.grounded


def test_adjacent_labels_make_one_reference_in_order_of_use():
    out = render_legal("Elle est portée à 36 mois [S2] [S1].", [ART5, DEX3], "fr")
    assert out.answer == (
        "Elle est portée à 36 mois (Décret exécutif n° 25-9002, art. 3 ; Loi n° 25-9001, art. 5)."
    )
    assert out.passages == [DEX3.passage_id, ART5.passage_id]
    assert [c.text for c in out.citations] == ["Décret exécutif n° 25-9002", "Loi n° 25-9001"]


@pytest.mark.parametrize("labels", ["[S1, S2]", "[S1][S2]", "【S1】［2］", "[1, 2]", "[S1,S2,S1]"])
def test_label_spellings_models_use_are_accepted(labels):
    out = render_legal(f"Texte {labels}.", [ART5, DEX3], "fr")
    assert out.passages == [ART5.passage_id, DEX3.passage_id]
    assert out.invalid_labels == 0


def test_both_parts_of_a_split_article_give_one_citation_and_two_passages():
    out = render_legal(
        "Un entretien préalable [S1], huit jours au moins [S2].", [ART20_0, ART20_1], "fr"
    )
    assert out.citations == [Citation(text="Loi n° 25-9001", article="20")]
    assert out.passages == [ART20_0.passage_id, ART20_1.passage_id]
    assert out.answer.count("(Loi n° 25-9001, art. 20)") == 2


def test_a_preamble_is_a_passage_but_not_a_citation():
    out = render_legal("Promulguée par le Président [S1].", [PRE], "fr")
    assert out.answer == "Promulguée par le Président (Loi n° 25-9001)."
    assert out.citations == []
    assert out.passages == [PRE.passage_id]


def test_a_preamble_cited_with_an_article_of_its_text_does_not_repeat_the_text():
    out = render_legal("Six mois [S1, S2].", [ART5, PRE], "fr")
    assert out.answer == "Six mois (Loi n° 25-9001, art. 5)."
    assert out.citations == [Citation(text="Loi n° 25-9001", article="5")]
    assert out.passages == [ART5.passage_id, PRE.passage_id]  # still shown as a source
    other = render_legal("Six mois [S1, S2].", [DEX3, PRE], "fr")
    assert other.answer == "Six mois (Décret exécutif n° 25-9002, art. 3 ; Loi n° 25-9001)."


def test_labels_outside_the_list_are_dropped_and_counted():
    out = render_legal("Vrai [S1], inventé [S7] et [doc-1].", [ART5], "fr")
    assert out.answer == "Vrai (Loi n° 25-9001, art. 5), inventé et."
    assert out.invalid_labels == 2
    assert out.passages == [ART5.passage_id]
    assert not out.grounded


def test_french_spacing_before_punctuation_is_kept():
    out = render_legal("Quelle est la durée ? 24 mois [S1] ; pas plus.", [ART5], "fr")
    assert out.answer == "Quelle est la durée ? 24 mois (Loi n° 25-9001, art. 5) ; pas plus."


def test_an_answer_without_labels_is_not_grounded():
    out = render_legal("La durée est de 24 mois.", [ART5], "fr")
    assert out.citations == [] and out.passages == [] and not out.grounded


@pytest.mark.parametrize(
    "reply",
    [
        "NOT_FOUND Aucun passage ne précise ce point [S1].",
        "**NOT_FOUND:** Aucun passage ne précise ce point.",
        "[S1] NOT_FOUND Aucun passage ne précise ce point.",
    ],
)
def test_not_found_keeps_the_reason_and_no_sources(reply):
    out = render_legal(reply, [ART5], "fr")
    assert out.not_found and not out.grounded
    assert out.answer == "Aucun passage ne précise ce point."
    assert out.citations == [] and out.passages == []


def test_an_arabic_answer_uses_the_arabic_forms():
    out = render_legal(
        "المدة القصوى 24 شهرا [S1]، وفقا للمادة الأولى [S2].", [AR_ART5, AR_ART1], "ar"
    )
    assert out.answer == (
        "المدة القصوى 24 شهرا (القانون رقم 25-9001، المادة 5)، "
        "وفقا للمادة الأولى (القانون رقم 25-9001، المادة الأولى)."
    )
    assert out.citations == [
        Citation(text="القانون رقم 25-9001", article="5"),
        Citation(text="القانون رقم 25-9001", article="1"),
    ]


def test_an_arabic_answer_citing_a_french_passage_names_the_text_in_arabic():
    out = render_legal("ترفع المدة إلى 36 شهرا [S1].", [DEX3], "ar")
    assert out.citations == [Citation(text="المرسوم التنفيذي رقم 25-9002", article="3")]
    assert out.passages == [DEX3.passage_id]  # the passage actually used, not its twin


def test_citation_text_prefers_the_twin_then_the_canonical_form():
    assert citation_text(ART5, "fr") == "Loi n° 25-9001"
    assert citation_text(AR_ART5, "fr", TWINS) == "Loi n° 25-9001"
    assert citation_text(AR_ART5, "fr") == "Loi n° 25-9001"  # no twins: canonical form
    assert citation_text(ARRETE, "fr", TWINS) == "Arrêté du 13 novembre 2025"


def test_an_unnumbered_text_with_no_twin_is_named_by_type_and_date_in_the_answer_language():
    assert citation_text(ARRETE, "ar", TWINS) == "القرار المؤرخ في 13 نوفمبر 2025"


@pytest.mark.parametrize(
    ("article", "fr", "ar"),
    [
        ("5", "art. 5", "المادة 5"),
        ("1", "art. 1er", "المادة الأولى"),
        ("12 bis", "art. 12 bis", "المادة 12 مكرر"),
        ("7 ter", "art. 7 ter", "المادة 7 مكرر 2"),
    ],
)
def test_article_references(article, fr, ar):
    assert article_reference(article, "fr") == fr
    assert article_reference(article, "ar") == ar


def test_the_output_makes_a_valid_answer_record():
    out = render_legal("Texte [S1] [S2] [S3] [S4] [S1].", [ART5, ART12BIS, PRE, ARRETE], "fr")
    record = AnswerRecord(
        id="q01", answer=out.answer, refused=False, citations=out.citations, passages=out.passages
    )
    assert record.passages == [
        ART5.passage_id,
        ART12BIS.passage_id,
        PRE.passage_id,
        ARRETE.passage_id,
    ]
    assert [c.article for c in record.citations] == ["5", "12 bis", "2"]


def test_placeholders_are_kept_when_asked_and_labels_still_render():
    reply = "Entre [NOM DE L'EMPLOYEUR] et [NOM], pour 24 mois [S1] ; inventé [S9] le [DATE]."
    out = render_legal(reply, [ART5], "fr", placeholders=True)
    assert out.answer == (
        "Entre [NOM DE L'EMPLOYEUR] et [NOM], pour 24 mois (Loi n° 25-9001, art. 5) ; inventé "
        "le [DATE]."
    )
    assert out.invalid_labels == 1 and out.passages == [ART5.passage_id]


def test_without_the_flag_a_placeholder_is_an_invalid_label():
    out = render_legal("Entre [NOM] et 24 mois [S1].", [ART5], "fr")
    assert out.answer == "Entre et 24 mois (Loi n° 25-9001, art. 5)."
    assert out.invalid_labels == 1
