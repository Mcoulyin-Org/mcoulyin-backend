"""Draft templates: matching, outlines, and what they add to the drafting prompts."""

import re

import pytest

from workbench.agent.draft_templates import (
    GENERIC,
    PLACEHOLDER_RULES,
    TEMPLATES,
    by_key,
    choices,
    match,
    outline,
    pick,
    search_topics,
)
from workbench.llm.prompts import build_brief_prompt, build_draft_prompt


@pytest.mark.parametrize(
    ("brief", "key"),
    [
        (
            "Contrat de prestation avec une auto-entrepreneur, développeuse web fictive.",
            "auto_entrepreneur_services",
        ),
        (
            "Convention avec un auto-entrepreneur micro-importateur de pièces fictives.",
            "micro_import_supply",
        ),
        (
            "Marché public de fournitures passé par un service contractant fictif.",
            "public_procurement",
        ),
        ("Un fonds fictif entre au capital d'une start-up labellisée.", "startup_investment"),
        ("Demande de label « start-up » pour une SARL fictive.", "startup_label_application"),
        ("عقد خدمات مع مقاول ذاتي وهمي", "auto_entrepreneur_services"),
        ("صفقة عمومية بين مصلحة متعاقدة وهمية وشركة", "public_procurement"),
        ("طلب الحصول على وسم «مؤسسة ناشئة» لشركة وهمية", "startup_label_application"),
        ("مشروع في إطار نظام القطاعات للاستثمار", "investment_project"),
        ("Bail d'habitation fictif.", "generic"),
    ],
)
def test_match_picks_the_most_specific_template(brief, key):
    assert match("", brief).key == key


def test_the_document_type_wins_over_the_brief():
    assert match("marché public", "un auto-entrepreneur fictif").key == "public_procurement"


def test_pick_trusts_a_known_key_and_falls_back_on_keywords():
    assert pick("public_procurement", "", "").key == "public_procurement"
    assert pick("made_up", "", "Demande de label start-up").key == "startup_label_application"
    assert pick(None, "contrat", "rien") is GENERIC
    assert pick("generic", "marché public", "").key == "public_procurement"


def test_every_template_has_both_languages_and_no_article_numbers():
    for template in (*TEMPLATES, GENERIC):
        assert by_key(template.key) is template
        for language in ("fr", "ar"):
            assert template.name[language] and template.sections[language]
            text = " ".join((*template.sections[language], *template.topics[language]))
            assert not re.search(r"\d|\bart\.|المادة", text)  # rules come from passages only
        assert len(template.sections["fr"]) == len(template.sections["ar"])
        assert all(w == w.casefold() for w in template.keywords)


def test_outline_and_topics():
    template = by_key("public_procurement")
    assert outline(template, "fr").splitlines()[0] == "1. Parties"
    assert outline(template, "ar").splitlines()[0] == "1. الأطراف"
    topics = search_topics(template, "ar")
    assert len(topics) == template.topic_limit == 6 and set(topics) <= set(template.topics["ar"])
    assert search_topics(template, "fr", limit=2) == list(template.topics["fr"][:2])
    startup = by_key("startup_investment")
    assert search_topics(startup, "fr") == list(startup.topics["fr"])  # others keep 2
    assert search_topics(GENERIC, "fr") == []


def test_brief_prompt_lists_the_templates():
    system, _ = build_brief_prompt("brief", "instruction", templates=choices())
    assert '"template"' in system
    assert "- public_procurement: marché public" in system
    assert "- generic:" in system
    bare, _ = build_brief_prompt("brief", "instruction")
    assert "Document models" not in bare


def test_draft_prompt_carries_the_outline_and_placeholder_rules():
    template = by_key("auto_entrepreneur_services")
    system, _ = build_draft_prompt(
        "brief",
        "instruction",
        "contrat",
        "fr",
        [],
        [],
        [],
        outline=outline(template, "fr"),
        placeholders=PLACEHOLDER_RULES["fr"],
    )
    assert "3. Statut du prestataire auto-entrepreneur" in system
    assert "[NOM DU <RÔLE>]" in system
    bare, _ = build_draft_prompt("brief", "instruction", "contrat", "fr", [], [], [])
    assert "Use these sections" not in bare and "Placeholders by kind" not in bare
