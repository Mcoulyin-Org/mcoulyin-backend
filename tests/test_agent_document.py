"""A user's document as numbered clauses, and finding a quote in them."""

from workbench.agent.document import Clause, find_quote, split_clauses


def test_clauses_start_at_article_headings_and_keep_their_page():
    pages = [(1, "Préambule\nArticle 1 — Objet\nTexte un."), (2, "Art. 2 — Durée\nTexte deux.")]
    clauses, cut = split_clauses(pages)
    assert [(c.id, c.title, c.page) for c in clauses] == [
        ("C1", "Préambule", 1),
        ("C2", "Article 1 — Objet", 1),
        ("C3", "Art. 2 — Durée", 2),
    ]
    assert not cut


def test_arabic_and_numbered_headings():
    clauses, _ = split_clauses(
        [(None, "المادة الأولى: الموضوع\nنص.\nالمادة 2: المدة\nنص.\n3. Fin\nx")]
    )
    assert [c.title for c in clauses] == ["المادة الأولى: الموضوع", "المادة 2: المدة", "3. Fin"]


def test_without_headings_paragraphs_are_clauses():
    clauses, _ = split_clauses([(1, "Premier paragraphe.\nSuite.\n\nSecond paragraphe.")])
    assert [c.text for c in clauses] == ["Premier paragraphe.\nSuite.", "Second paragraphe."]


def test_a_long_document_is_cut_and_says_so():
    text = "\n".join(f"Article {i}\n" + "mot " * 400 for i in range(1, 40))
    clauses, cut = split_clauses([(1, text)])
    assert cut and 1 < len(clauses) < 39


def test_find_quote_ignores_case_and_spacing():
    clauses = [Clause("C1", "t", "Le contrat est conclu\npour 48 mois.", 1)]
    assert find_quote("CONCLU pour 48", clauses) == clauses[0]
    assert find_quote("pour 24 mois", clauses) is None
    assert find_quote("48", clauses) is None  # too short to locate


def test_bold_markdown_headings_start_clauses():
    text = (
        "# CDD\n\n**ENTRE LES SOUSSIGNÉS :**\nL'employeur et le salarié.\n\n"
        "**Article 1 : Objet**\nCadre comptable.\n\n__Article 2 — Durée__\nTrente mois.\n\n"
        "**المادة 3: فترة التجربة**\nستة أشهر."
    )
    clauses, _ = split_clauses([(None, text)])
    assert [c.title for c in clauses] == [
        "# CDD",
        "**Article 1 : Objet**",
        "__Article 2 — Durée__",
        "**المادة 3: فترة التجربة**",
    ]
    assert "ENTRE LES SOUSSIGNÉS" in clauses[0].text  # ordinary bold text is not a heading
