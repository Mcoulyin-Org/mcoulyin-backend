from datetime import date

from workbench.ingest import legal_chunk as lc
from workbench.ingest.legal_chunk import Line

# Shaped like gazette_layout output: running header paragraph first on every page. Fictional
# texts with real gazette structure.
COVER = "N° 40\n\nCorrespondant au 31 mai 2021\n\nJOURNAL OFFICIEL"
FR_SOMMAIRE = (
    "2\nJOURNAL OFFICIEL DE LA REPUBLIQUE ALGERIENNE N° 40\n19 Chaoual 1442\n31 mai 2021\n\n"
    "SOMMAIRE\n\nDECRETS\n\n"
    "Décret exécutif n° 21-205 du 8 Chaoual 1442 correspondant au 20 mai 2021 complétant le\n"
    "décret exécutif n° 19-232 du 12 Dhou El Hidja 1440 ..................................... 3\n\n"
    "DECRETS\n\n"
    "Décret exécutif n° 21-205 du 8 Chaoual 1442\n"
    "correspondant au 20 mai 2021 complétant le décret\n"
    "exécutif n° 19-232 du 12 Dhou El Hidja 1440 fixant les\n"
    "missions des agences thématiques de recherche.\n"
    "————\n"
    "Le Premier ministre,\n"
    "Vu la Constitution ;\n"
    "Vu le décret exécutif n° 19-232 du 12 Dhou El Hidja 1440 ;\n"
    "Décrète :\n"
    "Article 1er. — Le présent décret a pour objet de compléter\n"
    "le décret exécutif n° 19-232 susvisé.\n"
    "Art. 2. — L'article 9 du décret exécutif n° 19-232 est complété comme suit :\n"
    "« Art. 9. — L'agence est dotée d'un conseil d'orientation. »"
)
FR_PAGE3 = (
    "3\nJOURNAL OFFICIEL DE LA REPUBLIQUE ALGERIENNE N° 40\n19 Chaoual 1442\n31 mai 2021\n\n"
    "CHAPITRE 2\n"
    "DISPOSITIONS FINALES\n"
    "Art. 3 — Le présent décret sera publié au Journal officiel.\n"
    "Fait à Alger, le 8 Chaoual 1442 correspondant au 20 mai 2021.\n"
    "Abdelaziz DJERAD.\n"
    "ANNEXE\n"
    "Liste des agences\n"
    "H\n"
    "Décret présidentiel du 20 Ramadhan 1442 correspondant\n"
    "au 3 mai 2021 portant nomination d'un directeur.\n"
    "————\n"
    "Par décret présidentiel du 3 mai 2021, M. Untel est nommé directeur."
)
AR_PAGE2 = (
    "2\nالجريدة الرسميّة للجمهورّية الجزائرّية / العدد 4٠\n١٩ شوّال عام ١44٢ ه\n"
    "٣١ مايو سنة ٢٠٢١ م\n\n"
    "مراسيم\n\n"
    "مرسوم تنفيذي رقم ٢١–٢٠٥ مؤرّخ في ٨ شوّال عام ١44٢\n"
    "الموافق ٢٠ مايو سنة ٢٠٢١، يتمم المرسوم\n"
    "التنفيذي رقم ١٩–٢٣٢ المؤرخ في ١٢ ذي الحجة.\n"
    "``````````\n"
    "إنّ الوزير الأول،\n"
    "– وبمقتضى المرسوم التنفيذي رقم 19–232،\n"
    "يرسم ما يأتي :\n"
    "الماد ة الأولى : يتمم المرسوم التنفيذي رقم 19–232.\n"
    "المادّة ٢: تتمم المادة 9 كما يأتي :\n"
    "”المادة 9 : تزود الوكالة بمجلس توجيه.“\n"
    "المادّة ٣: ينشر هذا المرسوم في الجريدة الرّسميّة.\n"
    "حرّر بالجزائر في 8 شوّال عام 1442."
)


def test_issue_texts_articles_and_pieces() -> None:
    issue = lc.chunk_issue([COVER, FR_SOMMAIRE, FR_PAGE3], "fr")
    assert len(issue.sommaire) > 0
    assert [t.text_type for t in issue.texts] == ["decret_executif", "decret_presidentiel"]
    decree, nomination = issue.texts
    assert decree.number == "21-205"
    assert decree.text_date == date(2021, 5, 20)
    assert decree.amends == ["dex-19-232"]
    kinds = [(p.kind, p.article) for p in decree.pieces]
    assert kinds == [("pre", None), ("article", "1"), ("article", "2"), ("article", "3"),
                     ("annex", None)]  # fmt: skip
    pre, art1, art2, art3, annex = decree.pieces
    assert lc.piece_text(pre).endswith("Décrète :")
    assert "« Art. 9." in lc.piece_text(art2)  # quoted article stays in the amending one
    assert art3.label == "Art. 3" and art3.section_path == ("CHAPITRE 2 — DISPOSITIONS FINALES",)
    assert "Fait à Alger" not in lc.piece_text(art3)  # signature dropped
    assert [ln.page for ln in art3.lines] == [3]
    assert lc.piece_text(annex).startswith("ANNEXE")
    assert [p.kind for p in nomination.pieces] == ["body"]
    assert nomination.number is None


def test_keys_and_citations() -> None:
    issue = lc.chunk_issue([COVER, FR_SOMMAIRE, FR_PAGE3], "fr")
    keys = lc.text_keys(issue.texts, "fr")
    assert keys == [("dex-21-205", None), ("dp-20210503-1", None)]
    assert lc.citation_text(issue.texts[0], "fr") == "Décret exécutif n° 21-205"
    assert lc.citation_text(issue.texts[1], "fr") == "Décret présidentiel du 3 mai 2021"
    assert lc.piece_key(issue.texts[0].pieces[1]) == "art1"
    assert lc.piece_key(issue.texts[0].pieces[4]) == "annex1"


def test_arabic_issue_matches_the_french_structure() -> None:
    issue = lc.chunk_issue([COVER, AR_PAGE2], "ar")
    (decree,) = issue.texts
    assert decree.text_type == "decret_executif" and decree.number == "21-205"
    assert decree.text_date == date(2021, 5, 20)
    assert decree.amends == ["dex-19-232"]
    articles = [p for p in decree.pieces if p.kind == "article"]
    assert [p.article for p in articles] == ["1", "2", "3"]  # spaced "الماد ة", quoted "المادة 9"
    assert articles[0].label == "المادة الأولى"
    assert lc.citation_text(decree, "ar") == "المرسوم التنفيذي رقم 21-205"
    assert lc.text_keys(issue.texts, "ar") == [("dex-21-205", None)]


def test_duplicate_keys_and_unnumbered_order() -> None:
    def text(number, d):
        return lc.Text([Line(2, "x")], "arrete", number, d, [], "")

    texts = [text(None, date(2023, 3, 12)), text(None, date(2023, 3, 12)), text("21-09", None),
             text("21-09", None)]  # fmt: skip
    assert lc.text_keys(texts, "fr") == [
        ("arr-20230312-1", None), ("arr-20230312-2", None), ("arr-21-09", None), ("arr-21-09", 2)
    ]  # fmt: skip


def test_number_order_is_fixed_when_only_the_swap_fits() -> None:
    assert lc._number("Décret exécutif n° 21-205 du", "fr") == "21-205"
    assert lc._number("مرسوم رئاسي رقم 232 – 19 مؤرخ", "ar") == "19-232"
    assert lc._number("مرسوم رئاسي رقم 20 – 21 مؤرخ", "ar") == "20-21"  # both fit: kept
    assert lc._number("Ordonnance n° 21-09 du", "fr") == "21-09"


def test_split_lines_keeps_pages_and_every_line() -> None:
    lines = [Line(4, "un deux trois"), Line(4, "quatre cinq"), Line(5, "six sept huit neuf")]
    parts = lc.split_lines(lines, lambda t: len(t.split()), max_tokens=5)
    assert [[ln.page for ln in p] for p in parts] == [[4, 4], [5]]
    assert [ln.text for p in parts for ln in p] == [ln.text for ln in lines]
    long = [Line(7, "a b c. d e f. g h i j k l")]
    parts = lc.split_lines(long, lambda t: len(t.split()), max_tokens=4)
    assert all(len(lc.lines_text(p).split()) <= 4 for p in parts)
    assert " ".join(lc.lines_text(p) for p in parts) == "a b c. d e f. g h i j k l"


def test_unnumbered_heading_never_steals_referenced_number() -> None:
    title = (
        "Arrêté interministériel du 24 Moharram 1442 correspondant au 12 septembre 2020 "
        "fixant les modalités d'application du décret exécutif n° 20-211."
    )
    assert lc._number(title, "fr") is None
    assert lc._number("Décret exécutif n° 20-211 du 12 septembre 2020", "fr") == "20-211"


def test_multi_article_quote_stays_inside_amending_article() -> None:
    lines = [
        Line(10, "Art. 65. — Le code est complété comme suit :"),
        Line(10, "« Art. 403 ter. — Premier alinéa."),
        Line(10, "Art. 403 quater. — Deuxième alinéa."),
        Line(10, "Art. 403. quinquies — Troisième alinéa. »"),
        Line(11, "Art. 66. — Disposition suivante."),
    ]
    pieces = lc.split_pieces(lines, "fr")
    arts = [p for p in pieces if p.kind == "article"]
    assert [p.article for p in arts] == ["65", "66"]
    assert "403 quater" in lc.piece_text(arts[0])
    assert "403. quinquies" in lc.piece_text(arts[0])


def test_arabic_al_muarrakh_mukarrar_5plus_and_unique_article() -> None:
    page = (
        "2\nالجريدة الرسمية للجمهورية الجزائرية / العدد 65\n8 ربيع الثاني عام 1447\n\n"
        "نظام رقم 25-09 المؤرخ في 28 محرم عام 1447 الموافق 24 يوليو عام 2025.\n"
        "يقرر ما يأتي :\n"
        "المادة الوحيدة : تطبق أحكام هذا النظام.\n"
        "المادة 403 مكرر 5 : فقرة أولى.\n"
        "المادة 403 مكرر 11 : فقرة ثانية."
    )
    issue = lc.chunk_issue([COVER, page], "ar")
    (reg,) = issue.texts
    assert reg.text_type == "autre"
    assert reg.number == "25-09"
    assert reg.text_date == date(2025, 7, 24)
    arts = [p for p in reg.pieces if p.kind == "article"]
    assert [p.article for p in arts] == ["1", "403 sexies", "403 duodecies"]
    assert arts[0].label == "المادة الوحيدة"


def test_constitution_and_post_signature_content_preserved() -> None:
    page3 = (
        "3\nJOURNAL OFFICIEL DE LA REPUBLIQUE ALGERIENNE N° 82\n30 décembre 2020\n\n"
        "Décret présidentiel n° 20-442 du 15 Joumada El Oula 1442\n"
        "correspondant au 30 décembre 2020.\n"
        "Décrète :\n"
        "Article 1er. — La révision constitutionnelle est promulguée.\n"
        "Fait à Alger, le 30 décembre 2020.\n"
        "Abdelmadjid TEBBOUNE.\n"
        "CONSTITUTION\n"
        "DE LA REPUBLIQUE ALGERIENNE DEMOCRATIQUE ET POPULAIRE\n"
        "PREAMBULE\n"
        "Le peuple algérien est un peuple libre.\n"
        "Article 1er. — L'Algérie est une République.\n"
        "Art. 2. — L'Islam est la religion de l'Etat."
    )
    issue = lc.chunk_issue([COVER, page3], "fr")
    assert len(issue.texts) == 2
    decree, const = issue.texts
    assert decree.number == "20-442"
    assert const.text_date == date(2020, 12, 30)
    assert [p.article for p in const.pieces if p.kind == "article"] == ["1", "2"]


def test_false_headings_and_toc_lines_rejected_and_hyphens_rejoined() -> None:
    assert lc._heading_match("Règlement des différends", "fr") is None
    assert lc._heading_match("Arrêté du ...... portant agrément", "fr") is None
    assert lc._article_heading("Article 1er. Terminologie ...................... 4", "fr") is None
    assert lc.lines_text([Line(2, "minis-"), Line(2, "tère")]) == "ministère"
    som = [Line(2, "Décret exécutif n° 21-205 .......... 3")]
    texts = [
        lc.Text([Line(3, "Décret exécutif n° 21-205")], "decret_executif", "21-205", None, [], "")
    ]
    assert lc.sommaire_match(som, texts) == (1, 1)


def test_clean_repairs_french_amounts_only():
    assert lc.clean("(641 .711 .000 DA)", "fr") == "(641.711.000 DA)"
    assert lc.clean("(641 .711 .000 DA)", "ar") == "(641 .711 .000 DA)"  # Arabic tables differ
