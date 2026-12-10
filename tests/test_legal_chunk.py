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
