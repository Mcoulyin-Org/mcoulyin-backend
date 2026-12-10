import importlib.util
import sys
from pathlib import Path

from workbench.ingest.gazette_text import fold

FORWARD = "المادة 2 : ينشر هذا المرسوم في الجريدة الرسمية للجمهورية الجزائرية الموافق"
REVERSED = "يرئازلجا ةيروهملجا ةيمسرلا ةديرلجا في موسرلما اذه رشني : 2 ةدالما قفاولما"

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "jo_verify.py"
_spec = importlib.util.spec_from_file_location("jo_verify_script", _SCRIPT)
verify = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = verify
_spec.loader.exec_module(verify)


def test_article_headings_not_references() -> None:
    fr = (
        "Article 1er. — Objet.\nArt. 2. — Voir l'article 5 du décret et l'Art. 9.\n"
        "Art. 3 bis. — x\nArt. 4. Engagements du titulaire\n« Art. 17 bis. — quoted"
    )
    assert [verify._article_key(n, s) for n, s in verify.FR_ARTICLE.findall(fr)] == [
        "1", "2", "3 bis", "4", "17 bis"
    ]  # fmt: skip
    ar = fold("المادة الأولى : يهدف. الماد ة 2 : ينشر. لا سيما المادة 4 منه، المادة 5 مكرر :")
    assert [verify._article_key(n, s) for n, s in verify.AR_ARTICLE.findall(ar)] == [
        "1", "2", "5 bis"
    ]  # fmt: skip


def test_sequence_breaks_count_only_real_jumps() -> None:
    assert verify.sequence_breaks(["1", "2", "3", "1", "2", "2 bis", "3"]) == (0, 5)
    assert verify.sequence_breaks(["1", "2", "7", "3"]) == (2, 3)


def test_trigram_f1_is_order_tolerant_and_catches_reversal() -> None:
    assert verify.trigram_f1(FORWARD, FORWARD) == 1.0
    halves = FORWARD.split(" : ")
    assert verify.trigram_f1(FORWARD, halves[1] + " " + halves[0]) > 0.9  # column order
    assert verify.trigram_f1(FORWARD, REVERSED) < 0.3
    assert verify.trigram_f1(FORWARD, "") == 0.0
