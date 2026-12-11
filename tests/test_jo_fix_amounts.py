import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location(
        "jo_fix_amounts", ROOT / "scripts" / "jo_fix_amounts.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["jo_fix_amounts"] = module
    spec.loader.exec_module(module)
    return module


def test_repair_fixes_the_text_fields_and_is_idempotent():
    repair = _script().repair
    record = {
        "passage_id": "f2023046.dp-23-243.art2.0",
        "text": "Il est ouvert un crédit de (641 .711 .000 DA).",
        "embed_text": "Décret présidentiel\nIl est ouvert un crédit de (641 .711 .000 DA).",
        "text_title": "Décret présidentiel portant transfert de crédits",
        "article": "2",
    }
    assert repair(record) is True
    assert record["text"] == "Il est ouvert un crédit de (641.711.000 DA)."
    assert record["embed_text"].endswith("(641.711.000 DA).")
    assert record["passage_id"] == "f2023046.dp-23-243.art2.0" and record["article"] == "2"
    assert repair(record) is False
