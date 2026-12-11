"""The language an answer is written in, from the script of the text it answers."""

import re

from workbench.legal.models import Language

_QUOTED = re.compile(r"«[^»]*»|“[^”]*”|\"[^\"]*\"")  # a quoted term from the other edition
_ARABIC_LETTER = re.compile("[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")


def script_language(text: str) -> Language:
    """Arabic if most letters outside quotes are Arabic, else French (English included).

    By script count, not a language identifier: a French question quoting an Arabic term
    ("que signifie « خدمة مؤداة » ?") is still French, and the other way round.
    """
    letters = [ch for ch in _QUOTED.sub(" ", text) if ch.isalpha()]
    letters = letters or [ch for ch in text if ch.isalpha()]  # only a quote: count it
    arabic = sum(1 for ch in letters if _ARABIC_LETTER.match(ch))
    return "ar" if arabic > len(letters) - arabic else "fr"
