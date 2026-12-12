"""The verifier: drop the claims of a reply that their cited passages do not state (PRD FR-3).

Works on the model's raw reply, before rendering. The reply is cut into claims (sentences or
list lines) with the ``[S#]`` labels each one carries; one LLM call judges every labelled claim
against the passages it cites; unsupported claims are removed. Unlabelled lines (an intro, a
transition) are kept: they cite nothing, so they put no citation at risk.

It fails open: an unusable verdict keeps the reply as it was. A false refusal costs as much as a
wrong citation, and the renderer already guarantees every citation names a retrieved passage.
"""

import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from workbench.agent.budget import json_object
from workbench.answer import cited_labels, strip_labels
from workbench.legal.models import Passage
from workbench.llm.client import GenerationResult, GenerationUsage
from workbench.llm.prompts import build_verify_prompt

Call = Callable[[str, str], Awaitable[GenerationResult]]

# A claim ends at a sentence end followed by spaces, or at a line break (list items).
_BOUNDARY = re.compile(r"(?<=[.!?؟])[ \t]+|\n+")
_LEADING_LABELS = re.compile(r"^\s*(?:[\[【［][^\[\]【】［］]*[\]】］]\s*)+")
_LIST_ITEM = re.compile(r"^(?:[-*•–]|\d{1,2}[.)])\s+")
CONTEXT_OPEN, CONTEXT_CLOSE = "(context, not judged: ", ")"
_TRUE = {"true", "yes", "oui", "supported", "1"}
_FALSE = {"false", "no", "non", "unsupported", "not supported", "0"}


@dataclass(frozen=True)
class Claim:
    text: str  # as written, labels and trailing whitespace included
    labels: tuple[int, ...]  # the passages it cites (1-based), leading labels included


@dataclass(frozen=True)
class Verification:
    reply: str  # the reply with unsupported claims removed (the input when nothing was checked)
    checked: int  # labelled claims sent to the verifier
    dropped: list[str] = field(default_factory=list)  # removed claims, labels stripped
    usage: GenerationUsage = GenerationUsage(llm_calls=0)
    error: str | None = None  # why the verdict was not applied, if it was not

    @property
    def kept_any(self) -> bool:
        return self.checked > len(self.dropped)


def split_claims(reply: str, count: int) -> list[Claim]:
    """Cut ``reply`` into claims; joining their texts gives ``reply`` back.

    A label placed after the full stop ("… 36 mois. [S1] Ensuite …") belongs to the claim
    before it, not to the next one.
    """
    pieces: list[str] = []
    start = 0
    for boundary in _BOUNDARY.finditer(reply):
        pieces.append(reply[start : boundary.end()])
        start = boundary.end()
    if start < len(reply):
        pieces.append(reply[start:])
    leading = [_LEADING_LABELS.match(piece) for piece in pieces]
    claims = []
    for i, piece in enumerate(pieces):
        body = piece[leading[i].end() :] if leading[i] else piece
        own = cited_labels(body, count)
        nxt = leading[i + 1] if i + 1 < len(pieces) else None
        carried = cited_labels(nxt.group(0), count) if nxt else []
        claims.append(Claim(piece, tuple(dict.fromkeys([*own, *carried]))))
    return claims


def in_context(claims: Sequence[Claim]) -> list[str]:
    """Each claim's text as the verifier should read it: labels removed, and a list item led by
    the line that introduces it.

    "Ils ne peuvent, pendant deux ans : / - exercer une activité [S1]" would otherwise send the
    bare "- exercer une activité", whose subject and limits are in the lead-in, and a correct
    item gets judged unsupported. Only the item is dropped if it fails, never its lead-in.

    The lead-in is marked as context: it cites nothing, is kept whatever the verdict, and may
    hold facts from a passage the item does not cite ("Les personnes visées à l'article 40 …").
    Judged as part of the item, it made correct items fail.
    """
    texts: list[str] = []
    lead = ""
    for claim in claims:
        text = strip_labels(claim.text).strip()
        if lead and _LIST_ITEM.match(text):
            texts.append(f"{CONTEXT_OPEN}{lead}{CONTEXT_CLOSE} {text}")
            continue
        lead = text if text.endswith((":", "：")) else ""
        texts.append(text)
    return texts


def parse_verdicts(reply: str) -> dict[int, bool] | None:
    """``{claim id: supported}`` from the verifier's reply, or None when it is unusable."""
    data = json_object(reply)
    items = data.get("claims") if data else None
    if not isinstance(items, list):
        return None
    verdicts: dict[int, bool] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        claim_id, value = item.get("id"), item.get("supported")
        if isinstance(claim_id, str) and claim_id.strip().isdigit():
            claim_id = int(claim_id)
        if not isinstance(claim_id, int) or isinstance(claim_id, bool):
            continue
        if isinstance(value, bool):
            verdicts[claim_id] = value
        elif isinstance(value, str) and value.strip().lower() in _TRUE | _FALSE:
            verdicts[claim_id] = value.strip().lower() in _TRUE
    return verdicts or None


def with_sibling_parts(labels: Sequence[int], passages: Sequence[Passage]) -> tuple[int, ...]:
    """``labels`` plus the labels of the other given parts of the same article.

    A long article is split into parts (``….art2.0``, ``….art2.1``, …). The model often cites
    the part with the article's heading for a sentence whose words are in the next part, and
    judged against the cited part alone a correct claim gets dropped. Parts are siblings when
    their passage IDs differ only in the part number.
    """
    article = {p.passage_id.rsplit(".", 1)[0] for p in (passages[n - 1] for n in labels)}
    siblings = [
        n
        for n, p in enumerate(passages, start=1)
        if n not in labels and p.passage_id.rsplit(".", 1)[0] in article
    ]
    return (*labels, *siblings)


@dataclass(frozen=True)
class Verdicts:
    """Which claims their passages state: ``supported[k]`` for the k-th claim (0-based)."""

    supported: list[bool | None]  # None: not judged (left out of the verdict, or no call)
    usage: GenerationUsage = GenerationUsage(llm_calls=0)
    error: str | None = None


async def verify_claims(
    claims: Sequence[tuple[str, Sequence[int]]],
    passages: Sequence[Passage],
    call: Call,
    *,
    drafting: bool = False,
) -> Verdicts:
    """Judge each (claim text, cited labels) against those passages, in one call.

    ``passages[0]`` is ``[S1]``. Claims with no label are not judged. A claim is judged against
    its cited passages and their sibling parts (``with_sibling_parts``). On a failed call or an
    unusable verdict, nothing is judged and ``error`` says why.
    """
    judged = [
        (i, text, with_sibling_parts(labels, passages))
        for i, (text, labels) in enumerate(claims)
        if labels
    ]
    supported: list[bool | None] = [None] * len(claims)
    if not judged:
        return Verdicts(supported)
    cited = sorted({n for _, _, labels in judged for n in labels})
    system, user = build_verify_prompt(
        [(k, text, labels) for k, (_, text, labels) in enumerate(judged, start=1)],
        [(n, passages[n - 1]) for n in cited],
        drafting=drafting,
    )
    result = await call(system, user)
    if not result.ok:
        return Verdicts(supported, result.usage, result.error)
    verdicts = parse_verdicts(result.text or "")
    if verdicts is None:
        return Verdicts(supported, result.usage, "invalid_verdict")
    for k, (i, _, _) in enumerate(judged, start=1):
        supported[i] = verdicts.get(k)
    return Verdicts(supported, result.usage)


async def verify_reply(
    reply: str, passages: Sequence[Passage], call: Call, *, drafting: bool = False
) -> Verification:
    """Check every labelled claim of ``reply`` against its passages in one call.

    ``passages[0]`` is ``[S1]``, as in the answer prompt. A claim the verdict leaves out is
    kept. A label written after a claim's full stop goes with that claim, never to the next
    one, so no kept sentence cites a rejected claim's passage. ``drafting``:
    ``reply`` is a draft, whose sentences apply the law to the parties' own terms.
    """
    claims = split_claims(reply, len(passages))
    labelled = [i for i, c in enumerate(claims) if c.labels]
    if not labelled:
        return Verification(reply, 0)
    verdicts = await verify_claims(
        list(zip(in_context(claims), (c.labels for c in claims), strict=True)),
        passages,
        call,
        drafting=drafting,
    )
    if verdicts.error:
        return Verification(reply, len(labelled), usage=verdicts.usage, error=verdicts.error)
    drop = {i for i in labelled if verdicts.supported[i] is False}
    kept = []
    for i, claim in enumerate(claims):
        # A claim's leading labels belong to the claim before it ("… dix ans. [S1] Six …"):
        # they go when that claim goes, whatever happens to this one.
        leading = _LEADING_LABELS.match(claim.text)
        if i not in drop:
            kept.append(claim.text[leading.end() :] if leading and i - 1 in drop else claim.text)
        elif leading and i - 1 not in drop:
            kept.append(leading.group(0))
    return Verification(
        reply="".join(kept).strip(),
        checked=len(labelled),
        dropped=[strip_labels(claims[i].text) for i in sorted(drop)],
        usage=verdicts.usage,
    )
