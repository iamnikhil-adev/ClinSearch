"""Brand-name to generic-name query expansion for drug names.

Biomedical abstracts almost always use generic (INN) drug names, while users often type
brand names. Neither BM25 nor the MedCPT query encoder reliably bridges that gap (for
example "Paxlovid" vs. "nirmatrelvir plus ritonavir"), so queries are expanded with the
generic name before retrieval. The mapping is deliberately small and explicit.
"""

from __future__ import annotations

import re
from types import MappingProxyType

BRAND_TO_GENERIC: MappingProxyType[str, str] = MappingProxyType(
    {
        "paxlovid": "nirmatrelvir ritonavir",
        "lagevrio": "molnupiravir",
        "veklury": "remdesivir",
        "olumiant": "baricitinib",
        "actemra": "tocilizumab",
        "roactemra": "tocilizumab",
        "kevzara": "sarilumab",
        "xeljanz": "tofacitinib",
        "tibsovo": "ivosidenib",
        "vidaza": "azacitidine",
        "stromectol": "ivermectin",
        "luvox": "fluvoxamine",
        "decadron": "dexamethasone",
        "comirnaty": "BNT162b2",
    }
)

_WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9\-]*")


def expand_query(query_text: str) -> str:
    """Append generic names for any brand names in the query that lack them.

    The original text is preserved verbatim; expansions are appended in parentheses in
    first-occurrence order. Queries without known brand names are returned unchanged.
    """
    lowered = query_text.lower()
    additions: list[str] = []
    for word in _WORD_PATTERN.findall(query_text):
        generic = BRAND_TO_GENERIC.get(word.lower())
        if generic is None or generic in additions:
            continue
        if all(part.lower() in lowered for part in generic.split()):
            continue
        additions.append(generic)
    if not additions:
        return query_text
    return f"{query_text} ({'; '.join(additions)})"
