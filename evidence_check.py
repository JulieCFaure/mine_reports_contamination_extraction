# functions to check that the "evidence" returned is indeed verbatim from the chunks
# evidence_check.py
# evidence_check.py
from __future__ import annotations
import re
from typing import Optional

_WS = re.compile(r"\s+")
_DEHYPHEN_WORD = re.compile(r"(\w)-\n(\w)")
_DEHYPHEN_DIGIT = re.compile(r"(\d)\s*-\s*\n\s*(\d)")  # 130,000-\n190,000 -> 130,000-190,000

# thousands separators inside numbers: 36,784,983 or 36 784 983 or 36.784.983
_THOUSANDS_SEP = re.compile(r"(?<=\d)[,\u00a0\u202f\u2009\.](?=\d{3}\b)")

def _norm(s: Optional[str]) -> str:
    if not s:
        return ""

    # normalize newlines
    s = s.replace("\r\n", "\n").replace("\r", "\n")

    # normalize hyphen/dash variants to ASCII '-'
    s = (s.replace("\u2010", "-")  # hyphen
           .replace("\u2011", "-")  # non-breaking hyphen (your semi-mobile)
           .replace("\u2012", "-")
           .replace("\u2013", "-")
           .replace("\u2014", "-")
           .replace("\u2212", "-"))

    # normalize common weird spaces
    s = (s.replace("\u00a0", " ")   # NBSP
           .replace("\u202f", " ")  # narrow NBSP
           .replace("\u2009", " ")  # thin space
           .replace("\u00ad", ""))  # soft hyphen

    # ligatures
    s = s.replace("ﬁ", "fi").replace("ﬂ", "fl")

    # fix hyphenation across line breaks
    s = _DEHYPHEN_WORD.sub(r"\1\2", s)
    s = _DEHYPHEN_DIGIT.sub(r"\1-\2", s)

    # collapse whitespace + lowercase
    s = _WS.sub(" ", s).strip().lower()

    # normalize spaces around slash
    s = re.sub(r"\s*/\s*", "/", s)

    # strip wrapping quotes
    s = s.strip('"\'' "“”‘’")

    # normalize thousands separators (so 36,784,983 == 36.784.983 == 36 784 983)
    s = _THOUSANDS_SEP.sub("", s)

    return s


def evidence_matches(chunk_text: Optional[str], evidence: Optional[str]) -> bool:
    """
    Soft match with:
      - normalization
      - supports evidence containing "..." as a wildcard (pieces must appear in order)
    """
    if not evidence or not str(evidence).strip():
        return True

    nt = _norm(chunk_text or "")
    ne_raw = str(evidence)

    # If evidence uses ... as shorthand, treat it as wildcard
    if "..." in ne_raw:
        parts = [p.strip() for p in ne_raw.split("...") if p.strip()]
        parts = [_norm(p) for p in parts if _norm(p)]
        if not parts:
            return True
        pos = 0
        for p in parts:
            idx = nt.find(p, pos)
            if idx == -1:
                return False
            pos = idx + len(p)
        return True

    # otherwise: normalized substring
    ne = _norm(ne_raw)
    if not ne:
        return True
    return ne in nt

