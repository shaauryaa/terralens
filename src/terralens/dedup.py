"""Near-duplicate matching of training-only text against held-out text (project data rule 5).

Same similarity as scripts/merge_and_dedup.py: char_wb 3-5-gram TF-IDF (sublinear), cosine > 0.9, on lower-cased
text reduced to letters, marks and digits; exact matches of that key also count. Used by scripts/near_dup_check.py
(files on disk against val / test) and by training (extra data against each CV validation fold).
"""

from __future__ import annotations

import numpy as np
import regex as re

THRESHOLD = 0.9
NGRAM_RANGE = (3, 5)
KEEP_RE = re.compile(r"[^\p{L}\p{M}\p{N}]+")


def match_key(x) -> str:
    return " ".join(KEEP_RE.sub(" ", str(x).lower()).split())


def find_matches(candidates: list[str], held: dict[str, list[str]], threshold: float = THRESHOLD,
                 chunk: int = 2000) -> list[str | None]:
    """For each candidate: the name of the first held-out set it near-duplicates, else None."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    names, texts = [], []
    for name, t in held.items():
        names += [name] * len(t)
        texts += list(t)
    cand = [match_key(c) for c in candidates]
    if not cand:
        return []
    hk = [match_key(t) for t in texts]
    exact = {}
    for n, t in zip(names, hk):
        exact.setdefault(t, n)
    if not hk:
        return [None] * len(cand)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=NGRAM_RANGE, lowercase=True, sublinear_tf=True)
    vec.fit(hk + cand)
    H = vec.transform(hk)
    out: list[str | None] = []
    for i in range(0, len(cand), chunk):
        C = vec.transform(cand[i:i + chunk])
        sims = (C @ H.T).toarray() if H.shape[0] else np.zeros((C.shape[0], 0))
        for j, c in enumerate(cand[i:i + chunk]):
            if c in exact:
                out.append(exact[c])
            elif sims.shape[1] and sims[j].max() > threshold:
                out.append(names[int(sims[j].argmax())])
            else:
                out.append(None)
    return out
