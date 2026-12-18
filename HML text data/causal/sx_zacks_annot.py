"""CPU: Zacks (2009) natural narratives, PARSER-ONLY subject annotation + blinded review table.

EXPLORATORY. No human review was available in this run; nothing here is labelled human-checked.
  * corpus checks: 757 clauses, 4 stories, numeric clause order, missing text
  * spaCy (en_core_web_sm) parse of each clause IN CONTEXT (predecessor + clause), subject = nsubj /
    nsubjpass / csubj of a verb inside the clause span (root-attached first); span expanded over
    compound / flat name parts. Types: named, pronominal, descriptive, implied (no subject in span).
  * parser resolution of 'same subject as predecessor' (named vs named by first-name match; pronouns
    unresolved: spaCy small has no coreference) -> same / different / unknown
  * eligibility (frozen before any model run): has_pred (non-initial clause, non-empty predecessor in the
    same story) and, for subject-site edits, an explicit subject span (named/pronominal/descriptive)
  * blinded review table: clauses, spans, types, resolution, inclusion reason; NO CharacterNew/Goal
    labels and no model outputs.
Outputs: results/<run>/zacks/{items.csv (with labels, for analysis), review_table_blinded.csv,
         eligibility.json (hash), corpus_checks.json}

  python -I sx_zacks_annot.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402
import spacy  # noqa: E402

import shiftlib as S  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "Zacks2009-JEP-G-data copy.txt"
SUBJ = {"nsubj", "nsubjpass", "csubj", "csubjpass"}


def load():
    d = pd.read_csv(DATA, sep="\t")
    d["Text"] = d["Text"].fillna("").astype(str).str.strip()
    p = d["Clause"].str.extract(r"^(?P<story>[A-Z])(?P<num>\d+)$")
    checks = dict(n=len(d), stories=d.Story.value_counts().to_dict(), clause_ids_unique=bool(d.Clause.is_unique),
                  story_matches_id=bool((p.story == d.Story).all()), missing_text=int((d.Text == "").sum()))
    d["clause_num"] = p.num.astype(int)
    d = d.sort_values(["Story", "clause_num"]).reset_index(drop=True)
    checks["numeric_order_contiguous"] = bool((d.groupby("Story").cumcount() + 1 == d.clause_num).all())
    return d, checks


def subject(nlp, context, text):
    """Subject span of `text` parsed after `context` (char offsets relative to text)."""
    full = (context + " " + text) if context else text
    off = len(full) - len(text)
    doc = nlp(full)
    toks = [t for t in doc if t.idx >= off]
    cands = [t for t in toks if t.dep_ in SUBJ and t.head.idx >= off]
    if not cands:
        return None
    cands.sort(key=lambda t: (t.head.dep_ != "ROOT", t.i))
    h = cands[0]
    if h.pos_ == "PROPN":
        parts = [h] + [c for c in h.children if c.dep_ in ("compound", "flat") and c.pos_ == "PROPN"]
        parts += [c for c in h.head.children if False]
        lo, hi = min(p.i for p in parts), max(p.i for p in parts)
        span = doc[lo: hi + 1]
        typ = "named"
    elif h.pos_ == "PRON":
        span, typ = doc[h.i: h.i + 1], "pronominal"
    else:
        span, typ = doc[h.left_edge.i: h.i + 1], "descriptive"
    if span.start_char < off:
        return None
    return dict(span=span.text, start=span.start_char - off, end=span.end_char - off, head=h.text, type=typ,
                head_is_root_subject=h.head.dep_ == "ROOT")


def first_name(s):
    m = re.match(r"[A-Z][a-z]+", s or "")
    return m.group(0) if m else None


def main():
    out = S.RUN / "zacks"
    out.mkdir(parents=True, exist_ok=True)
    d, checks = load()
    nlp = spacy.load("en_core_web_sm")
    recs = []
    for i, r in d.iterrows():
        prev = d.iloc[i - 1] if i > 0 and d.Story[i - 1] == r.Story else None
        prev_text = prev.Text if prev is not None else ""
        prev2 = d.iloc[i - 2].Text if i > 1 and d.Story[i - 2] == r.Story else ""
        s_t = subject(nlp, prev_text, r.Text) if r.Text else None
        s_p = subject(nlp, prev2, prev_text) if prev_text else None
        tt = s_t["type"] if s_t else "implied"
        pt = s_p["type"] if s_p else ("implied" if prev_text else "none")
        if tt == "named" and pt == "named":
            res = "same" if first_name(s_t["span"]) == first_name(s_p["span"]) else "different"
        else:
            res = "unknown"
        has_pred = prev is not None and bool(prev_text)
        if not has_pred:
            inc, why = "exclude", "initial clause or missing predecessor"
        elif tt == "implied":
            inc, why = "behavior_only", "no explicit subject in clause (implied/elided); no subject site"
        else:
            inc, why = "eligible", f"explicit {tt} subject; predecessor present"
        recs.append(dict(item=r.Clause, story=r.Story, clause_num=int(r.clause_num), prev_text=prev_text,
                         prev3_text=" ".join(x for x in [d.Text[j] for j in range(max(0, i - 3), i) if d.Story[j] == r.Story] if x),
                         target_text=r.Text, subj_span=s_t["span"] if s_t else "", subj_start=s_t["start"] if s_t else -1,
                         subj_end=s_t["end"] if s_t else -1, subj_type=tt, prev_subj_span=s_p["span"] if s_p else "",
                         prev_subj_type=pt, parser_resolution=res, inclusion=inc, inclusion_reason=why,
                         starts_sentence=int(prev is None or prev.PuncTBin == 1),
                         begins_raymond=int(bool(re.match(r"[\"' ]*Raymond\b", r.Text))),
                         has_capitalized_name=int(bool(re.search(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]+", r.Text))),
                         CharacterNew=int(r.CharacterNew), Goal=int(r.Goal)))
    I = pd.DataFrame(recs)
    S.write_csv(out / "items.csv", I)
    blind = I.drop(columns=["CharacterNew", "Goal"]).assign(reviewer_subject_span="", reviewer_subject_type="",
                                                            reviewer_same_as_prev="", reviewer_notes="")
    S.write_csv(out / "review_table_blinded.csv", blind)
    elig = I[["item", "inclusion"]]
    checks.update(human_reviewed=False, parser="spaCy en_core_web_sm " + spacy.__version__,
                  counts_inclusion=I.inclusion.value_counts().to_dict(), counts_subj_type=I.subj_type.value_counts().to_dict(),
                  counts_resolution=I.parser_resolution.value_counts().to_dict(),
                  char_x_goal_all=pd.crosstab(I.CharacterNew, I.Goal).to_dict(),
                  char_x_goal_eligible=pd.crosstab(I[I.inclusion == "eligible"].CharacterNew, I[I.inclusion == "eligible"].Goal).to_dict(),
                  eligibility_sha256=S.sha256_bytes(elig.to_csv(index=False).encode()))
    S.write_json(out / "eligibility.json", checks)
    print(checks)
    print(I[I.inclusion != "exclude"].groupby("subj_type").CharacterNew.agg(["mean", "size"]))


if __name__ == "__main__":
    main()
