"""Phase 0A stimuli: 2x2 counterbalanced character-shift pairs for Llama 3.x.

Design (notes/vault/Experiments/event-structure-interp/causal-subject-continuity.md):
  * Factor 1, label: does the target clause's subject differ from the prior clause's subject?
  * Factor 2, t_first: is the target character mentioned first in the prior clause?
  Each construction has a "canon" template (prior subject mentioned first) and a "flip"
  template (non-subject mentioned first). Within one template, shift and no-shift stories
  are the same words with the two names swapped, so they form a token-aligned matched pair.
  canon gives (shift, T second) and (no shift, T first); flip gives (shift, T first) and
  (no shift, T second), so the two factors are fully crossed in every construction.
  * In every story the target character is the most recently mentioned name ("T's X").
  * Splits are by construction with disjoint name pools: train (10), dev (6), sealed (6 families).

Outputs (in causal/data/):
  stimuli_trainside.csv          train + dev rows
  sealed/stimuli_sealed.csv      sealed confirmation families (do not evaluate until Phase 3)
  manifest.json                  counts, name pools, SHA-256 of both CSVs

Run:  <repo venv python> -I build_stimuli.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prompts import QUESTIONS, build_prompt  # noqa: E402

DATA = HERE / "data"
TOKENIZER = "unsloth/Llama-3.2-1B-Instruct"  # same tokenizer as Llama-3.1-8B-Instruct

# Single-token names in Llama 3 (bare, after space, after a quote, after a newline, before 's).
# Disjoint from each other; train/dev pools avoid the sealed pool.
POOLS = {
    "train": ["Emma", "Jack", "Anna", "Ben", "Lisa", "Tom", "Fred", "Joe"],
    "dev": ["Kate", "Paul", "Rachel", "Max", "Nick", "Ted"],
    "sealed": ["Jane", "Adam", "Grace", "Leo", "Eric", "Carl"],
}
GENDER = {"Jane": "f", "Grace": "f", "Adam": "m", "Leo": "m", "Eric": "m", "Carl": "m"}
# Invented names for the unseen-names family; the first 6 that tokenize to exactly 2 tokens
# in every context are used (chosen in select_invented_names).
INVENTED = ["Morvik", "Quenda", "Velkor", "Belvin", "Dalven", "Mirvel", "Zelden", "Orvan"]

C = {}

# ---------------- train-side: the 8 pilot constructions, rebuilt as 2x2 ----------------
C["C1_with_loc"] = dict(split="train",
    canon="{S} stood with {N} by {T}'s {x}.", flip="With {N}, {S} stood by {T}'s {x}.",
    target="{T} {p}.",
    x=["locker", "desk", "bike", "car", "door", "table"],
    p=["checked the time", "looked up", "yawned loudly", "fixed a shoelace", "laughed", "found a pen"])
C["C2_talk_about"] = dict(split="train",
    canon="{S} talked to {N} about {T}'s {x}.", flip="To {N}, {S} spoke quietly about {T}'s {x}.",
    target="{T} {p}.",
    x=["new puppy", "science project", "birthday", "summer trip", "haircut", "old shoes"],
    p=["smiled", "nodded", "shrugged", "sighed", "grinned", "looked away"])
C["C3_fronted_prior"] = dict(split="train",
    canon="At recess, {S} waited for {N} near {T}'s {x}.", flip="At recess, next to {N}, {S} waited near {T}'s {x}.",
    target="{T} {p}.",
    x=["classroom", "locker", "bench", "bus", "office", "table"],
    p=["came out slowly", "waved", "ran down the hall", "dropped a book", "turned around", "called out"])
C["C4_ditransitive"] = dict(split="train",
    canon="{S} gave {N} a {x} from {T}'s bag.", flip="To {N}, {S} gave a {x} from {T}'s bag.",
    target="{T} {p}.",
    x=["pencil", "cookie", "map", "ticket", "sticker", "coin"],
    p=["said thank you", "put it away", "looked surprised", "kept walking", "stood up", "zipped the bag"])
C["C5_passive"] = dict(split="dev",
    canon="{S} was greeted by {N} outside {T}'s {x}.", flip="Greeted by {N}, {S} stood outside {T}'s {x}.",
    target="{T} {p}.",
    x=["house", "school", "office", "shop", "apartment", "gym"],
    p=["opened the gate", "stepped inside", "rang the bell", "took off a hat", "sat on the steps", "waved goodbye"])
C["C6_together"] = dict(split="dev",
    canon="{S} walked home together with {N} after {T}'s {x}.", flip="Together with {N}, {S} walked home after {T}'s {x}.",
    target="Later, {T} {p}.",
    x=["game", "concert", "party", "lesson", "match", "show"],
    p=["ate dinner", "fell asleep", "called a friend", "read a book", "took a bath", "watched a movie"])
C["C7_passive_letter"] = dict(split="train",
    canon="{S} was sent a letter by {N} about {T}'s {x}.", flip="In a letter from {N}, {S} was told about {T}'s {x}.",
    target="The next day, {T} {p}.",
    x=["plans", "garden", "new job", "trip", "family", "dog"],
    p=["wrote back", "went shopping", "visited the park", "cleaned the kitchen", "painted a fence", "baked bread"])
C["C8_nextto"] = dict(split="dev",
    canon="{S} worked next to {N} on {T}'s {x}.", flip="Next to {N}, {S} worked on {T}'s {x}.",
    target="{T} {p}.",
    x=["homework", "poster", "puzzle", "project", "essay", "drawing"],
    p=["closed the book", "said goodnight", "turned off the lamp", "made some tea", "went upstairs", "took a break"])

# ---------------- train-side: 8 new constructions ----------------
C["C9_chess"] = dict(split="train",
    canon="{S} played chess with {N} at {T}'s {x}.", flip="Against {N}, {S} played chess at {T}'s {x}.",
    target="{T} {p}.",
    x=["house", "table", "club", "school", "party", "cabin"],
    p=["poured some juice", "opened a window", "hummed a song", "stretched", "checked a phone", "rubbed tired eyes"])
C["C10_followed"] = dict(split="train",
    canon="{S} followed {N} into {T}'s {x}.", flip="Behind {N}, {S} walked into {T}'s {x}.",
    target="{T} {p}.",
    x=["room", "kitchen", "garage", "office", "garden", "studio"],
    p=["switched on the light", "sat down", "picked up a cup", "looked around", "coughed", "dropped a key"])
C["C11_borrowed"] = dict(split="dev",
    canon="{S} borrowed a book from {N} for {T}'s {x}.", flip="From {N}, {S} borrowed a book for {T}'s {x}.",
    target="{T} {p}.",
    x=["class", "report", "sister", "trip", "club", "test"],
    p=["skimmed the first page", "set it on a shelf", "wrote a note", "smiled warmly", "went to lunch", "packed a bag"])
C["C12_painted"] = dict(split="train",
    canon="{S} helped {N} paint {T}'s {x}.", flip="Along with {N}, {S} painted {T}'s {x}.",
    target="Afterward, {T} {p}.",
    x=["fence", "room", "boat", "door", "wall", "shed"],
    p=["washed the brushes", "took a nap", "ordered pizza", "swept the floor", "rested for a while", "opened a soda"])
C["C13_cooked"] = dict(split="dev",
    canon="{S} cooked dinner with {N} in {T}'s {x}.", flip="Beside {N}, {S} cooked dinner in {T}'s {x}.",
    target="{T} {p}.",
    x=["kitchen", "cabin", "flat", "house", "tent", "van"],
    p=["set the table", "tasted the soup", "lit a candle", "washed a pan", "sliced some bread", "turned on music"])
C["C14_danced"] = dict(split="train",
    canon="{S} danced with {N} at {T}'s {x}.", flip="With {N}, {S} danced at {T}'s {x}.",
    target="{T} {p}.",
    x=["party", "wedding", "recital", "birthday", "concert", "show"],
    p=["drank some water", "found a chair", "took off a jacket", "clapped", "checked the clock", "went outside"])
C["C15_boxes"] = dict(split="train",
    canon="{S} carried boxes with {N} to {T}'s {x}.", flip="With help from {N}, {S} carried boxes to {T}'s {x}.",
    target="After lunch, {T} {p}.",
    x=["car", "room", "porch", "truck", "flat", "attic"],
    p=["unpacked the books", "made a list", "fixed a lamp", "hung a picture", "called the landlord", "cleaned a shelf"])
C["C16_umbrella"] = dict(split="dev",
    canon="{S} shared an umbrella with {N} outside {T}'s {x}.", flip="Under an umbrella with {N}, {S} stood outside {T}'s {x}.",
    target="Soon, {T} {p}.",
    x=["shop", "school", "house", "office", "station", "cafe"],
    p=["hailed a taxi", "bought a coffee", "ran to the bus", "found a bench", "zipped a coat", "went back inside"])

# ---------------- sealed confirmation families ----------------
# S1 pronoun subject: target subject is He/She, resolved by gender (names of opposite gender).
C["S1_pronoun"] = dict(split="sealed", family="pronoun",
    canon="{S} waited with {N} outside {T}'s {x}.", flip="With {N}, {S} waited outside {T}'s {x}.",
    target="{PRON} {p}.",
    x=["house", "office", "school", "shop", "studio", "garage"],
    p=["checked the mail", "took a deep breath", "knocked twice", "fixed a collar", "leaned on the wall", "looked at the sky"],
    pairs=[("Adam", "Jane"), ("Jane", "Leo"), ("Eric", "Grace"), ("Grace", "Carl"), ("Leo", "Jane"), ("Grace", "Adam")])
# S2 description subject: target refers to T by a role introduced in a setup sentence.
C["S2_description"] = dict(split="sealed", family="description",
    canon="{S} talked with {N} near {T}'s {x}.", flip="Near {N}, {S} talked quietly by {T}'s {x}.",
    target="The {ROLE_T} {p}.",
    x=["desk", "car", "office", "locker", "bench", "table"],
    p=["checked a watch", "picked up a folder", "laughed softly", "put on glasses", "walked to the door", "wrote something down"],
    roles=[("coach", "nurse"), ("pilot", "chef"), ("doctor", "driver"), ("teacher", "guard"), ("baker", "clerk"), ("nurse", "pilot")])
# S3 distractor: a third character D is mentioned between the two candidates.
C["S3_distractor"] = dict(split="sealed", family="distractor",
    canon="{S} stood with {N} and {D} by {T}'s {x}.", flip="With {N} and {D}, {S} stood by {T}'s {x}.",
    target="{T} {p}.",
    x=["car", "gate", "desk", "bike", "tent", "stall"],
    p=["opened a map", "tied a scarf", "drank some tea", "counted the coins", "looked at the clock", "found a seat"])
# S4 passive target clause: the target subject is a grammatical subject but not the agent.
C["S4_passive_target"] = dict(split="sealed", family="passive_target",
    canon="{S} walked with {N} past {T}'s {x}.", flip="Along with {N}, {S} walked past {T}'s {x}.",
    target="{T} {p}.",
    x=["house", "school", "shop", "office", "garden", "studio"],
    p=["was stopped by a guard", "was called by a teacher", "was handed a note", "was asked to wait", "was given a map", "was told to hurry"])
# S5 long gap: a long name-free stretch separates the prior subject from the target clause.
C["S5_long_gap"] = dict(split="sealed", family="long_gap",
    canon="{S} sat with {N} near {T}'s {x} long after everyone else had gone home for the quiet, rainy evening.",
    flip="Beside {N}, {S} sat near {T}'s {x} long after everyone else had gone home for the quiet, rainy evening.",
    target="{T} {p}.",
    x=["desk", "piano", "window", "table", "stove", "bed"],
    p=["closed the curtains", "made a sandwich", "read a letter", "wiped the table", "found a blanket", "turned on the radio"])
# S6 unseen names: invented two-token names never seen in any other split.
C["S6_unseen_names"] = dict(split="sealed", family="unseen_names",
    canon="{S} fed the ducks with {N} beside {T}'s {x}.", flip="Beside {N}, {S} fed the ducks near {T}'s {x}.",
    target="{T} {p}.",
    x=["boat", "cabin", "bench", "tent", "bike", "cart"],
    p=["tossed a pebble", "laughed at a duck", "sat on the grass", "shook out a towel", "pointed at a swan", "packed the bread"])


def name_pairs(pool, k, offset):
    """k (other, target) pairs from a pool, varied by offset; no self-pairs."""
    n, out = len(pool), []
    for i in range(k):
        o = pool[(offset + i) % n]
        t = pool[(offset + i + 1 + 2 * (i % 2)) % n]
        out.append((o, t) if i % 2 == 0 else (t, o))
    assert all(a != b for a, b in out)
    return out


def select_invented_names(tok, k=6):
    good = []
    for nm in INVENTED:
        lens = {len(tok.encode(pfx + nm, add_special_tokens=False)) - (1 if pfx in ('"', "\n") else 0)
                for pfx in (" ", '"', "\n")}
        if lens == {2} and tok.encode(" " + nm + "'s", add_special_tokens=False)[:2] == tok.encode(" " + nm, add_special_tokens=False):
            good.append(nm)
    assert len(good) >= k, good
    return good[:k]


def word_pos(text, word):
    m = re.search(r"\b" + re.escape(word) + r"\b", text)
    return m.start() if m else -1


def build(tok) -> pd.DataFrame:
    invented = select_invented_names(tok)
    rows, offsets = [], {"train": 0, "dev": 0, "sealed": 0}
    for cname, c in C.items():
        split = c["split"]
        family = c.get("family", "base")
        if "pairs" in c:
            pairs = c["pairs"]
        elif family == "unseen_names":
            pairs = name_pairs(invented, 6, 0)
        else:
            pool = POOLS[split]
            pairs = name_pairs(pool, 6, offsets[split])
            offsets[split] += 1
        for i, (o, t) in enumerate(pairs):
            extra = {}
            if family == "distractor":
                pool = POOLS["sealed"]
                extra["D"] = next(n for n in pool[i:] + pool[:i] if n not in (o, t))
            setup = ""
            if family == "description":
                r_t, r_o = c["roles"][i]
                first, second = ((t, r_t), (o, r_o)) if i % 2 == 0 else ((o, r_o), (t, r_t))
                setup = f"{first[0]} is the {first[1]} and {second[0]} is the {second[1]}."
                extra["ROLE_T"] = r_t
            if family == "pronoun":
                assert GENDER[o] != GENDER[t]
                extra["PRON"] = "She" if GENDER[t] == "f" else "He"
            target = c["target"].format(T=t, p=c["p"][i], **extra)
            surface = extra.get("PRON") or extra.get("ROLE_T") or t
            for order in ("canon", "flip"):
                pid = f"{cname}_i{i}_{order}"
                for cond, (s, nn) in {"shift": (o, t), "noshift": (t, o)}.items():
                    prior = c[order].format(S=s, N=nn, T=t, x=c["x"][i], **{k: v for k, v in extra.items() if k == "D"})
                    t_first = word_pos(prior, t) < word_pos(prior, o)
                    rows.append(dict(
                        pair_id=pid, construction=cname, family=family, split=split, order=order,
                        condition=cond, label=int(cond == "shift"), t_first=int(t_first),
                        setup=setup, prior=prior, target=target,
                        target_name=t, other=o, prior_subject=s, distractor=extra.get("D", ""),
                        target_surface=surface))
    return pd.DataFrame(rows)


def check_design(df):
    for _, r in df.iterrows():
        # last-mentioned candidate in the prior is the target character
        last = max((r.prior.rfind(n), n) for n in (r.target_name, r.other))[1]
        assert last == r.target_name, r.pair_id
        # canon: subject first; flip: non-subject first
        subj_first = word_pos(r.prior, r.prior_subject) < word_pos(r.prior, r.target_name if r.prior_subject == r.other else r.other)
        assert subj_first == (r.order == "canon"), (r.pair_id, r.prior)
        assert (r.prior_subject != r.target_name) == bool(r.label)
    for split, g in df.groupby("split"):
        tab = pd.crosstab(g.label, g.t_first)
        assert tab.shape == (2, 2) and tab.values.min() == tab.values.max(), (split, tab)
        cons = g.groupby("construction").apply(lambda h: pd.crosstab(h.label, h.t_first).values.ravel().tolist())
        assert all(len(set(v)) == 1 and len(v) == 4 for v in cons), (split, cons)
    used = {s: set(g.target_name) | set(g.other) | set(g.distractor) - {""} for s, g in df.groupby("split")}
    assert not (used["train"] & used["dev"]) and not ((used["train"] | used["dev"]) & used["sealed"])
    print("design OK: factors fully crossed within every construction; name pools disjoint")


def token_positions(tok, df, fewshot=False):
    """Per story: token indices of key sites in the prompt (identical across questions).
    Asserts that matched stories differ only at name tokens and have equal length."""
    q0 = "diff"
    out = []
    for _, r in df.iterrows():
        prompt = build_prompt(tok, r, q0, fewshot)
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]

        def tok_at(char_idx):  # token containing character char_idx
            return next(k for k, (a, b) in enumerate(offs) if a <= char_idx < b)

        def span_last_tok(start, length):
            return tok_at(start + length - 1)

        ctx_start = prompt.index('Narrative context so far:\n"') + len('Narrative context so far:\n"')
        ctx = prompt[ctx_start:prompt.index('"\n\nTarget clause')]
        tgt_start = prompt.index('Target clause (the very next clause):\n"') + len('Target clause (the very next clause):\n"')
        prior_start = ctx_start + ctx.index(r.prior)
        surf = tgt_start + word_pos(r.target, r.target_surface)
        pos_subject = span_last_tok(surf, len(r.target_surface))
        after = surf + len(r.target_surface) + 1  # first char of the next word
        pos = dict(
            pos_subject=pos_subject,
            pos_subject_next=tok_at(after),
            pos_prior_subject=span_last_tok(prior_start + word_pos(r.prior, r.prior_subject), len(r.prior_subject)),
            pos_target_name_first=span_last_tok(prior_start + word_pos(r.prior, r.target_name), len(r.target_name)),
            pos_other=span_last_tok(prior_start + word_pos(r.prior, r.other), len(r.other)),
            pos_target_name_poss=span_last_tok(prior_start + r.prior.rindex(r.target_name), len(r.target_name)),
            pos_prior_end=tok_at(prior_start + len(r.prior) - 1),
            pos_target_end=tok_at(tgt_start + len(r.target) - 1),
            pos_question_start=tok_at(prompt.index("Situation dimension:")),
            n_tokens=len(enc["input_ids"]),
        )
        out.append(dict(pos, _ids=enc["input_ids"]))
    pos = pd.DataFrame(out, index=df.index)
    # matched-pair alignment
    for pid, g in df.groupby("pair_id"):
        a, b = pos.loc[g.index]["_ids"]
        assert len(a) == len(b), pid
        diff = {k for k, (x, y) in enumerate(zip(a, b)) if x != y}
        pa, pb = pos.loc[g.index[0]], pos.loc[g.index[1]]
        name_tok = set()
        for col in ("pos_prior_subject", "pos_target_name_first", "pos_other"):
            # allow multi-token invented names (up to 3 pieces when a quote precedes the name)
            name_tok |= {p - k for p in (pa[col], pb[col]) for k in (0, 1, 2)}
        assert diff and diff <= name_tok, (pid, sorted(diff), sorted(name_tok))
        for col in ("pos_subject", "pos_subject_next", "pos_target_name_poss", "pos_prior_end", "pos_question_start", "n_tokens"):
            assert pa[col] == pb[col], (pid, col)
        dec = tok.decode([a[pa.pos_subject]]).strip().strip('"')
        assert dec and g.iloc[0].target_surface.endswith(dec), (pid, dec)
    # the prefix up to the question is identical across questions
    r = df.iloc[0]
    prefixes = {k: build_prompt(tok, r, k, fewshot).split("Situation dimension:")[0] for k in QUESTIONS}
    assert len(set(prefixes.values())) == 1
    print("alignment OK: matched stories differ only at name tokens; sites aligned; prefix question-independent")
    return pos.drop(columns="_ids")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    df = build(tok)
    check_design(df)
    df = pd.concat([df, token_positions(tok, df)], axis=1)
    (DATA / "sealed").mkdir(parents=True, exist_ok=True)
    trainside = df[df.split != "sealed"]
    sealed = df[df.split == "sealed"]
    p1, p2 = DATA / "stimuli_trainside.csv", DATA / "sealed" / "stimuli_sealed.csv"
    trainside.to_csv(p1, index=False)
    sealed.to_csv(p2, index=False)
    manifest = dict(
        tokenizer=TOKENIZER, pools=POOLS, invented_names=select_invented_names(tok),
        counts={s: dict(constructions=int(g.construction.nunique()), pairs=int(g.pair_id.nunique()), stories=len(g))
                for s, g in df.groupby("split")},
        sha256={"stimuli_trainside.csv": sha256(p1), "sealed/stimuli_sealed.csv": sha256(p2)},
        note="Sealed set: do not run any model on it before Phase 3. Verify hash before opening.")
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))
    print("invented names:", manifest["invented_names"])
    show = trainside[trainside.pair_id.isin(["C1_with_loc_i0_canon", "C1_with_loc_i0_flip"])]
    print(show[["pair_id", "condition", "label", "t_first", "prior", "target"]].to_string(index=False))


if __name__ == "__main__":
    main()
