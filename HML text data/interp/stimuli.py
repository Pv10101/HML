from __future__ import annotations

import pandas as pd

from common import OUT

CONSTRUCTIONS = {
    "C1_with_loc": dict(split="train", note="S stood with N by T's X",
        prior="{S} stood with {N} by {T}'s {x}.", target="{T} {p}.",
        x=["locker", "desk", "bike", "car", "door", "table"],
        p=["checked the time", "looked up", "yawned loudly", "fixed a shoelace", "laughed", "found a pen"]),
    "C2_talk_about": dict(split="train", note="S talked to N about T's X",
        prior="{S} talked to {N} about {T}'s {x}.", target="{T} {p}.",
        x=["new puppy", "science project", "birthday", "summer trip", "haircut", "old shoes"],
        p=["smiled", "nodded", "shrugged", "sighed", "grinned", "looked away"]),
    "C3_fronted_prior": dict(split="train", note="At recess, S waited for N near T's X",
        prior="At recess, {S} waited for {N} near {T}'s {x}.", target="{T} {p}.",
        x=["classroom", "locker", "bench", "bus", "office", "table"],
        p=["came out slowly", "waved", "ran down the hall", "dropped a book", "turned around", "called out"]),
    "C4_ditransitive": dict(split="train", note="S gave N a X from T's bag",
        prior="{S} gave {N} a {x} from {T}'s bag.", target="{T} {p}.",
        x=["pencil", "cookie", "map", "ticket", "sticker", "coin"],
        p=["said thank you", "put it away", "looked surprised", "kept walking", "stood up", "zipped the bag"]),
    "C5_passive": dict(split="dev", note="S was greeted by N outside T's X (passive prior)",
        prior="{S} was greeted by {N} outside {T}'s {x}.", target="{T} {p}.",
        x=["house", "school", "office", "shop", "apartment", "gym"],
        p=["opened the gate", "stepped inside", "rang the bell", "took off a hat", "sat on the steps", "waved goodbye"]),
    "C6_together_fronted": dict(split="dev", note="Together with N, S walked home after T's X. Later, T ... (N first)",
        prior="Together with {N}, {S} walked home after {T}'s {x}.", target="Later, {T} {p}.",
        x=["game", "concert", "party", "lesson", "match", "show"],
        p=["ate dinner", "fell asleep", "called a friend", "read a book", "took a bath", "watched a movie"]),
    "C7_passive_letter": dict(split="test", note="S was sent a letter by N about T's X. The next day, T ... (passive)",
        prior="{S} was sent a letter by {N} about {T}'s {x}.", target="The next day, {T} {p}.",
        x=["plans", "garden", "new job", "trip", "family", "dog"],
        p=["wrote back", "went shopping", "visited the park", "cleaned the kitchen", "painted a fence", "baked bread"]),
    "C8_nextto_flip": dict(split="test", note="Next to N, S worked on T's X (N first)",
        prior="Next to {N}, {S} worked on {T}'s {x}.", target="{T} {p}.",
        x=["homework", "poster", "puzzle", "project", "essay", "drawing"],
        p=["closed the book", "said goodnight", "turned off the lamp", "made some tea", "went upstairs", "took a break"]),
}

NAME_POOLS = {
    "train": ["Maya", "Lily","Emma", "Jack", "Sam", "Lucy", "Ben", "Anna"],
    "dev": ["Tom", "Kate", "Mark", "Rosa", "Paul", "Mia"],
    "test": ["Ella", "Max", "Sara", "Leo", "Jane", "Adam"],
}


def name_pairs(pool: list[str], k: int, offset: int) -> list[tuple[str, str]]:
    n = len(pool)
    out = []
    for i in range(k):
        o = pool[(offset + i) % n]
        t = pool[(offset + i + 1 + (i // n)) % n]
        if t == o:
            t = pool[(offset + i + 2) % n]
        out.append((o, t))
    return out


def build() -> pd.DataFrame:
    rows = []
    split_counter = {"train": 0, "dev": 0, "test": 0}
    for cname, c in CONSTRUCTIONS.items():
        split = c["split"]
        pairs = name_pairs(NAME_POOLS[split], 6, offset=split_counter[split] * 3)
        split_counter[split] += 1
        for i, (o, t) in enumerate(pairs):
            target = c["target"].format(T=t, p=c["p"][i])
            pid = f"{cname}_p{i}"
            for cond, (s, nn) in {"shift": (o, t), "noshift": (t, o)}.items():
                prior = c["prior"].format(S=s, N=nn, T=t, x=c["x"][i])
                rows.append(dict(pair_id=pid, construction=cname, split=split, condition=cond,
                                 label=int(cond == "shift"), prior=prior, target=target,
                                 target_subject=t, other=o, prior_subject=s,
                                 first_mentioned=min((prior.find(n), n) for n in (o, t))[1]))
    return pd.DataFrame(rows)


def check_alignment(df: pd.DataFrame):
    from common import build_prompt, load_model, subject_token_index

    _, tok = load_model()
    bad = []
    for nm in sum(NAME_POOLS.values(), []):
        for form in (nm, " " + nm):
            if len(tok.encode(form, add_special_tokens=False)) != 1:
                bad.append(form)
    assert not bad, f"multi-token names: {bad}"
    for pid, g in df.groupby("pair_id"):
        lens, subj_idx = [], []
        for _, r in g.iterrows():
            text, ids, offs = build_prompt(tok, r.prior, r.target, "A_change")
            lens.append(ids.shape[1])
            si = subject_token_index(tok, text, offs, r.prior, r.target, r.target_subject)
            assert tok.decode(ids[0, si]).strip() == r.target_subject, (pid, tok.decode(ids[0, si]))
            subj_idx.append(si)
        assert len(set(lens)) == 1 and len(set(subj_idx)) == 1, (pid, lens, subj_idx)
    print("alignment OK: single-token names, equal lengths, aligned subject tokens")


if __name__ == "__main__":
    df = build()
    assert len(df) == 96 and df.pair_id.nunique() == 48
    for _, r in df.iterrows():
        last = max((r.prior.rfind(n), n) for n in (r.target_subject, r.other))[1]
        assert last == r.target_subject
    df.to_csv(OUT / "stimuli.csv", index=False)
    print(df.groupby(["split", "condition"]).size())
    print(df[df.pair_id.isin(["C1_with_loc_p0", "C6_together_fronted_p0", "C7_passive_letter_p0", "C8_nextto_flip_p0"])][
        ["pair_id", "condition", "prior", "target"]].to_string(index=False))
    check_alignment(df)
