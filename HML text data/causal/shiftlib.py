"""Core library for run r01_scaleup (character-shift study on Mistral / granite / phi-4).

Conventions (see results/r01_scaleup/protocol.yaml):
  * Block indexing counts from 1. "B0" = raw token embedding E (input to block 1),
    "Bk" = residual stream after decoder block k, "BN" = final normalized state.
    Activations are stored as an array A[..., k, :] with k = 0..L, so A[..., k] is Bk.
    The old probe_check.py index L corresponds to B(L+1).
  * Token positions are recomputed for every tokenizer from the text columns.
  * Logits are recomputed in FP32 from the final normalized state (granite's
    logits_scaling is applied), and answer IDs come from the rendered prompt+answer.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prompts import FEWSHOT, QUESTIONS, SYSTEM, user_message  # noqa: E402

DATA = HERE / "data"
RUN_ID = os.environ.get("SHIFT_RUN_ID", "r01_scaleup")
RUN = HERE / "results" / RUN_ID
os.environ.setdefault("HF_HOME", "/storage/ice1/8/3/pdhawale3/hf_cache")

MODELS = {
    "granite2b": dict(id="ibm-granite/granite-3.3-2b-instruct", rev="707f574c62054322f6b5b04b6d075f0a8f05e0f0",
                      role="primary_internal"),
    "mistral7b": dict(id="mistralai/Mistral-7B-Instruct-v0.3", rev="c170c708c41dac9275d15a8fff4eca08d52bab71",
                      role="primary_behavior"),
    "granite8b": dict(id="ibm-granite/granite-3.3-8b-instruct", rev="51dd4bc2ade4059a6bd87649d68aa11e4fb2529b",
                      role="replication"),
    "phi4": dict(id="microsoft/phi-4", rev="2db69c1c3e91a05d2c64a3185acfbaf36f744e25", role="conditional_scale"),
}
PROMPTS = ("zeroshot", "fewshot4")
PRIMARY_Q = ("diff", "same")
SEEDS = dict(ordering=1729, controls=1730, resampling=1731)


# ----------------------------------------------------------------------------- io helpers
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p) -> str:
    return sha256_bytes(Path(p).read_bytes())


def atomic_write(path, data, mode="w"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, mode, **({} if "b" in mode else {"encoding": "utf-8"})) as f:
        f.write(data)
    os.replace(tmp, path)


def write_json(path, obj):
    atomic_write(path, json.dumps(obj, indent=2, sort_keys=True, default=_jsonable) + "\n")


def write_csv(path, df: pd.DataFrame):
    atomic_write(path, df.to_csv(index=False))


def _jsonable(x):
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def env_info():
    import platform
    import transformers
    info = dict(python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__,
                cuda=torch.version.cuda, host=platform.node(), argv=sys.argv,
                slurm_job=os.environ.get("SLURM_JOB_ID"))
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        import subprocess
        info["git_rev"] = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
        diff = subprocess.check_output(["git", "-C", str(HERE), "diff", "HEAD", "--", "."], text=True)
        info["git_diff_sha256"] = sha256_bytes(diff.encode())
    except Exception as e:  # pragma: no cover
        info["git_rev"] = f"unavailable: {e}"
    return info


# ----------------------------------------------------------------------------- data
def load_trainside() -> pd.DataFrame:
    df = pd.read_csv(DATA / "stimuli_trainside.csv", keep_default_na=False)
    df = df[[c for c in df.columns if not c.startswith("pos_") and c != "n_tokens"]]
    df["condition"] = df["condition"].replace({"noshift": "no_shift"})
    df["story_id"] = df["pair_id"] + "|" + df["condition"]
    return df.reset_index(drop=True)


def fewshot_demo_pairs(df: pd.DataFrame) -> list[str]:
    """Train pair_ids whose story text equals a demonstration (excluded in fewshot4)."""
    demos = {(c.strip(), t.strip()) for c, t, *_ in FEWSHOT}
    hit = df[[(r.prior.strip(), r.target.strip()) in demos for r in df.itertuples()]]
    return sorted(set(hit.pair_id))


# ----------------------------------------------------------------------------- models
def snapshot(key):
    from huggingface_hub import snapshot_download
    m = MODELS[key]
    return snapshot_download(m["id"], revision=m["rev"], local_files_only=True)


def load_tok(key):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(snapshot(key))


def load_model(key, dtype=torch.bfloat16, device="cuda"):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(snapshot(key), torch_dtype=dtype, attn_implementation="eager")
    return model.to(device).eval()


def blocks(model):
    return model.model.layers


def n_blocks(model_or_cfg):
    cfg = getattr(model_or_cfg, "config", model_or_cfg)
    return int(cfg.num_hidden_layers)


def depth(L, frac):
    return int(math.ceil(frac * L))


@torch.inference_mode()
def head_logits(model, h_final_normed):
    """FP32 logits from the final normalized state (applies granite logits_scaling)."""
    W = model.get_output_embeddings().weight
    logits = h_final_normed.float() @ W.float().T
    b = getattr(model.get_output_embeddings(), "bias", None)
    if b is not None:
        logits = logits + b.float()
    scale = getattr(model.config, "logits_scaling", None)
    if scale:
        logits = logits / float(scale)
    return logits


# ----------------------------------------------------------------------------- prompts
_TEMPLATE_NOTES = {}

# Added control questions (protocol change C1, 2026-12-17, before any new-model score): the two original
# controls always have the answer Yes, so a Yes-biased model passes them. These use the same frames with
# answer No. Registered into prompts.QUESTIONS for the sx_* pipeline only (old scripts unaffected unless
# they import shiftlib).
QUESTIONS.setdefault("mentioned_absent", dict(dimension="Character", polarity=0,
                                              text=QUESTIONS["mentioned"]["text"]))
QUESTIONS.setdefault("tense_future", dict(dimension="Tense", polarity=0, text=(
    "Is the target clause written in the future tense?")))
CONTROL_ANSWER = {"mentioned": 1, "tense": 1, "mentioned_absent": 0, "tense_future": 0}  # 1 = Yes correct


def absent_name(row):
    """Deterministic same-split pool name that does not occur in the story."""
    from build_stimuli import POOLS
    pool = POOLS["train" if row["split"] == "train" else "dev"]
    text = " ".join(str(row.get(c, "")) for c in ("setup", "prior", "target"))
    cands = [n for n in pool if not re.search(r"\b" + n + r"\b", text)]
    h = int(hashlib.sha256(str(row["pair_id"]).encode()).hexdigest(), 16)
    return cands[h % len(cands)]


def render(tok, row, q, prompt_cond="zeroshot", answer=None):
    """Chat-rendered prompt string (generation prompt appended), or prompt+answer if answer given."""
    fewshot = prompt_cond == "fewshot4"
    if q == "mentioned_absent":
        row = dict(row)
        row["other"] = absent_name(row)   # only the question uses `other`; context/target unchanged
    user = user_message(row, q, fewshot)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    kw = dict(tokenize=False, date_string="26 Jul 2024")
    try:
        if answer is None:
            return tok.apply_chat_template(msgs, add_generation_prompt=True, **kw)
        return tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}],
                                       add_generation_prompt=False, **kw)
    except Exception as e:  # template rejects a system role
        _TEMPLATE_NOTES[tok.name_or_path] = f"system merged into user: {e!r}"
        msgs = [{"role": "user", "content": SYSTEM + "\n\n" + user}]
        if answer is None:
            return tok.apply_chat_template(msgs, add_generation_prompt=True, **kw)
        return tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}],
                                       add_generation_prompt=False, **kw)


def encode(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def answer_ids(tok, row, q, prompt_cond):
    """Context-dependent first-answer token ids for Yes and No, plus a multi-token flag."""
    ptxt = render(tok, row, q, prompt_cond)
    p = encode(tok, ptxt)
    out = {}
    for a in ("Yes", "No"):
        # Some templates (Mistral v0.3) move the system text when an assistant turn exists, so take
        # the continuation that follows the generation header in the full render and append it to
        # the real prompt.
        ftxt = render(tok, row, q, prompt_cond, answer=a)
        tail = ptxt[-24:]
        cont = ftxt[ftxt.rindex(tail) + len(tail):]
        full = encode(tok, ptxt + cont)
        if full[: len(p)] != p:
            raise ValueError(f"prompt is not a token prefix of prompt+{a!r}")
        rest = full[len(p):]
        # strip trailing end-of-turn tokens added by the template
        dec = [tok.decode([t]) for t in rest]
        ans = [t for t, d in zip(rest, dec) if a.startswith(d.strip()) and d.strip()]
        k = next(i for i, d in enumerate(dec) if d.strip())
        out[a] = dict(first=rest[k], pieces=rest[k: k + len(ans)] if ans else rest[k:k + 1],
                      multi=len(ans) > 1, decoded=dec)
    return out


# ----------------------------------------------------------------------------- token positions
SITE_COLS = ["pos_prior_subject", "pos_other", "pos_target_name_first", "pos_target_name_poss", "pos_prior_end",
             "pos_pre_target", "pos_subject_first", "pos_subject", "pos_subject_next", "pos_target_end",
             "pos_question_start", "pos_final", "n_tokens"]


def _word_pos(text, word):
    m = re.search(r"\b" + re.escape(word) + r"\b", text)
    return m.start() if m else -1


def positions(tok, df, prompt_cond="zeroshot", q="diff"):
    """Per story token positions in the rendered prompt for question q. Never asserts:
    returns per-story positions plus per-pair alignment diagnostics."""
    rows, ids_all = [], []
    for r in df.itertuples():
        prompt = render(tok, r._asdict(), q, prompt_cond)
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        offs, ids = enc["offset_mapping"], enc["input_ids"]

        def tok_at(ci):
            for k, (a, b) in enumerate(offs):
                if a <= ci < b:
                    return k
            raise ValueError(f"char {ci} not covered")

        key_ctx = 'Narrative context so far:\n"'
        key_tgt = 'Target clause (the very next clause):\n"'
        ctx0 = prompt.index(key_ctx) + len(key_ctx)
        tgt0 = prompt.index(key_tgt) + len(key_tgt)
        ctx = prompt[ctx0: prompt.index('"\n\nTarget clause', ctx0)]
        prior0 = ctx0 + ctx.index(r.prior)
        surf0 = tgt0 + _word_pos(r.target, r.target_surface)
        surf1 = surf0 + len(r.target_surface) - 1
        name_span = lambda nm: (prior0 + _word_pos(r.prior, nm), prior0 + _word_pos(r.prior, nm) + len(nm) - 1)
        last_T = prior0 + r.prior.rindex(r.target_name)
        pos = dict(
            pos_prior_subject=tok_at(name_span(r.prior_subject)[1]),
            pos_other=tok_at(name_span(r.other)[1]),
            pos_target_name_first=tok_at(name_span(r.target_name)[1]),
            pos_target_name_poss=tok_at(last_T + len(r.target_name) - 1),
            pos_prior_end=tok_at(prior0 + len(r.prior) - 1),
            pos_subject_first=tok_at(surf0),
            pos_subject=tok_at(surf1),
            pos_subject_next=tok_at(surf1 + 2),
            pos_target_end=tok_at(tgt0 + len(r.target) - 1),
            pos_question_start=tok_at(prompt.index("Situation dimension:")),
            pos_final=len(ids) - 1, n_tokens=len(ids),
        )
        pos["pos_pre_target"] = pos["pos_subject_first"] - 1
        # the token holding the subject's first char must start at it, else the span is merged with context
        pos["subject_tok_clean"] = offs[pos["pos_subject_first"]][0] >= surf0 - 1
        pos["subject_pieces"] = pos["pos_subject"] - pos["pos_subject_first"] + 1
        pos["target_end_tok_text"] = tok.decode([ids[pos["pos_target_end"]]])
        name_toks = set()
        for nm in (r.prior_subject, r.other, r.target_name):
            a, b = name_span(nm)
            name_toks |= {tok_at(c) for c in range(a, b + 1)}
            for m in re.finditer(r"\b" + re.escape(nm) + r"\b", r.prior):
                name_toks |= {tok_at(prior0 + c) for c in range(m.start(), m.end())}
        pos["_name_toks"] = name_toks
        pos["prefix_sha"] = sha256_bytes(np.asarray(ids[: pos["pos_target_end"] + 1], np.int64).tobytes())
        rows.append(pos)
        ids_all.append(ids)
    P = pd.DataFrame(rows, index=df.index)
    # pair alignment diagnostics
    diag = []
    for pid, g in df.groupby("pair_id"):
        if len(g) != 2:  # e.g. a single renamed donor story: no pair diagnostics
            continue
        i, j = g.index
        a, b = ids_all[i], ids_all[j]
        ok_len = len(a) == len(b)
        diff = {k for k, (x, y) in enumerate(zip(a, b)) if x != y} if ok_len else set()
        allowed = P.at[i, "_name_toks"] | P.at[j, "_name_toks"]
        same_sites = all(P.at[i, c] == P.at[j, c] for c in
                         ("pos_subject", "pos_subject_next", "pos_target_end", "pos_question_start", "pos_final",
                          "pos_pre_target", "pos_target_name_poss"))
        diag.append(dict(pair_id=pid, construction=g.construction.iloc[0], split=g.split.iloc[0],
                         equal_length=ok_len, n_diff_tokens=len(diff), diff_within_names=ok_len and diff <= allowed,
                         sites_aligned=same_sites,
                         subject_tok_clean=bool(P.at[i, "subject_tok_clean"] and P.at[j, "subject_tok_clean"]),
                         aligned=bool(ok_len and diff and diff <= allowed and same_sites)))
    P = P.drop(columns="_name_toks")
    return P, pd.DataFrame(diag), ids_all


# ----------------------------------------------------------------------------- activations
class Tap:
    """Records E (embedding output), B1..BL (block outputs) and the final norm output."""

    def __init__(self, model):
        self.model, self.h, self.store = model, [], {}

    def __enter__(self):
        m = self.model.model
        self.h.append(m.embed_tokens.register_forward_hook(lambda mod, i, o: self.store.__setitem__(0, o)))
        for k, blk in enumerate(blocks(self.model), 1):
            self.h.append(blk.register_forward_hook(
                lambda mod, i, o, k=k: self.store.__setitem__(k, o[0] if isinstance(o, tuple) else o)))
        self.h.append(m.norm.register_forward_hook(lambda mod, i, o: self.store.__setitem__("norm", o)))
        return self

    def __exit__(self, *a):
        for x in self.h:
            x.remove()
        self.h = []

    def stack(self, L):
        return torch.stack([self.store[k] for k in range(L + 1)], 0)  # [L+1, B, T, d]


class Edit:
    """Forward hooks editing the residual after block k (k>=1) or the embedding (k=0).
    spec: {k: fn(h)->h'} where h is the [B, T, d] tensor; fn must return a new tensor."""

    def __init__(self, model, spec):
        self.model, self.spec, self.h = model, spec, []

    def __enter__(self):
        for k, fn in self.spec.items():
            mod = self.model.model.embed_tokens if k == 0 else blocks(self.model)[k - 1]

            def hook(m, i, o, fn=fn):
                if isinstance(o, tuple):
                    return (fn(o[0]),) + tuple(o[1:])
                return fn(o)
            self.h.append(mod.register_forward_hook(hook))
        return self

    def __exit__(self, *a):
        for x in self.h:
            x.remove()
        self.h = []


class RowEdit:
    """Per-batch-row edits: items = list of (row, block k>=1, pos, fn) where fn maps the [d] vector
    at (row, pos) after block k to its replacement. Rows without items are untouched."""

    def __init__(self, model, items):
        self.model, self.h = model, []
        self.by_k = {}
        for row, k, pos, fn in items:
            self.by_k.setdefault(k, []).append((row, pos, fn))

    def __enter__(self):
        for k, lst in self.by_k.items():
            def hook(m, i, o, lst=lst):
                h = o[0] if isinstance(o, tuple) else o
                h = h.clone()
                for row, pos, fn in lst:
                    h[row, pos] = fn(h[row, pos].float()).to(h.dtype)
                return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
            self.h.append(blocks(self.model)[k - 1].register_forward_hook(hook))
        return self

    def __exit__(self, *a):
        for x in self.h:
            x.remove()
        self.h = []


class Stop(Exception):
    pass


@contextmanager
def stop_after(model, k):
    """Abort the forward pass after block k (saves compute for readout endpoints)."""
    def hook(m, i, o):
        raise Stop
    h = blocks(model)[k - 1].register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


@torch.inference_mode()
def forward_states(model, ids, upto=None, need_logits=False):
    """Run ids [B,T]; returns dict(states=[L+1,B,T,d] (bf16), norm=[B,T,d], logits=fp32 last pos or None).
    If upto is given, stops after block `upto` (states for 0..upto only)."""
    L = n_blocks(model)
    with Tap(model) as tap:
        if upto is not None and upto < L:
            try:
                with stop_after(model, upto):
                    model.model(input_ids=ids, use_cache=False)
            except Stop:
                pass
            return dict(states=torch.stack([tap.store[k] for k in range(upto + 1)], 0), norm=None, logits=None)
        model.model(input_ids=ids, use_cache=False)
        st = tap.stack(L)
        norm = tap.store["norm"]
    out = dict(states=st, norm=norm, logits=None)
    if need_logits:
        out["logits"] = head_logits(model, norm[:, -1])
    return out


# ----------------------------------------------------------------------------- scoring
def yn_scores(logits_fp32, yes_id, no_id):
    lp = torch.log_softmax(logits_fp32.double(), -1)
    r = (logits_fp32[..., yes_id] - logits_fp32[..., no_id]).double()
    mass = lp[..., yes_id].exp() + lp[..., no_id].exp()
    return r, lp[..., yes_id], lp[..., no_id], mass


def polarity(q):
    return QUESTIONS[q]["polarity"]
