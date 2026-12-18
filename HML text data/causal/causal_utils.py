"""Shared helpers for the causal phases: model loading, residual caching, batched patching.

Hook point: output of decoder layer L (= hidden_states[L+1] in HF). A patch replaces the
residual stream at given positions after layer L with a donor's values (or any vector).

Efficient patching: a patch at position p cannot change anything before p. So we run the
recipient once with a KV cache, crop the cache to p, repeat it across a batch of patches,
and only forward tokens p..end. `verify_prefix_patching` checks this equals a full run.
"""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prompts import QUESTIONS, build_prompt  # noqa: E402

DATA = HERE / "data"
RESULTS = HERE / "results"


def load(model_name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    yes = tok.encode("Yes", add_special_tokens=False)[0]
    no = tok.encode("No", add_special_tokens=False)[0]
    return model, tok, device, yes, no


def layers(model):
    return model.model.layers


def encode(tok, row, q, device, fewshot=False):
    return tok(build_prompt(tok, row, q, fewshot), return_tensors="pt", add_special_tokens=False).input_ids.to(device)


POS_COLS = ["pos_subject", "pos_subject_next", "pos_prior_subject", "pos_target_name_first", "pos_other",
            "pos_target_name_poss", "pos_prior_end", "pos_target_end", "pos_question_start", "n_tokens"]


def load_stimuli(tok, fewshot=False, path=None):
    """Train/dev stimuli with token positions for the chosen prompt format (re-verified)."""
    from build_stimuli import token_positions
    df = pd.read_csv(path or DATA / "stimuli_trainside.csv", keep_default_na=False)
    if fewshot:
        pos = token_positions(tok, df.drop(columns=POS_COLS), fewshot=True)
        df[POS_COLS] = pos[POS_COLS].to_numpy()
    return df


@torch.inference_mode()
def resid(model, ids, end=None):
    """Output of every decoder layer (pre final norm, captured by hooks): [n_layers, seq, d].
    If `end` is given, only tokens [0, end] are run."""
    outs, hs = [], []
    for mod in layers(model):
        hs.append(mod.register_forward_hook(lambda m, i, o: outs.append((o[0] if isinstance(o, tuple) else o)[0].clone())))
    try:
        model.model(input_ids=ids if end is None else ids[:, : end + 1], use_cache=False)
    finally:
        for h in hs:
            h.remove()
    return torch.stack(outs, 0)


def signed(logits, yes, no, q):
    return QUESTIONS[q]["polarity"] * (logits[..., yes] - logits[..., no])


class Patcher:
    """Forward hooks that overwrite resid at (layer, positions) for chosen batch rows."""

    def __init__(self, model):
        self.model, self.handles, self.spec = model, [], {}

    def set(self, spec):  # spec: {layer: [(row, pos_tensor, values[len(pos), d]), ...]}
        self.spec = spec

    def __enter__(self):
        for L, mod in enumerate(layers(self.model)):
            self.handles.append(mod.register_forward_hook(self._hook(L)))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _hook(self, L):
        def f(mod, inp, out):
            items = self.spec.get(L)
            if not items:
                return None
            h = out[0] if isinstance(out, tuple) else out
            h = h.clone()
            for row, pos, val in items:
                h[row, pos] = val.to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return f


class Capture:
    """Forward hook storing the output of one decoder layer at the last position."""

    def __init__(self, model, layer):
        self.mod, self.value, self.h = layers(model)[layer], None, None

    def __enter__(self):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self.value = h[:, -1].float().clone()
        self.h = self.mod.register_forward_hook(f)
        return self

    def __exit__(self, *a):
        self.h.remove()


@torch.inference_mode()
def readout_resid(model, ids, end, read_layer):
    """Layer-`read_layer` output at position `end` (forward only up to `end`)."""
    with Capture(model, read_layer) as cap:
        model.model(input_ids=ids[:, : end + 1])
    return cap.value[0]


@torch.inference_mode()
def patched_readout(model, patcher, ids, end, read_layer, p, cache, patches):
    """Like patched_final_logits, but returns layer-`read_layer` output at `end` per patch row."""
    B = len(patches)
    chunk = ids[:, p: end + 1].expand(B, -1)
    c = None
    if cache is not None:
        c = copy.deepcopy(cache)
        c.batch_repeat_interleave(B)
    spec = {}
    for b, (L, pos, val) in enumerate(patches):
        spec.setdefault(L, []).append((b, torch.as_tensor([q - p for q in pos]), val))
    patcher.set(spec)
    with Capture(model, read_layer) as cap:
        model.model(input_ids=chunk, past_key_values=c, use_cache=c is not None)
    patcher.set({})
    return cap.value


@torch.inference_mode()
def prefix_cache(model, ids, p):
    """KV cache for tokens [0, p) of a single sequence."""
    if p == 0:
        return None
    out = model(input_ids=ids[:, :p], use_cache=True)
    return out.past_key_values


@torch.inference_mode()
def patched_final_logits(model, patcher, ids, p, cache, patches):
    """patches: list of (layer, positions[list of abs idx >= p], values[n_pos, d]).
    Returns final-position logits [len(patches), vocab]."""
    B = len(patches)
    chunk = ids[:, p:].expand(B, -1)
    c = None
    if cache is not None:
        c = copy.deepcopy(cache)
        c.batch_repeat_interleave(B)
    spec = {}
    for b, (L, pos, val) in enumerate(patches):
        spec.setdefault(L, []).append((b, torch.as_tensor([q - p for q in pos]), val))
    patcher.set(spec)
    out = model(input_ids=chunk, past_key_values=c, use_cache=c is not None)
    patcher.set({})
    return out.logits[:, -1, :].float()


@torch.inference_mode()
def verify_prefix_patching(model, patcher, ids, donor_resid, L, pos, tol=1e-3):
    p = min(pos)
    a = patched_final_logits(model, patcher, ids, p, prefix_cache(model, ids, p), [(L, pos, donor_resid[L, pos])])
    b = patched_final_logits(model, patcher, ids, 0, None, [(L, pos, donor_resid[L, pos])])
    err = (a - b).abs().max().item()
    scale = b.abs().max().item()
    assert err <= tol * max(1.0, scale), f"prefix-cache patching mismatch: {err} (scale {scale})"
    return err


def sites(row):
    """Named sites -> absolute token positions (lists). Identical for both stories of a pair."""
    s1, s2 = sorted([int(row.pos_prior_subject), int(row.pos_other)])
    n, q0 = int(row.n_tokens), int(row.pos_question_start)
    return {
        "name_slot1": [s1], "name_slot2": [s2], "T_poss": [int(row.pos_target_name_poss)],
        "prior_end": [int(row.pos_prior_end)], "subject": [int(row.pos_subject)],
        "subject_next": [int(row.pos_subject_next)], "target_end": [int(row.pos_target_end)],
        "question": list(range(q0, n - 1)), "final": [n - 1],
    }


def rename(row, mapping):
    """Copy of a stimulus row with names replaced (word-boundary safe)."""
    r = row.copy()
    pat = re.compile(r"\b(" + "|".join(map(re.escape, mapping)) + r")\b")
    for col in ("setup", "prior", "target"):
        r[col] = pat.sub(lambda m: mapping[m.group(1)], r[col])
    for col in ("target_name", "other", "prior_subject", "distractor"):
        if r[col] in mapping:
            r[col] = mapping[r[col]]
    return r


def cluster_boot_ci(values, clusters, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [np.asarray(values)[np.asarray(clusters) == c] for c in pd.unique(clusters)]
    if len(groups) < 2:
        return (np.nan, np.nan)
    means = [np.mean(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]))
             for _ in range(n_boot)]
    return tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))
