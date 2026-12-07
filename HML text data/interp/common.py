from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import psutil
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

MODEL_REPO = "unsloth/gemma-3-270m-it"
SAE_REPO = "google/gemma-scope-2-270m-it"
SAE_ID = "resid_post/layer_12_width_16k_l0_medium"
CACHE_LAYERS = (5, 9, 12, 15)
SAE_LAYER = 12

torch.manual_seed(0)
torch.set_grad_enabled(False)

WORDINGS = {
    "A_change": "Did the subject change from the first sentence to the second?",
    "B_same": "Did the two sentences have the same subject?",
}
WORDING_SIGN = {"A_change": +1, "B_same": -1}


def user_text(prior: str, target: str, wording: str) -> str:
    return f"{prior} {target}\n\n{WORDINGS[wording]} Answer Yes or No."


_MODEL = None
_TOK = None


def load_model():
    global _MODEL, _TOK
    if _MODEL is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _TOK = AutoTokenizer.from_pretrained(MODEL_REPO)
        _MODEL = AutoModelForCausalLM.from_pretrained(MODEL_REPO, dtype=torch.float32)
        _MODEL.eval()
    return _MODEL, _TOK


def decoder_layers(model):
    m = model
    for attr in ("model", "language_model"):
        if hasattr(m, attr) and not hasattr(m, "layers"):
            m = getattr(m, attr)
    if hasattr(m, "layers"):
        return m.layers
    return model.model.layers


FEWSHOT_DEMOS = [
    ("Ben stood with Anna by Anna's car.", "Anna laughed.", True),
    ("Lily talked to Maya about Lily's old shoes.", "Lily looked away.", False),
    ("At recess, Emma waited for Jack near Emma's table.", "Emma called out.", False),
    ("Sam gave Lucy a coin from Lucy's bag.", "Lucy zipped the bag.", True),
]
PROMPT_CHOICE_FILE = OUT / "prompt_choice.json"


def prompt_style() -> str:
    env = os.environ.get("PILOT_PROMPT_STYLE")
    if env:
        return env
    if PROMPT_CHOICE_FILE.exists():
        return json.loads(PROMPT_CHOICE_FILE.read_text())["style"]
    return "zeroshot"


def chat_messages(prior: str, target: str, wording: str, style: str | None = None):
    style = style or prompt_style()
    msgs = []
    if style == "fewshot":
        for p, t, changed in FEWSHOT_DEMOS:
            yes = changed if WORDING_SIGN[wording] > 0 else not changed
            msgs += [{"role": "user", "content": user_text(p, t, wording)},
                     {"role": "assistant", "content": "Yes" if yes else "No"}]
    elif style != "zeroshot":
        raise ValueError(style)
    msgs.append({"role": "user", "content": user_text(prior, target, wording)})
    return msgs


def build_prompt(tok, prior: str, target: str, wording: str, style: str | None = None):
    msgs = chat_messages(prior, target, wording, style)
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
    return text, enc["input_ids"], enc["offset_mapping"][0].tolist()


def token_index_for_char(offsets, char_end: int) -> int:
    pos = char_end - 1
    for i, (s, e) in enumerate(offsets):
        if s <= pos < e:
            return i
    raise ValueError("char position not covered by any token")


def subject_token_index(tok, text: str, offsets, prior: str, target: str, subj_name: str) -> int:
    story = f"{prior} {target}"
    story_start = text.rindex(story)
    tgt_start = story_start + len(prior) + 1
    name_start = tgt_start + target.index(subj_name)
    return token_index_for_char(offsets, name_start + len(subj_name))


def yes_no_ids(tok):
    y = tok.encode("Yes", add_special_tokens=False)
    n = tok.encode("No", add_special_tokens=False)
    assert len(y) == 1 and len(n) == 1, (y, n)
    return y[0], n[0]


@contextmanager
def residual_hooks(model, capture: dict | None = None, layers=CACHE_LAYERS, edits: dict | None = None):
    handles = []
    layer_mods = decoder_layers(model)
    want = set(layers) | set((edits or {}).keys())
    for L in want:
        def hook(mod, inp, out, L=L):
            h = out[0] if isinstance(out, tuple) else out
            if edits and L in edits:
                h = edits[L](h)
            if capture is not None and L in layers:
                capture[L] = h[0].detach().clone()
            if isinstance(out, tuple):
                return (h,) + tuple(out[1:])
            return h
        handles.append(layer_mods[L].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def yes_no_gap(logits_last: torch.Tensor, yid: int, nid: int):
    lp = torch.log_softmax(logits_last.float(), dim=-1)
    return float(lp[yid] - lp[nid]), float(lp[yid].exp() + lp[nid].exp())


class JumpReLUSAE:
    def __init__(self, sae_id: str = SAE_ID):
        cfg = json.load(open(hf_hub_download(SAE_REPO, f"{sae_id}/config.json")))
        p = load_file(hf_hub_download(SAE_REPO, f"{sae_id}/params.safetensors"))
        self.cfg = cfg
        self.w_enc, self.b_enc = p["w_enc"], p["b_enc"]
        self.w_dec, self.b_dec = p["w_dec"], p["b_dec"]
        self.threshold = p["threshold"]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = x.float() @ self.w_enc + self.b_enc
        return pre * (pre > self.threshold)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.w_dec + self.b_dec


class Meter:

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.proc = psutil.Process()
        return self

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t0
        mi = self.proc.memory_info()
        self.peak_mb = getattr(mi, "peak_wset", mi.rss) / 2**20
        log_cost(self.name, self.seconds, self.peak_mb)


def log_cost(method: str, seconds: float, peak_mb: float):
    path = OUT / "costs.json"
    d = json.loads(path.read_text()) if path.exists() else {}
    d[method] = {"seconds": round(seconds, 2), "peak_mb": round(peak_mb, 1)}
    path.write_text(json.dumps(d, indent=2))


def pair_accuracy(score_shift: np.ndarray, score_noshift: np.ndarray) -> tuple[int, int]:
    return int(np.sum(score_shift > score_noshift)), len(score_shift)
