import argparse
import math
import random
import sys
import time

sys.modules["sklearn"] = None

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]


def average_precision(y, s):
    y, s = np.asarray(y), np.asarray(s)
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps = np.cumsum(y)[last]
    precision = tps / (last + 1)
    recall = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def masked_mean(hidden, mask):
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)


class ContextClassifier(torch.nn.Module):
    def __init__(self, model_name, n_out):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, n_out)

    def forward(self, input_ids, attention_mask, cur_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(self.dropout(masked_mean(h, cur_mask)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="distilroberta-base")
    p.add_argument("--context", type=int, default=3)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--max-epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--max-folds", type=int, default=None, help="for quick tests only")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    data = pd.read_csv(a.data, sep="\t")
    data["Text"] = data["Text"].fillna("").astype(str)
    num = data["Clause"].str.extract(r"^([A-Z])(\d+)$")
    assert (num[0] == data["Story"]).all() and data["Clause"].is_unique
    assert data.assign(n=num[1].astype(int)).sort_values(["Story", "n"], kind="stable").index.equals(data.index)
    text = data["Text"].str.strip().tolist()
    groups = data["Story"].to_numpy()
    pos = data.groupby("Story").cumcount().to_numpy()
    contexts = [" ".join(text[i - min(a.context, pos[i]):i]) for i in range(len(data))]
    pd.DataFrame({"Clause": data["Clause"], "context": contexts}).to_csv(f"{a.out}/finetune_contexts.csv", index=False)

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.truncation_side = "left"
    items = []
    for ctx, cur in zip(contexts, text):
        if ctx:
            enc, cur_id = tok(ctx, cur, truncation="only_first", max_length=a.max_len), 1
        else:
            enc, cur_id = tok(cur, truncation=True, max_length=a.max_len), 0
        cm = [int(s == cur_id) for s in enc.sequence_ids()]
        assert sum(cm) == len(tok(cur, add_special_tokens=False)["input_ids"]), "current clause truncated"
        items.append((enc["input_ids"], enc["attention_mask"], cm))
    Y = torch.tensor(data[LABELS].to_numpy(np.float32))

    def batches(idx, gen=None):
        order = torch.randperm(len(idx), generator=gen).tolist() if gen is not None else list(range(len(idx)))
        for s in range(0, len(order), a.batch):
            b = [int(idx[o]) for o in order[s:s + a.batch]]
            L = max(len(items[i][0]) for i in b)
            pad = lambda k, v: torch.tensor([items[i][k] + [v] * (L - len(items[i][k])) for i in b]).to(device)
            yield b, pad(0, tok.pad_token_id), pad(1, 0), pad(2, 0)

    def predict(model, idx):
        model.eval()
        out = []
        with torch.inference_mode():
            for _, ids, att, cm in batches(idx):
                out.append(torch.sigmoid(model(ids, att, cm)).float().cpu().numpy())
        return np.vstack(out)

    def train(train_idx, seed, n_epochs, val_idx=None):
        set_seed(seed)
        model = ContextClassifier(a.model, len(LABELS)).to(device)
        ytr = Y[train_idx]
        pos_weight = ((len(ytr) - ytr.sum(0)) / ytr.sum(0).clamp(min=1)).to(device)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
        steps = math.ceil(len(train_idx) / a.batch) * n_epochs
        sched = get_linear_schedule_with_warmup(opt, int(a.warmup * steps), steps)
        gen = torch.Generator().manual_seed(seed)
        history, best_ap, best_epoch, bad = [], -np.inf, n_epochs, 0
        for epoch in range(1, n_epochs + 1):
            model.train()
            total = 0.0
            for b, ids, att, cm in batches(train_idx, gen):
                loss = loss_fn(model(ids, att, cm), Y[b].to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                total += loss.item() * len(b)
            rec = {"epoch": epoch, "train_loss": total / len(train_idx)}
            if val_idx is not None:
                pv = predict(model, val_idx)
                rec["val_macro_AP"] = float(np.nanmean(
                    [average_precision(Y[val_idx, k].numpy(), pv[:, k]) for k in range(len(LABELS))]))
                if rec["val_macro_AP"] > best_ap + 1e-4:
                    best_ap, best_epoch, bad = rec["val_macro_AP"], epoch, 0
                else:
                    bad += 1
            history.append(rec)
            if val_idx is not None and bad >= a.patience:
                break
        return model, best_epoch, history

    def free(model):
        del model
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

    stories = sorted(set(groups))
    rows, logs = [], []
    for k, test in enumerate(stories[:a.max_folds]):
        val = stories[(k + 1) % len(stories)]
        te = np.flatnonzero(groups == test)
        tr = np.flatnonzero(groups != test)
        fit, va = tr[groups[tr] != val], tr[groups[tr] == val]
        assert test not in set(groups[tr]), "held-out story leaked into training"
        for seed in a.seeds:
            t0 = time.time()
            m, best_epoch, hist = train(fit, seed, a.max_epochs, va)
            free(m)
            m, _, _ = train(tr, seed, best_epoch)
            pr = predict(m, te)
            free(m)
            for j, i in enumerate(te):
                for c, l in enumerate(LABELS):
                    rows.append({"seed": seed, "Clause": data.at[i, "Clause"], "label": l, "prob": float(pr[j, c])})
            logs += [{"held_out": test, "val_story": val, "seed": seed, "best_epoch": best_epoch, **h} for h in hist]
            print(f"test {test} | val {val} | seed {seed} | best epoch {best_epoch} | "
                  f"val macro-AP {max(h['val_macro_AP'] for h in hist):.3f} | {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(f"{a.out}/finetune_oof_per_seed.csv", index=False)
    pd.DataFrame(logs).to_csv(f"{a.out}/finetune_log.csv", index=False)
    assert sys.modules.get("sklearn") is None, "scikit-learn got imported; two OpenMP runtimes could clash"
    print("done", flush=True)


if __name__ == "__main__":
    main()
