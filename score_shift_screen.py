#!/usr/bin/env python3
"""Route a complete development screen for the character-shift experiment.

Usage: python score_shift_screen.py dev_primary.csv > dev_gate.json
Python 3.9+ standard library. Send only the two primary questions from ONE
model, prompt condition and run. Convert log probabilities or logits to nats.
The input is a normalized export, not the raw output of behavior_screen.py.
This tool does no model inference and never selects a site or reads the sealed set.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from statistics import fmean, median

VERSION = "shift-screen-v1"
FIELDS = ("run_id", "model", "prompt_id", "split", "construction", "pair_id",
          "condition", "question", "logit_yes", "logit_no", "yesno_mass")
QUESTIONS = ("different", "same")
CONDITIONS = ("shift", "no_shift")
TOL = 1e-6
LIMITS = {
    "behavior": dict(pair_correct=60, balanced_accuracy=.75, min_recall=.70,
                     median_mass=.80, mean_gap=.20, positive_constructions=5,
                     reversal_rate=.80, both_correct_rate=.65),
    "graded": dict(pair_correct=48, median_mass=.50, mean_gap=.05,
                   positive_constructions=4),
}


def sign(value):
    return int(value > TOL) - int(value < -TOL)


def read_screen(stream):
    reader = csv.DictReader(stream)
    keys = reader.fieldnames or []
    if len(keys) != len(set(keys)) or not set(FIELDS).issubset(keys):
        raise ValueError("Expected unique CSV headers including " + ",".join(FIELDS))
    info = None
    pairs = defaultdict(dict)
    for i, row in enumerate(reader, start=2):
        if None in row or any(not (row.get(k) or "").strip() for k in FIELDS):
            raise ValueError(f"Row {i}: missing field or malformed CSV")
        item = {k: row[k].strip() for k in FIELDS}
        if item["split"] != "dev":
            raise ValueError(f"Row {i}: this screen accepts dev only")
        run = {k: item[k] for k in FIELDS[:4]}
        if info is not None and info != run:
            raise ValueError(f"Row {i}: mixed runs. Export each condition separately.")
        info = run
        key = (item["construction"], item["pair_id"])
        c, q = item["condition"], item["question"]
        if c not in CONDITIONS or q not in QUESTIONS:
            raise ValueError(f"Row {i}: invalid condition or question")
        if (c, q) in pairs[key]:
            raise ValueError(f"Row {i}: duplicate observation")
        try:
            y, n, m = (float(item[k]) for k in FIELDS[-3:])
        except ValueError as exc:
            raise ValueError(f"Row {i}: nonnumeric logit or mass") from exc
        if not all(map(math.isfinite, (y, n, y-n, m))) or not 0 <= m <= 1:
            raise ValueError(f"Row {i}: nonfinite score or mass outside [0,1]")
        pairs[key][c, q] = (y-n, m)
    groups = defaultdict(list)
    for key in sorted(pairs):
        if len(pairs[key]) != 4:
            raise ValueError(f"Incomplete pair {key}")
        groups[key[0]].append(pairs[key])
    if len(groups) != 6 or any(len(v) != 12 for v in groups.values()):
        raise ValueError("Expected 6 dev constructions x 12 complete pairs x 4 scores")
    return info, dict(groups)


def summary(pairs):
    out = {}
    for q in QUESTIONS:
        polarity = 1 if q == "different" else -1
        gaps, masses, raw = [], [], []
        correct = {c: 0 for c in CONDITIONS}
        for pair in pairs:
            scores = {}
            for c in CONDITIONS:
                gap, mass = pair[c, q]
                raw.append(sign(gap))
                masses.append(mass)
                scores[c] = polarity * gap
                correct[c] += sign(scores[c]) == (1 if c == "shift" else -1)
            gaps.append(scores["shift"] - scores["no_shift"])
        recalls = {c: correct[c] / len(pairs) for c in CONDITIONS}
        hits = sum(sign(g) == 1 for g in gaps)
        out[q] = dict(pair_correct=hits, pair_accuracy=hits/len(pairs),
                      pair_ties=sum(sign(g) == 0 for g in gaps),
                      individual_accuracy=sum(correct.values())/(2*len(pairs)),
                      balanced_accuracy=fmean(recalls.values()), recall=recalls,
                      min_recall=min(recalls.values()), mean_gap=fmean(gaps),
                      median_gap=median(gaps), median_mass=median(masses),
                      yes_rate=raw.count(1)/len(raw), answer_ties=raw.count(0))
    flips, both = [], []
    for pair in pairs:
        for c in CONDITIONS:
            a, b = (sign(pair[c, q][0]) for q in QUESTIONS)
            flips.append(a*b == -1)
            target = 1 if c == "shift" else -1
            both.append(a == target and b == -target)
    out.update(pairs=len(pairs), reversal_rate=fmean(flips), both_correct_rate=fmean(both))
    return out


def evaluate(stream):
    info, groups = read_screen(stream)
    by_construction = {k: summary(v) for k, v in groups.items()}
    pooled = summary([p for rows in groups.values() for p in rows])
    for q in QUESTIONS:
        pooled[q]["positive_constructions"] = sum(
            x[q]["mean_gap"] > TOL for x in by_construction.values())
    missed = {}
    for route, limits in LIMITS.items():
        failures = []
        for metric, threshold in limits.items():
            if metric in ("reversal_rate", "both_correct_rate"):
                checks = [(metric, pooled[metric])]
            else:
                checks = [(q + "." + metric, pooled[q][metric]) for q in QUESTIONS]
            failures.extend(name for name, v in checks if v + 1e-12 < threshold)
        missed[route] = failures
    if not missed["behavior"]:
        route = "behavior"
    elif not missed["graded"]:
        route = "graded"
    elif any(pooled[q]["median_mass"] < .5 for q in QUESTIONS):
        route = "format_check"
    else:
        route = "weak"
    return dict(version=VERSION, run=info, route=route, thresholds=LIMITS,
                failed_criteria=missed, pooled=pooled, by_construction=by_construction,
                leave_one_construction_out={
                    k: summary([p for j, rows in groups.items() if k != j for p in rows])
                    for k in groups})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="one normalized dev CSV, UTF-8")
    args = parser.parse_args()
    try:
        with open(args.csv_path, encoding="utf-8-sig", newline="") as stream:
            result = evaluate(stream)
        print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))
    except (OSError, csv.Error, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
