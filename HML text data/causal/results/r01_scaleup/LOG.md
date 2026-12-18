# Experiment log: r01_scaleup

Entries are in time order. Each entry gives a hypothesis or decision, what was done, the result and an interpretation. Negative results stay in the log.

## 2026-12-17 22:05 · Setup
- Model roster from the researcher: Mistral-7B-Instruct-v0.3 (primary behavior), granite-3.3-2b-instruct (primary internal), granite-3.3-8b-instruct (replication), phi-4 (only if the other three are all weak). Llama-3.2-1B results are historical only.
- Compute: sbatch pinned to atl1-1-03-004-27-0 (8x L40S). All 8 GPUs were allocated when I checked, so jobs will queue.
- Env: new venv at /storage/ice1/8/3/pdhawale3/envs/shift. The home conda envs either lack torch or time out on NFS imports. Frozen package list: logs/env_freeze.txt.
- Data hash audit: the manifest's SHA-256 values match the CRLF form of both CSVs, and the checked-out files are LF. The contents are identical. Sealed checked by hash only.
- Code audit (static reading):
  - probe_check.py / causal_utils.resid hook `model.model.layers[L]`, so the old "layer L" is the output of block L+1, and the old "layer 0" is B1, not the raw embedding. To be confirmed numerically.
  - The stored pos_* columns were computed with the Llama tokenizer. `load_stimuli` recomputes them only for few-shot, so they must be recomputed for every new tokenizer.
  - The Yes/No IDs come from `tok.encode("Yes")[0]` with no context, while the protocol requires context-dependent IDs. To be audited per tokenizer.
  - Readout in phase1_patching uses the last block and a mean-difference direction. The new protocol endpoint is B ceil(.75L) with a logistic readout.
- protocol.yaml written before any new-model scores existed.

## 2026-12-17 22:30 · Audit (granite-2B tokenizer, CPU)
- Chat template accepts the system role. No date is inserted, rendering is deterministic, and the prefix through the target clause is identical across all 5 questions in both conditions.
- Answer tokens: single-token `Yes` / `No`, the same IDs in every context (the template appends `<|end_of_text|>`).
- **Alignment finding:** 65/192 pairs (all `canon`) are not token-aligned outside the name tokens. The name pools were chosen as single-token for *Llama*. In granite, many names split (`Emma`=Em|ma, `Lisa`=L|isa, `Rachel`=R|ache|l). Swapping a 2-token and a 1-token name shifts the words between them (53 pairs), or changes the total length (12 pairs). Dev aligned: 42/72.
- **Decision (implementation, not design):** keep all pairs and do not edit the corpus. Story-level analyses (screen, probes, ablation, steering) don't need alignment. Patching aligns donor and recipient by role, using each story's own position for each site. The strictly token-aligned subset is a pre-declared sensitivity analysis, and the `length_mismatch` flag is carried on every patch row.
- Few-shot demonstrations: no train story matches a demonstration's text exactly (`fewshot_demo_pairs_in_train` = []). Demonstrations reuse train names and frames but are not train items, so the effective training n is unchanged.

## 2026-12-17 22:55 · Audit (all four tokenizers, CPU)
- Mistral: `prompt` was not a token prefix of `prompt+answer`. Cause: the v0.3 template moves the system text when an assistant turn is present. Fix in `shiftlib.answer_ids`: take the continuation after the generation header (" Yes</s>") and append it to the real prompt. Mistral answers are then the single tokens ▁Yes / ▁No. The template folds the system text into the [INST] user block itself. No exception is raised, so the note "system role accepted" is technically true but misleading.
- Token alignment (pairs aligned outside name tokens, all / dev): granite-2B 127/42, granite-8B 127/42 (same tokenizer), Mistral 125/48, phi-4 192/72.
- Clause-final token: granite and Mistral `."`. phi-4 `."\n\n` (the token also absorbs the blank-line separator, before "Situation dimension"). Recorded rather than changed.
- The old code's context-free `encode("Yes")[0]` IDs happen to match the context-dependent IDs in all four tokenizers.

## 2026-12-17 23:40 · Historical Llama-1B audit (CPU) and protocol change C1
- Stored `log_odds` is a raw logit difference (|max| > 1; FP32 CPU run). No exact zeros. 49 near-ties (|r| < .01) in zero-shot, 0 in four-shot.
- Re-scored with score_shift_screen.py (logit_no := 0, logit_yes := log_odds): **zero-shot → weak** (different: 40/72 pairs, bal .507, yes-rate .06; same: 42/72, bal .535; reversal .25). **Four-shot → weak**: the model answers **Yes on 100% of prompts for all five questions** in train and dev (bal .50, reversal 0).
- The probe_check CSV relabelled to blocks: at the subject, B1 .75, B2 .96, B3+ 1.00. At the clause end, B1 .50, B3 .75, B4+ 1.00. Llama activations were not transferred, so the E-vs-B1 question is settled by code reading only: the hooks are on decoder-layer outputs, so the old "layer 0" = B1.
- **Design flaw found:** both original control questions (mentioned, tense) always have the answer Yes, so the old control accuracies (.90/.93) cannot separate competence from Yes-bias. The four-shot model "passes" them by always saying Yes.
- **Protocol change C1** (before any new score): added `mentioned_absent` and `tense_future`, both with answer No (see protocol.yaml `changes`). The original questions are kept.
