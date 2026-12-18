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

## 2026-12-17 23:20 · Compute moved; GPU audit; batch-shape fix
- Researcher allowed unpinned jobs. `sx_job.sh` now requests `-p coc-gpu,ice-gpu --gres=gpu:1 -C "gpu-a100|gpu-h100|gpu-h200|gpu-l40s|gpu-a40"`: native bf16 and ≥40 GB. Slurm's estimated start was 03:39 this way versus 11:20 pinned. The first jobs landed on A100-PCIE-40GB (coc-gpu, QOS coc-ice). Per model there is now one prep job (audit → screens → extracts) plus one chain job per condition.
- PACE rules checked (login banner and GA SS-22-002): none of our models or libraries is prohibited. No Qwen/DeepSeek. Heavy work stays in sbatch, and the model download was done on the login node before this check.
- The first GPU audit crashed in the JSON writer (numpy.bool). Fixed and rerun.
- **GPU audit, all three models: every gated check passes.** E at the target subject is bit-identical across pairs (max |Δ| = 0). B1 differs (median ‖Δ‖ granite-2B .046, Mistral .0013, granite-8B .10), which confirms numerically that the old "layer 0" = B1. Identity edits, zero steering, future-position patches and non-final post-BL edits give exactly 0 change. Final-position patch after BL reproduces the donor exactly. Log-prob difference = logit difference (≤1e-6). The subject patch has a nonzero effect.
- **Batch-shape nondeterminism:** the same input at batch 3 versus batch 1 changes the bf16 logits by up to 0.39 (granite-2B), 0.62 (Mistral), 0.73 (granite-8B) nats (max over the vocabulary). Effects of that size would be confounded. **Fix (before any patch or intervention ran):** every patch/intervention forward is a fixed-shape batch with row 0 = the unedited recipient and padding = unedited rows. Effects are taken against the clean row of the same batch. sx_effects rebuilds edited scores as clean_ref + (edited − same-batch clean). Synthetic test: injected batch offsets (spread 3.3) are removed exactly. Screens use batch 1 throughout and are unaffected.

## 2026-12-17 23:35 · Screens (dev, scorer routes)
- granite-2B zero-shot **graded**. granite-2B four-shot **weak**. granite-8B zero-shot **graded**. Mistral-7B zero-shot **graded**. Others pending.
- Common pattern: the continuous Yes–No gap orders shift > no-shift (e.g. Mistral pairs 60/72 and 71/72, mean gap +3.9 / +3.1 nats, 6/6 constructions positive). The discrete answers are dominated by response bias: Mistral answers Yes to *both* "different" and "same" on ~100% of stories (balanced accuracy .50/.51, reversal .01). The reliable-behavior route fails on balanced accuracy, minimum recall, reversal and both-correct for every model.
- Interpretation (exploratory): sensitivity of the answer logits to the manipulation, without reliable explicit judgments. Per protocol: Study A runs as **graded** (exploratory signed-gap effects, no claims of task performance). Study B continues as primary. **phi-4 is not triggered** (not all models are weak).
- Controls (change C1 vindicated): Mistral answers *No* to "Is ⟨name present in the story⟩ mentioned?" (accuracy .01) and No to the absent-name version (1.00). granite-2B four-shot shows the same pattern (.05 / 1.00). With only the original Yes-answer controls, a Yes-biased model would have looked competent. So the control questions are themselves bias-dominated, and selectivity comparisons must use margin changes, not accuracy.

## 2026-12-17 23:45 · Pre-registration: bounded task diagnostics (branch "all original screens weak or graded")
- Trigger: every completed screen so far is graded or weak. The continuous gap is positive, but the discrete answers are bias-dominated (Yes to both wordings, reversal ≈ .01–.22).
- Hypothesis H-D1: the failure is in mapping the representation to a Yes/No response (polarity and answer bias), not in tracking the subject. Predictions: (a) the plain-language wording leaves the bias pattern unchanged; (b) an A/B forced choice with mappings reversed per story removes the shared Yes-bias, so the label-difference score separates shift vs no-shift under *both* mappings; (c) recall of the previous and current subject by name is accurate (≥ .9).
- Disconfirmation: if A/B also fails under both mappings and recall is poor, the problem lies upstream (subject tracking or reading the task), not only in answer mapping.
- Fixed set, zero-shot only (the few-shot demonstrations are Yes/No-specific), train+dev, the same groups as the screen: plain_diff/plain_same (Yes/No); ab_map1 (A=same, B=different) and ab_map2 (A=different, B=same); recall_prev/recall_curr with candidate order counterbalanced, scored by teacher-forced full-name log-probabilities. Stop after this set. Results are reported separately from the primary screen, and the primary endpoint is not replaced.

## 2026-12-18 00:00 · Study B readout, granite-2B zero-shot
- **Primary endpoint usable**: B30, clause end. Dev pairs 72/72, story AUROC .986, balanced acc .931, 6/6 constructions positive, C=.01 (LOCO log loss). Margins median 5.3 log-odds (q05 2.4).
- Cross-checks: mean-difference readout 72/72. Construction-half logistic fits 72/72 each; cosine with the other half's mean-difference direction .62/.66. OOF readouts: 9/10 held-out constructions at 1.00, C4_ditransitive .75.
- **E-tie check (numerical):** at B0 (raw embedding) the subject site gives 72/72 exact ties, as predicted. Subject-site pair accuracy by block: B1 .62, B2 .93, B3 .92, B4+ 1.00. This settles that a "layer 0 = .75" result can only be B1.
- Order overlap: cos(shift, order) at the subject = −.85 at B1, −.15 to −.67 later. The order-residualized shift direction keeps dev pair acc .93 (B2) to 1.00 (B5+). The signal is not reducible to the train-fitted order direction.
- Pre-target token: dev pair acc .54–.69, AUROC ≤ .68. The prior clause weakly predicts the label (open: the recency challenge is not yet built).

## 2026-12-18 00:25 · Bounded task diagnostics: results (zero-shot, dev)
- (a) Plain wording: **unchanged**. All three graded; Mistral still answers Yes on 99% of items to both wordings (reversal .01). Prediction confirmed.
- (b) A/B forced choice with mappings reversed: the label score separates shift > no-shift under **both** mappings (Mistral mean s shift/no-shift: map1 −4.7/−14.2, map2 +2.2/−4.3. Scorer adapter: pairs 70/72 and 71/72, gaps +9.4/+6.5). Answers now follow the mapping (reversal .76 Mistral, .77 granite-8B, .37 granite-2B). Label bias remains (P(A) .83/.40 Mistral; granite-8B .76/.01). Balanced accuracy .51–.74 → still **graded**. Prediction partly supported: removing the shared Yes-token improves consistency but not reliable judgments.
- (c) Recall: the current subject is named near-perfectly (Mistral, granite-8B 1.00; granite-2B .94–1.00). The **previous subject is not**: asked "Who is the subject of the immediately preceding clause?", Mistral names the *target* clause's subject on every shift story (accuracy shift .00, no-shift 1.00), and granite-8B does too (.06/1.00). granite-2B is partial (.45/1.00). This is not a first-mention bias (rate .50). Prediction (c) **fails**, in a systematic way.
- Interpretation (exploratory): the explicit comparison the questions require has a broken input. Under this framing the models do not retrieve the previous subject. Either the phrase "immediately preceding clause" resolves to the target clause, or the previous subject is not accessible. These cannot be distinguished within the pre-registered set (stopped here as planned). Next experiment: reword the recall question ("the clause in the narrative context", quoting the clause), which separates misreading from inaccessibility.
- Implication for Study A: the Yes/No gap sensitivity cannot be read as a working explicit comparison. Study B (internal readout) is unaffected.

## 2026-12-18 00:35 · Study B whole-state patch map + site selection, granite-2B zero-shot
- Complete: 192 pairs × 2 donor directions × 7 sites × B1–B29 = 77,952 rows. Effect P in readout log-odds (dev mean clean |gap| 5.8).
- Dev map: **prior-clause subject name** B1–B8 P ≈ 4.2–6.0 (near-complete transfer; gone by B12; partly mechanical, since swapping that token swaps who the previous subject was). **Target subject**: B10 .61, **B13 2.63, B15 2.06**, B16 1.51, B20 .23. Target verb peaks B15 (.62). Other name, possessive, prior-clause end, pre-target ≈ 0.
- Reading: previous-subject identity is carried at its own position early; the shift-predictive information is present at the target subject in middle blocks (B10–B16) and feeds the B30 readout. This is not yet evidence about *where the comparison is computed*.
- Selection (rule as pre-registered; train rank by OOF P): train top 3 = B15, B13, B16 plus anchor B10. All are eligible on dev (positive in both directions, 6/6 constructions). **Selected B13** (dev 2.63). Anchor B10. Strongest non-subject alternative (exploratory, never selected): prior-subject B2.
- Sensitivity: subject B10 P token-aligned .58 vs role-aligned-only .66 (no alignment artefact visible).

## 2026-12-18 00:50 · Recency challenge, granite-2B zero-shot (no refitting)
- Built from every train/dev item: the prior clause is held fixed (possessive owner = prior subject or the other name), and the target subject varies. 384 pairs (dev 144). Factors crossed: order × whether the shift target is last-mentioned; label balanced against target_is_last. The pre-target prefix is identical in all pairs.
- **Frozen B30 readout: not a recency shortcut.** Dev 142/144; shift target not last 70/72 (gap 5.1), last 72/72 (6.1). Train 237/240. Original-train mean-diff directions at the subject: dev .98–.99 from B13 onward in both subsets.
- **Model Yes/No gap: partly recency-driven.** "Different": works only when the shift target is not last-mentioned (66/72, gap +.64) and fails when it is (35/72, −.05). "Same": 64/72 vs 58/72.
- Pre-target sanity: B0 ties 144/144. Later blocks differ by 1e-5 to 2e-3 projection units (bf16 kernel variation across sequence lengths), about 1000× below the subject gap at B13 (1.80). Negligible but recorded.
- Bug: interv_readout failed in the first seconds (`positions()` assumed 2 stories per pair, but the renamed donor is a single story). Fixed and resubmitted as separate jobs. No results were affected (none existed).

## 2026-12-18 01:20 · OOM in four-shot interventions
- granite-2B four-shot: interv_readout (both sites) and interv_behavior ran out of memory on an A100-40GB (eager attention, ~3× longer prompts, batch 32). No results were produced, and the empty output dirs were removed.
- Fix: the fixed batch shape is now 32 for zero-shot and 8 for four-shot, constant within a run, so in-batch clean rows remain valid. Added `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Chain resubmitted (completed steps are skipped).
- The patch sweep for four-shot (readout) completed before the fix at batch 32; with the stop-after-readout forward it fit in memory.

## 2026-12-17 23:40 → overnight plan (researcher instruction: maximise information by ~08:00)
New analyses are all EXPLORATORY unless they are the existing protocol contrasts; no threshold, gate or primary contrast was changed.

### Fixes before new submissions
- `sx_interv.py`: run() now under `torch.inference_mode()`. Steering/LEACE tensors had made outputs require grad → crash on `.numpy()` (granite-2B behaviour asite; Mistral readout bsite/anchor). No results were produced by the failed runs.
- `sx_interv.py`: per-story checkpointing (`rows.partial.jsonl`, resume on restart, de-dup, completeness assert).
- `sx_interv.py`: `--dtype fp32` for numerical reference reruns (recorded in edits_meta.json).
- GPU smoke test `sx_smoke.py` (1 pair, 3 controls, readout + behaviour + effects) passed before the full interventions were released.
- Walltimes of queued jobs shortened (chains 5 h, interventions 3 h, recency 1.5 h): the scheduler limit is GPU-minutes per user (MaxGRESRunMinsPerUser), so 16 h requests were blocking starts. Granite-8B zero-shot chain was already running; four-shot chains were already running and were not cancelled.

### PRIMARY Study-B result (granite-2B zero-shot, frozen B30 readout, dev, 72 pairs / 6 constructions)
- Site B13 (selected): clean G +5.80 [4.54, 7.10]; A(learned mean-ablation) +1.28 [0.99, 1.59]; **D vs rotated +1.28 [0.99, 1.58]** (learned rank 1.0 of 200 rotated draws). D vs random +1.28, vs shuffled-label +0.87 [0.68, 1.07]. LEACE +1.25; order-direction ablation +0.07 [−0.02, 0.15]; order-residualised direction +1.06.
- Anchor B10: D vs rotated +0.43 [0.29, 0.59].
- The learned rank-1 edit removes ~22% of the readout gap while whole-state patching at B13 transfers most of it → conditional item 12 triggered (rank-k subspace study, exploratory).
- Steering is monotone (Δs −1.17 … +1.39 for α −2 … +2).

### Numerical stability audit (`sx_numaudit.py`, 20 train stories, Study-B site)
- Methods: production fixed-shape batch (M1), same batch reversed with clean last (M2), batch size 1 bf16 (M3), FP32 batch size 1 reference (M4).
- Self-patch, identical input and zero-strength steering are exactly 0 in every method; M1 and M2 agree exactly (row order does not matter).
- Versus FP32: readout endpoint errors are unbiased (mean ≤0.04, SD 0.03–0.10; per-story contrast correlation with FP32 ≥0.999). Answer-score endpoints: unbiased (mean |err| ≤0.04) but per-story SD ≈0.1–0.14, comparable to per-story behavioural effects (granite contrast corr 0.83, Mistral 0.98).
- Decision: readout results stand. Behavioural intervention effects are flagged as noise-limited per story; the granite-2B B13 behavioural intervention is rerun in FP32 (`asite_fp32`) next to the bf16 run, and both are reported.

### Exploratory jobs submitted
recency-interventions (`sx_recint.py`, granite-2B zs B13; recency direction from a separate counterbalanced TRAIN set with predicates rotated, 0 overlap with the challenge), retrieval diagnostic (`sx_retrieval.py`, 3 models, dev), identity accessibility (`sx_identity.py`, CPU, train LOCO), calibration (`sx_calib.py`, CPU), cross-layer/cross-prompt (`sx_xlayer.py`, CPU), subspace (`sx_subspace.py`), Zacks parser-only transfer (`sx_zacks_annot.py` → `sx_zacks.py` → `sx_zacks_report.py`), morning report (`sx_report.py`).
- `sx_calib.py` first run failed (`C.eval` is the pandas method, not the column); fixed and rerun. `sx_subspace.py` first run failed (float pair indices); fixed and resubmitted.
- Zacks annotation ran on the login node (spaCy small, <1 min CPU). Eligibility frozen before any model run: sha256 f11b8a17…; 558 eligible (explicit subject), 195 behaviour-only (implied subject), 4 excluded (initial clauses). human_reviewed = false.

## 2026-12-18 00:15 · Recency intervention study (exploratory; granite-2B zs, B13, target-subject site)
Directions fitted on TRAIN only: shift (original train mean-diff), order, recency (separate counterbalanced train set, 480 stories, 0 overlap with challenge). cos(recency, shift) = +.17, cos(order, shift) = −.54, cos(recency, order) = −.07.
D vs size-matched rotated controls (dev; G = shift − no_shift gap; positive D = edit shrinks the gap):
- Frozen B30 readout: shift +1.29 [0.99, 1.59] (orig dev), +1.22 (recency dev), the same whether or not the shift target is the last-mentioned name. Recency −0.01…−0.08 (≈0). Order +0.05…+0.09 (CI includes 0).
- Answer 'diff': shift +0.08 [0.04, 0.12] orig, +0.10 recency dev. Recency: +0.15 [0.09, 0.21] when the target is NOT last; −0.20 [−0.25, −0.15] when it IS last (removing the recency component improves discrimination where clean behaviour fails).
- Answer 'same': shift +0.36 [0.22, 0.48] orig; recency +0.27 (not last) vs −0.40 [−0.50, −0.32] (last).
- Direction patch (shift): readout P 1.58–1.66; answers 0.10–0.48. Recency steering ±1 SD: readout |Δ| ≤ .07, answers ±0.1–0.2.
Reading: the readout carries the shift variable and ignores recency; the answer pathway mixes shift and recency information present at the same token. This matches the recency-challenge behaviour (35/72 when the target is last). Caveats: answer effects are small (0.1–0.4 logits) and near the per-story bf16 noise (SD ~0.1, unbiased), and the recency direction comes from a different stimulus family.

## 2026-12-18 00:20 · Subspace analysis (conditional item 12, exploratory; granite-2B zs B13, dev)
Subspaces fitted on TRAIN within-pair differences (uncentred SVD), plus the regularised probe direction; 50 random orthonormal k-frames per subspace as size-matched controls.
- Readout D vs rotated: meandiff (rank 1) +1.30 [1.01, 1.60] (22% of G); pca2 +1.32; pca4 +1.36; pca8 +1.42 [1.11, 1.73] (24%). L2 probe direction +0.61 [0.49, 0.75] (10%; cos .69 with meandiff).
- Answers: 'diff' meandiff +0.08 → pca8 +0.13; 'same' +0.36 → +0.54. Probe direction ~0.
- Reading: extra linear dimensions of the within-pair difference add almost nothing. Mean ablation of a rank-k subspace is not the missing ingredient. For comparison on the per-story patch scale: direction patching (swapping only the shift projection with the partner's) gives readout P = 1.66 vs whole-state patching P = 2.63 at B13, so one direction carries ~63% of the whole-state swap. Mean-ablation (to the train mean) is a weaker intervention than a swap. The primary rank-1 result is unchanged.
- Zacks: the first granite-2B/Mistral runs failed (`r.item` is the pandas Series method, not the column); fixed and resubmitted (7823434/7823436). No outputs were produced.

## 2026-12-18 00:50 · Cross-condition Study-B interventions (frozen readout endpoint, dev)
- granite-2B four-shot, B15 (selected): clean G +6.51; D vs rotated **+2.33 [2.03, 2.62]** (36% of G).
- Mistral-7B zero-shot, B13 (selected): clean G +10.76; D vs rotated **+5.79 [5.08, 6.54]** (54% of G).
- Site selections: granite-8B zs B13, Mistral fs B13 (both "selected").
The learned-direction effect replicates across prompt formats and across models.

## 2026-12-18 00:50 · Zacks granite-2B (EXPLORATORY, parser-only spans, zero-shot frame, immediately preceding clause)
- Behaviour vs human CharacterNew (753 clauses with a predecessor, 225 positive): team AUROC .78 (bal .75), same .79 (bal .72), diff .71 (bal .54, Yes 90%), team with 3-clause context .75. Goal wording vs Goal: AUROC .47 (chance).
- Frozen synthetic readout at the clause end: AUROC .85 (all) / .82 (eligible) for CharacterNew, .68 for Goal. Correlation with the diff answer r = .30.
- Lexical/context baselines: named subject .78, sentence start .74, begins "Raymond" .66, capitalised name .59. The readout beats the best single baseline only modestly (.85 vs .78).
- Frozen B13 ablation vs 50 rotated controls (558 eligible, class-balanced margin): readout +0.063 [0.050, 0.074]; team +0.073; same +0.047; diff +0.015; goal −0.009. Consistent in every leave-one-story-out fold. The effect is real in sign but tiny next to synthetic (+1.28 on the gap scale).
- Analysis-script fixes: clean-only questions skipped in the ablation loop; projection ranges taken from 'diff' rows. Analysis code only, no data changed.

## 2026-12-18 01:20 · granite-2B behavioural intervention at B13 (bf16, dev; same forward passes as the readout)
- PRIMARY behavioural contrast (D vs rotated, averaged over the diff and same wordings): **+0.216 [0.153, 0.276]**. Leave-one-construction-out estimates range 0.197–0.235.
- Per wording, D vs rotated: diff +0.078 [0.039, 0.119] (G 0.27); same +0.354 [0.217, 0.477] (G 1.77); team +0.766 [0.663, 0.874] (G 1.78). Readout on the same runs +1.28 (identical to the readout-only run).
- Shuffled-label controls are weaker but non-zero: diff +0.035, same +0.26, team +0.50. Ablating the order direction moves the answers somewhat: diff +0.085, same −0.10, team +0.16.
- Steering is monotone on all wordings (team −0.49 … +0.95 for α −2 … +2).
- Control-question selectivity (learned − rotated drop in correct-answer margin): tense +0.003, tense_future +0.046, mentioned_absent −0.004, but **mentioned +0.11**. The edit at the subject token also slightly perturbs whether the other name counts as "mentioned", so the edit is not perfectly specific.
- Behavioural effects are 0.08–0.8 logits. The numerics audit puts per-story bf16 noise at SD ~0.1 (unbiased); with 72 pairs, noise SE is ≈0.01, well inside the CIs. FP32 replicate still running.
- Anchor sites (readout): Mistral zs B8 +1.12 [0.91, 1.35]; granite-2B fs B10 +0.49 [0.38, 0.63].

## 2026-12-18 01:20 · Zacks Mistral-7B (EXPLORATORY, parser-only)
- Behaviour vs CharacterNew (753): diff AUROC .85 (bal .63, Yes 81%), team .82, team_ctx3 .79, same .72 (Yes 4%). Goal .60.
- Frozen synthetic readout: AUROC .68 (all) / .66 (eligible). Weaker than granite-2B's .85 and below the named-subject baseline .78. The Mistral readout transfers less well to natural text.
- Frozen B13 ablation (558 eligible): readout margin +0.144 [0.112, 0.175]; diff +0.029, same +0.020, team +0.027; goal +0.006 (CI includes 0). Stable across leave-one-story-out. Post-ablation projection collapses to the train mean (−0.044) from a pre range of −1.00…1.09.

## 2026-12-18 01:20 · Identity analysis INVALID (v1), rerun
- Bug in `sx_identity.py`: for shift stories the comparison name was the prior subject itself (`other` = prior subject in shift stories), so prior-subject accuracy was 0 by construction. The v1 outputs are kept in identity/_invalid_v1 and excluded from the report. Fixed (alternative = the story's other name, with an assert) and resubmitted (7824128).

## 2026-12-18 01:55 · Readout interventions, remaining selected sites (dev)
- granite-8B zs B13: G +5.83; D vs rotated **+1.24 [1.06, 1.43]** (21%); shuffled +0.95; order ablation +0.01 [−0.06, 0.07]; order-residualised +1.25.
- Mistral fs B13: G +10.07; D vs rotated **+5.29 [4.62, 6.01]** (54%); shuffled +3.93; order +0.10; residualised +5.33.
- 5 of 6 conditions now have a positive learned-direction effect at the selected site. granite-8B fs (selected B13) is in progress.

## 2026-12-18 01:55 · Zacks granite-8B (EXPLORATORY, parser-only)
- Behaviour vs CharacterNew: diff AUROC .86 (bal .73, Yes 62%), team .83 (bal .75), same .76, team_ctx3 .78. Goal .61. Best behavioural model on natural text.
- Frozen readout AUROC .83 (all) / .80 (eligible); Goal .69; correlation with the diff answer .41.
- Frozen B13 ablation vs rotated: team +0.42 [0.35, 0.49], diff +0.23 [0.19, 0.28], same +0.08, readout +0.07; goal +0.004 [−0.007, 0.015]. Every leave-one-story-out fold is positive for the character questions. Selective for character over goal on the same clauses.

## 2026-12-18 01:55 · Scheduling decisions (time limits cannot be raised by users)
- Chains will not finish their B13 behavioural interventions within their 5 h limits, so these run as separate jobs: granite-8B zs bsite (7824493, researcher priority), Mistral zs bsite (7824495), and a resume of granite-2B fs bsite after the chain ends (7824497, afterany; checkpointed rows are reused).
- A watcher cancels the granite-8B zs / Mistral zs chain if it reaches the duplicate bsite step, so two processes never write the same output. Rows are de-duplicated on resume anyway.
- Lock: `sx_lock.py` writes `confirmation.lock.json` only when every prerequisite is met, otherwise `confirmation.lock.draft.json` with a missing list. A confirmation runner smoke-tested on a train pseudo-holdout is NOT implemented tonight: it needs new direction fitting on held-out train constructions, and I judged that too risky to write unreviewed before the sealed step. The lock therefore stays a draft. Sealed contents have not been opened.

## 2026-12-18 02:55 · Check-in: time-limit resumes, granite-8B zs anchor
- The FP32 granite-2B B13 behavioural rerun (7823142) runs ~3.0 min/story and will hit its 5 h limit at ~100/144 stories. It checkpoints per story, so I queued a resume (7825218, afterany) and moved its effects job onto the resume (7825219). The original effects job 7823143 (afterok on a job that will time out) was cancelled.
- The chains for Mistral fs (7821825), granite-8B fs (7821828) and granite-8B zs (7821827) will reach their 5 h limits before finishing their behavioural steps. Resume chains were queued afterany: 7825223 / 7825224 / 7825225. Completed steps are skipped by their done-markers, and sx_patch/sx_interv resume from partial files. The granite-8B zs resume reaches the bsite behavioural step only after asite. By then the separate bsite job 7824493 (ETA ~04:35) has written its done-marker, so the step is skipped rather than duplicated.
- granite-8B zs readout, anchor B10: D vs rotated +0.60 [0.42, 0.80]; A_learned 0.61 of clean G 5.83 (10%); order ablation 0.19; residualised 0.44; LEACE 0.53. This is smaller than at B13 (+1.24), the same pattern as granite-2B (B10 +0.43 vs B13 +1.28) and Mistral (B8 +1.12 vs B13 +5.79).

## 2026-12-18 03:40 · All six Study-B readout interventions complete; Mistral zs behavioural (asite B10)
- The watcher cancelled chain_mistral7b_zeroshot at 03:01, at its duplicate bsite behavioural step, after asite effects were written. The separate bsite job 7824495 continues.
- **granite-8B fs readout, B13 (selected):** D vs rotated **+2.35 [1.77, 2.97]**; A_learned 2.31 of clean G 8.50 (27%); order −0.05 [−0.12, 0.03]; residualised 2.46; LEACE 1.71; vs shuffled +1.81. All six conditions now have a positive learned-vs-rotated readout effect at the selected site, and the order direction is ≈0 everywhere it was run at B13–B15.
- **Mistral fs readout, anchor B8:** D +0.81 [0.63, 1.02] (8% of G 10.07). This is weaker than at the selected B13 (+5.29), the same pattern as in every model.
- **Mistral zs behavioural, behaviour-selected site B10 (PRIMARY behavioural model):** primary mean-of-wordings D vs rotated **+1.32 [1.03, 1.65]**, positive under every leave-one-construction-out fold (1.23–1.40).
  - By wording: diff +1.90 [1.30, 2.56] (49% of G 3.90); same +0.75 [0.40, 1.20]; team +3.30 [2.66, 4.02].
  - The same edits move the readout: +2.43 [2.09, 2.80].
  - Control selectivity (|Δr|, learned − rotated): diff 0.95, team 1.65, same 0.37; controls mentioned 0.10, mentioned_absent 0.07, tense −0.12, tense_future 0.27.
  - This is markedly more selective and larger than granite-2B zs (primary +0.22; diff learned−rotated 0.04 vs mentioned 0.11). tense_future (0.27) is the one control with a non-trivial movement.
- Lock builder rerun queued (CPU).

## 2026-12-18 04:35 · B13 behavioural interventions (Mistral zs, granite-8B zs); a duplicate run cancelled
- chain_mistral7b_fewshot4 timed out at 5 h as expected; resume chain 7825223 is running patch_behavior from its checkpoint (56/192). The duplicate-step watcher has exited (both watched chains ended).
- **granite-8B zs behaviour selection = B13**, the same block as the readout site. The chain had started `interv_behavior_asite` at B13, which is computationally identical to the completed bsite job 7824493. I cancelled the chain (7821827) and its resume (7825225). The partial asite output was moved to effects/_duplicate/ (kept, not used). For granite-8B zs the bsite run *is* the behaviour-selected-site run.
- **granite-8B zs behavioural, B13 (selected for both readout and behaviour):** primary D vs rotated **+0.64 [0.47, 0.79]**, positive in every leave-one-construction-out fold (0.60–0.71).
  - By wording: diff +0.69 (36% of G 1.91), same +0.59, team +0.78.
  - Readout on the same edits: +1.24.
  - Selectivity (learned − rotated |Δr|): targets diff 0.35, same 0.29, team 0.39; controls mentioned 0.05, mentioned_absent 0.00, tense −0.02, tense_future 0.00. This is the cleanest selectivity of any condition.
- **Mistral zs behavioural, B13 (readout site; exploratory relative to the behaviour-selected B10):** primary **+0.38 [0.26, 0.52]** (LOCO 0.34–0.42).
  - By wording: diff +0.42, same +0.35, team +0.80.
  - Readout on the same edits: +5.81.
  - Selectivity is weaker than at B10: diff 0.21 vs tense_future 0.22 and mentioned −0.16.
  - **Dissociation:** in Mistral the B13 edit removes ~54% of the readout gap but moves answers less than a third as much as the B10 edit (+1.32), which itself removes only part of the readout gap (+2.43 of 10.76). So the behaviour-relevant use of the direction in Mistral is concentrated earlier (B10) than where the frozen B24 readout is most sensitive (B13).
- Lock builder rerun queued.

## 2026-12-18 05:30 · Identity accessibility v2 complete; four-shot behaviour patching scheduling
- chain_granite8b_fewshot4 and chain_granite2b_fewshot4_r2 timed out as expected. Their resumes are running:
  - granite-2B fs bsite behaviour resume 7824497 is at 120/144.
  - granite-8B fs resume chain 7825224 is in patch_behavior at 16/192 with ~5 h remaining, so it cannot finish within its limit. A further checkpointed resume, chain_granite8b_fewshot4_r3 (7826567), is queued afterany.
  - Mistral fs resume chain 7825223 has patch_behavior at 104/192, ~50 min left.
- **Identity accessibility (sx_identity v2, train-only LOCO PCA64 + multinomial LR, 2-way accuracy among the story's two names, chance 0.5, n = 120 per condition).**
  - At the end of the prior clause (pos_prior_end), the prior subject is decodable in every model (max 0.82–0.93).
  - At the target subject token (pos_subject), the current name is decoded perfectly (1.00 from B0), as expected.
  - The key cell is the prior subject's identity *at the target subject token in shift stories*, where prior ≠ current. At B13 it is near chance in granite-2B zs/fs (0.49/0.42) and Mistral zs/fs (0.43/0.67), weak in granite-8B zs (0.61), and high only in granite-8B fs (0.87). No-shift values (0.84–0.93) are trivially high because prior = current there.
  - At the final token (pos_target_end), the prior subject is weakly decodable (max 0.57–0.68).
  - Reading: in most conditions the subject-position representation that carries the shift direction does not carry *which* character was previous in a linearly accessible form. This favours a same/different comparison signal over an explicit previous-subject register, consistent with the behavioural retrieval failure (models name the current subject when asked about the previous clause). granite-8B four-shot is the exception.
  - Exploratory. The v1 outputs (invalid) remain in identity/_invalid_v1/.

## 2026-12-18 06:45 · granite-2B fs behavioural (B15)
- **granite-2B fs behavioural, readout site B15 (behaviour route "weak", so no behaviour-selected site):** primary D vs rotated **+0.03 [−0.01, 0.07]**, a null result.
  - By wording: diff −0.06, same +0.11, team −0.06. Control selectivity is flat (|learned − rotated| ≤ 0.07 everywhere).
  - The same edits move the readout by +2.33 [2.04, 2.60] (36% of its G).
  - Interpretation: this condition's clean behavioural G is itself ≈0 (diff −0.07, same +0.19, team +0.24, all CIs spanning 0). There is no behaviour for the edit to remove, so this is uninformative about use rather than evidence against it. It is still a clear readout-without-behaviour case: the frozen readout tracks shift, and the direction is causally upstream of it, while the model's answers do not.
- The FP32 resume runs faster on its node (108/144 at 06:44) and should finish ~07:15. Mistral fs patch_behavior is at 168/192 (~20 min), then selection and its asite intervention (will run past 08:00).

## 2026-12-18 07:25 · Mistral fs behaviour selection; morning status
- **Mistral fs behaviour site selected = B10**, the same as Mistral zs. The asite behavioural intervention (Mistral fs, B10) started in resume chain 7825223 at ~07:15 and will finish after 08:00.
- The FP32 granite-2B zs B13 behavioural resume is at 120/144 (~3 min/story), so the end is ~08:30 and effects job 7825219 follows. FP32 vs bf16 is therefore *pending* in the morning report.
- granite-8B fs patch_behavior is at 88/192 (~3 h left), continued by r3 7826567. Its behaviour selection, and hence the lock, will not be available until ~11:00 at the earliest.
- Lock builder rerun queued. Expected remaining blockers: the granite-8B fs behaviour selection and the confirmation runner smoke test (not implemented, deliberately).

## 2026-12-18 08:35 · FP32 replicates the granite-2B zs behavioural effect
- Effects job 7825219 failed: the unquoted path, which contains a space, was split into two arguments (my error in the 02:55 resubmission). The interventions were unaffected. It was rerun as 7827939 with a quoted path; the failed log is kept.
- **granite-2B zs B13 behavioural, FP32 (edits_meta dtype fp32) vs bf16:** primary D vs rotated **+0.222 [0.160, 0.276]** vs +0.216 [0.153, 0.276]. LOCO 0.207–0.242 vs 0.197–0.235.
  - By wording: diff +0.090 vs +0.078; same +0.354 vs +0.354; team +0.765 vs +0.766.
  - Readout: +1.281 vs +1.282.
  - Selectivity: essentially identical (mentioned control +0.12 vs +0.11).
  - Conclusion: the small granite-2B behavioural effect is not a bf16 artefact. The numerical-noise caveat on it is resolved. Its imperfect specificity (mentioned control ≈ diff) is a real property of the edit, not noise.
- Mistral fs asite (B10) behavioural intervention runs ~44 min / 12 stories (~9 h total). It is in chain r2 7825223 (ends 09:20), followed by resume chains r3 7827955 and r4 7827956 (afterany, checkpointed).
