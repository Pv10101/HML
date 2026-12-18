# Laptop interpretability pilot: character shifts in Gemma 3 270M-IT

This pilot follows the plan: one model, one shift type, and 48 matched pairs. It covers a behavior check with an activation cache, then a probe and PCA, then one SAE, then the optional crosscoder. Everything ran on CPU (32 GB RAM, Intel Arc iGPU, which was not used).

## Setup

* **Model:** `unsloth/gemma-3-270m-it`. Its `model.safetensors` is byte-identical (same SHA-256) to the gated `google/gemma-3-270m-it`; no HF login was needed. Gemma terms of use apply.
* **Dictionaries:** Gemma Scope 2 (`google/gemma-scope-2-270m-it`, CC-BY-4.0).
  * SAE: `resid_post/layer_12_width_16k_l0_medium` (84 MB).
  * Crosscoder: `crosscoder/layer_5_9_12_15_width_65k_l0_medium` (801 MiB).
* **Hook point:** the output of decoder layer *L*, which is `hidden_states[L+1]` and what Gemma Scope calls `model.layers.L.output`. I verified it on plain prose (`check_sae_fit.py`). The SAE's relative reconstruction error is 2.6% (cosine 0.987, L0 about 55). The crosscoder's error is 1–5% per layer (L0 49).
* **Environment:** `interp/.venv` (Python 3.11, created with uv). Run with `.venv\Scripts\python.exe <script>`. `download_assets.py` fetches the model and SAE.

## Stimuli (`stimuli.py` → `outputs/stimuli.csv`)

There are 8 constructions with 6 pairs each. Splits are by construction, and each split uses its own pool of names:

| Split | Construction | Prior clause (shift version) | Target clause |
|---|---|---|---|
| train | C1 | Maya stood with Lily by Lily's locker. | Lily checked the time. |
| train | C2 | S talked to N about T's X. | T smiled. |
| train | C3 | At recess, S waited for N near T's X. | T … |
| train | C4 | S gave N a X from T's bag. | T … |
| dev | C5 (passive) | S was greeted by N outside T's X. | T … |
| dev | C6 (**mention-order flip**) | Together with N, S walked home after T's X. | Later, T … |
| test | C7 (passive, fronted target) | S was sent a letter by N about T's X. | The next day, T … |
| test | C8 (**mention-order flip**) | Next to N, S worked on T's X. | T … |

The design has these properties:

* The target clause is identical within each pair.
* The target subject T is the most recently mentioned person in both conditions.
* The two prior clauses are the same words with the two names swapped.
* All names are single tokens and the token positions align, which the script checks.

**Design fix.** At first every construction had the prior-clause subject mentioned first. That made "who was mentioned first" (and the distance between mentions of T) indistinguishable from "subject". C6 and C8 put the non-subject first, so a first-mention detector gets them exactly backwards.

The test split (C7, C8) is held out. Every choice is made on train and dev only. The only test result reported is the crosscoder's, evaluated once after its latent was frozen.

## Pipeline

| Script | Plan step | Outputs |
|---|---|---|
| `stimuli.py` | Build the matched pairs | `stimuli.csv` |
| `step1_behavior_and_cache.py [zeroshot\|fewshot]` | Behavior check with both wordings, plus a cache of layers 5/9/12/15 at the target-subject token and at the final token | `behavior_rows_*.csv`, `behavior_pairs_*.csv`, `acts_*.npy`, `prompt_choice.json` |
| `step2_probe_pca.py` | Probe (C chosen by leave-one-construction-out CV on train), mean-difference direction, PCA-4. Layer chosen on dev. | `probe_pca_dev.csv`, `frozen_choices.json` |
| `step3_sae.py` | SAE sanity checks, 3-feature shortlist on train, 1 feature picked on dev, token inspection | `sae_shortlist.csv`, `sae_token_acts_trdev.csv`, `frozen_choices.json` |
| `step4_crosscoder.py` | Optional crosscoder: shortlist on train, pick on dev, one-shot test | `crosscoder_results.json`, `frozen_choices.json` |
| `step4b_crosscoder_latent.py` | Token inspection of the frozen latent and a layer-5 intervention | `crosscoder_latent_token_acts.csv`, `crosscoder_latent_patching.csv` |

`common.py` holds shared helpers and records runtime and peak RAM in `outputs/costs.json`.

The metric throughout is pair accuracy: the number of pairs in which the shift member scores above its matched no-shift member. Train has 24 pairs and dev has 12, so one dev pair is 8.3 points.

## Results (train and dev only)

### 1. Behavior: fails the dev gate

| Prompt | Dev (combined over both wordings) | Median gap |
|---|---|---|
| Zero-shot (kept) | 7/12 | +0.002 nats |
| 4-shot (train frames only) | 7/12 | +0.013 nats |

The model answers "Yes" to both questions with about 99% probability in the zero-shot prompt, whatever the story. The few-shot prompt flips it to "No" about 99% of the time. Before the design fix, the few-shot prompt seemed to work under wording A (10/12). It did not reverse under wording B (2/12), so it was a response bias rather than task performance. The reversed wording did its job. The zero-shot prompt was kept because it also leaves the subject-token state independent of the later question. Rationale: `outputs/prompt_choice.json`.

### 2. Scorecard (dev pair accuracy)

| Method | Dev | Dev C5 / C6 (flip) | Runtime | Peak RAM |
|---|---|---|---|---|
| **Probe, layer 9** (frozen) | 12/12 | 6/6 · 6/6 | 1.3 s (all probes) | 0.3 GB |
| Mean-difference direction, layer 9 | 12/12 | 6/6 · 6/6 | ″ | ″ |
| PCA-4 probe, layer 9 | 12/12 | 6/6 · 6/6 | ″ | ″ |
| Probe, layers 5 / 12 / 15 | 12/12 each | 6/6 · 6/6 | ″ | ″ |
| PCA-4 probe, layer 12 | 8/12 | 5/6 · **3/6** | ″ | ″ |
| SAE L12 f41 (frozen) | 7/12 (5 ties) | 4/6 · 3/6 | 12 s | 0.35 GB |
| SAE L12 f604 (shortlisted) | 6/12 (6 ties) | 6/6 · 0/6 | | |
| SAE L12 f1567 (shortlisted) | 6/12 | 6/6 · **0/6** | | |
| **Crosscoder latent 249** (frozen) | 12/12 | 6/6 · 6/6 | 60 s | 2.6 GB |
| Behavior (answer score) | 7/12 | 2/6 · 5/6 | 24 s (with caching) | 1.75 GB |

At the final token (after the question), the probes are weaker and less stable: 7–12/12 on dev depending on layer, and below the subject-token probes. Full per-layer numbers are in `outputs/probe_pca_dev.csv`.

### 3. What the representations show

* **Shift information is linearly readable at the subject token before the question appears, at every cached layer.** It transfers from the train constructions to the unseen dev constructions and names, including the mention-order flip C6. So it is not just a first-mention or mention-distance detector.
* **The plain mean-difference direction does as well as the regularized probe** on dev, which makes it the cheap baseline the plan hoped for.
* **PCA:** at layer 9, four PCs (72% of variance) are as good as the full probe. At layer 12 they explain only 47% and drop to 3/6 on the flip construction C6, which suggests the leading PCs there pick up mention order. A plot of the top PCs at layer 12 could be misleading.
* **The layer-12 SAE misses most of the signal.** Its reconstruction keeps only about 30% of the paired shift signal. Dev pairs drop from 12/12 to 9/12 when scored on the reconstruction, while the SAE's error term still scores 12/12. None of the shortlisted features transfers:
  * f604 is silent when the subject name isn't sentence-initial.
  * f1567 is a **first-mention** detector; it gets all of C6 wrong.
  * f41 is mostly a feature for fronted adverbials ("At", "Together").

### 4. Crosscoder (optional step)

The shortlist (`outputs/crosscoder_results.json`) has three latents that all score 23–24/24 on train:

| Latent | Encoder layer | Dev | Decoder norm by layer 5 / 9 / 12 / 15 |
|---|---|---|---|
| 16552 | 9 | 8/12 | 0.00 / 0.71 / 0.39 / 0.37 |
| **249** (frozen) | 5 | **12/12** | 0.77 / 0.30 / 0.15 / 0.15 |
| 17232 | 9 | 10/12 (2 ties) | 0.00 / 0.40 / 0.37 / 0.38 |

* **Latent 249 is the only dictionary unit that transfers.** On the held-out test split it scores **11/12** (C7 6/6, C8 5/6), so it survives the mention-order flip.
* **It is a continuing-subject detector.** It fires almost only on the target-subject token: mean activation 188 (98% of stories active) when the subject continues, versus 74 (48% active) after a shift. It is essentially silent on other tokens, including repeated names. The target name is repeated in both conditions, so it is not a repeated-name detector.
* **Intervention at layer 5** (all 48 pairs, 96 runs, median fraction of the way the readout moved toward the donor):

| Intervention | Answer score | Layer-15 subject-token readout | Layer-15 final-token readout |
|---|---|---|---|
| Whole layer-5 activation | 0.24* | 0.78 | **0.58** |
| Crosscoder latent 249 only | 0.007 | 0.013 (71% of pairs in predicted direction) | 0.027 (96% in predicted direction) |

\* It moves toward the donor's answer, but the donor's answer contains no shift information, so this is not a shift effect.

  Latent 249 pushes downstream readouts in the predicted direction consistently, but only 1–3% of the way. It is a good *detector*, but on its own it is not a sufficient causal handle. Patching the whole layer-5 activation moves the final-token readout 58% of the way, so shift-relevant information is still near the subject position at layer 5.

### 5. Transfer to real text: Zacks et al. (2009) clauses (`step3b_sae_zacks.py`)

Nothing is re-selected. The frozen synthetic choices are scored against the human `CharacterNew` label on all 757 clauses (stories A–D, prevalence 0.30).

* **Prompt:** each clause appears with its previous 3 clauses in the same zero-shot prompt.
* **Read site:** the last token of the clause's first word.
* **SAE fit:** relMSE 2.2%, L0 about 41.

Outputs are `zacks_sae_scores.csv` and `zacks_sae_transfer.csv`. The figure `outputs/zacks_transfer.png` is made by `plot_zacks_transfer.py`. "Within-strata" means AUC inside groups defined by whether the clause starts with "Raymond" and whether it starts a sentence, which removes those two cues.

| Score (higher = shift) | AUC [95% CI] | AP | Within-strata AUC: non-Raymond sentence starts (n=338) / Raymond sentence starts (n=94) |
|---|---|---|---|
| **Mean-diff direction, layer 9** | **0.75** [0.71, 0.80] | **0.63** | 0.69 / 0.76 |
| Mean-diff, L12 on x | 0.37 | 0.24 | 0.55 / 0.76 |
| Mean-diff, L12 on SAE error x − x̂ | 0.58 | 0.44 | 0.73 / 0.68 |
| SAE f41 (frozen) | 0.60 | 0.37 | 0.57 / 0.44 |
| SAE f604 / f1567 (shortlist) | 0.27 / 0.35 (inverted) | 0.22 / 0.24 | ≤0.49 |
| SAE f7217 (control) | 0.53 | 0.34 | about 0.5 |
| Baseline: starts a sentence | 0.74 | 0.46 | — |
| Baseline: begins with "Raymond" | 0.66 | 0.48 | — |

* **The frozen SAE feature does not transfer.** f41's pooled AUC of 0.60 is below the trivial sentence-start baseline, and it is at chance within strata. f604 and f1567 come out reliably *inverted*, which fits f1567 being a first-mention detector.
* **The layer-9 mean-difference direction does transfer.** It beats both surface baselines on AP (0.63 vs 0.46–0.48) and keeps an AUC of 0.69–0.76 within the strata.
* **At layer 12, the signal is again mostly in the SAE error term, not in x̂.** That repeats the synthetic finding.
* **Caveat:** for mid-sentence clauses the first word is often a connective ("and", "carrying") rather than a subject. The cleanest comparisons are therefore the sentence-start strata.

## Verdict so far

* This is the plan's branch "probe works, no single SAE feature does → investigate a distributed representation". The shift signal is linearly readable and transfers across constructions, but it is not axis-aligned with any layer-12 SAE latent, and most of it lives in the SAE's error term.
* The plan's case for scaling is agreement across experiments: a feature transfers, its errors make linguistic sense, and changing it shifts the answer. That is **only partly met**. Crosscoder latent 249 transfers (11/12 test) and its activation pattern makes linguistic sense. But changing it barely moves downstream state, and the 270M model has no behavioral signal to move.
* Suggested next steps:
  1. Evaluate the frozen layer-9 probe and mean-difference direction once on the held-out test split.
  2. Test the same direction and latent 249 on real Zacks clauses (CharacterNew labels).
  3. Move to a model that shows a behavioral signal (the plan's 4B).
  4. Try a wider SAE (65k/262k) to see whether the "error-term" signal gets a latent.

## Caveats

* Dev has 12 pairs, so 10/12 versus 9/12 is inconclusive. The per-construction breakdowns matter more than the totals.
* The stimuli are templated and short. The mention-order flips rule out two confounds but not every surface cue.
* `step3_sae.py` was re-run after an inspection-only bug fix. The selected feature did not change.
* The crosscoder (optional step) was run after the probe test split had been unlocked in an earlier run of the pipeline. Its selection used only train and dev, but it was not part of the original freeze.
* The crosscoder-latent patching run took 56 minutes (the figure in `costs.json`). A later re-run of `step4b_crosscoder_latent.py` gave identical results in about 2 minutes, which confirms that the original slowdown was CPU contention rather than a property of the method.
