# Character shifts in Llama · coding agent instructions

**Assignment** — Continue the existing project on the larger compute machine. Implement missing pieces, run the experiments, verify the outputs and write the findings. Use these instructions directly. The companion `score_shift_screen.py` handles only the two primary development questions. The rest of the pipeline belongs in the project.

## 1. What to establish

**Primary question.** Does changing an internal direction associated with a character shift selectively change Llama’s judgments about whether the subject changed?

**Parallel question.** Where does information predictive of a character shift become available, and which earlier activations causally affect a frozen downstream readout? Run this study even when the model answers poorly. A successful readout experiment can stand on its own.

A shift means the grammatical subjects of adjacent clauses refer to different characters. Treat actor identity, mention order, syntax, recency and response preparation as alternative explanations. Distinguishing a stored relationship from a later comparison of two identities is an optional follow-up. Leave the timing of that computation open unless a separate experiment distinguishes them. Human event segmentation is outside the scope of these labels.

### Start here

1. Locate the project containing `causal/build_stimuli.py`, `behavior_screen.py`, `probe_check.py`, `causal_utils.py`, `phase1_patching.py`, `data/` and `results/`. Read the project instructions, current design, prompt definitions and relevant code. Locate the team’s original CharacterNew prompt, context builder and Zacks data if available. Resolve paths on the new machine. Do not depend on the old Windows paths. Run locally on the designated compute machine. Keep outputs private to the project. No external publication, credential export or paid services are part of the assignment.
2. Preserve existing scripts, local edits, results, in-flight jobs and the original splits. Extend the existing implementation. Create versioned outputs under `causal/results/<run_id>/` and record every change. Keep credentials, weight files and raw corpora out of version control.
3. Before reading any new scores, persist `protocol.yaml` with the choices below. Log what was already known, including the past 1B results. Use seed 1729 for stimulus and model-run ordering, 1730 for controls and 1731 for resampling. Save exact model and tokenizer revisions, prompt strings, code revision and diff hash, data hashes, hardware, library versions, dtype, backend and command lines. Each revision of a decision gets a new run ID and rationale.
4. Check for a complete 1B few-shot artifact. At the last report, 1,288 of 1,920 prompt evaluations had finished. This is a historical checkpoint. Inspect completion records, expected IDs and checksums. Reuse compatible finished rows, resume missing work without racing any live writer, or reproduce the condition in a new directory if the outputs were never transferred. Start 3B and 8B independently.
5. Implement and run all applicable branches below. A negative result closes only the claim it addresses. Keep failed conditions in the final table. If a model or dataset is unavailable, record the exact blocker and continue the independent work. Never invent scores, infer completion from elapsed time or unlock confirmation data for debugging.

### Starting evidence supplied by the researcher

| Item | Reported observation | Consequence |
|---|---|---|
| Stimuli | Train 10 constructions / 120 pairs, dev 6 / 72, sealed 6 families / 72. Each pair has two stories. | Preserve the existing corpus. Audit only train and dev during development. |
| 1B zero-shot | Pair accuracies .56 and .58, balanced accuracies .51 and .53, gaps near 0, high answer mass. Mention and tense accuracy .90 and .93. | Treat as weak behavior pending a scoring audit. No evidence yet of reliable explicit judgments. |
| 1B internal scores | At the subject, reported pair accuracy .75 at “layer 0”, .96 at 1 and 1.00 at 2–5. At clause end it reaches 1.00 at 3–5. | Reproduce the indexing and scores. A high paired ranking alone leaves open how the model answers. |
| Overlap | Shift and order directions reportedly have cosine near −.95 at “layer 0” and often −.45 to −.55 later. | Test unique and shared contributions directly. |
| 3B and 8B | The prior local 3B attempt ran out of memory. Prior 8B results concern natural-text prompts. | Neither establishes synthetic task performance. Run both scales now. |
| Patching | A cached implementation exists but had not been smoke-tested. | Verify against full recomputation before collecting effects. |

## 2. Freeze the data and verify the implementation

### Stimuli and prompts

- Preserve the 2×2 crossing of shift status and whether the target name appeared first. Check counts **within construction** and within each split using the generator’s metadata. Confirm exactly one shift and one same-subject story per pair, split-disjoint name pools and no duplicate templates across development and confirmation. For sealed data rely on existing manifests or a blind validator returning pass/fail only.
- Review every distinct train/dev wording in all four cells. Flag unnatural fronting, unclear grammatical subjects, accidental pronoun ambiguity, punctuation cues and cases where “same subject” could mean “same topic.” Save a review table. Version any correction, rerun affected baselines and keep original results. Leave sealed wording untouched.
- Recheck actual chat-rendered token offsets for each tokenizer, including leading spaces, quotation marks and possessives. Check lengths and every token difference against the allowed entity spans. For multi-token subjects use the last subtoken of the annotated span and record it. Do not silently skip misaligned items. Report coverage. Use the first distinguishing position and the whole span as separate exploratory checks if needed.
- Pin the existing chat date, system message, separators and answer cue. Hash input IDs through the target clause. Require identical prefixes across questions for a given story and prompt condition. For few-shot, retain the same four training demonstrations, one per factorial cell, with both subject answers per example. Identify demonstration rows. Exclude an example and its pair from fitting and training diagnostics when its own solution appears in context. Report the effective training size. Keep demonstration order fixed within a run.
- In the current templates the target is always the most recently mentioned name. The prior clause may predict the label before the target appears. Add a pre-target probe and a separate train/dev challenge with identical prior clauses followed by either possible subject. Cross prior order and which name was last, balancing shift status. Fit on the original training manipulation and score this challenge without refitting. Keep it separate from the original benchmark. This control can expose a shortcut without enlarging the core research claim.

### Mandatory numerical checks

1. Distinguish raw token embedding `E`, residual after decoder block `B1…BL`, and final normalized state. Save the mapping to hook names and old array indexes. If token ID and position match, a raw Llama token embedding must match across the two stories. Strict pair scoring should then produce ties. A .75 score would need investigation. If the old “layer 0” means the first contextual block, relabel it. If raw embeddings differ, resolve indexing, alignment, dtype or leakage before interpreting those activations.
2. Verify that scores use the final non-padding **prompt** position that predicts the first answer token. Never feed the correct answer when measuring that decision. Inspect tokenization of complete prompt-plus-answer strings. Use the actual context-dependent Yes and No IDs. If either string requires multiple tokens, use teacher-forced answer sequence log probabilities, report the variant and re-evaluate the gate’s assumptions separately.
3. Recompute log-softmax and answer mass over the full vocabulary in FP32 or higher. Check that log P(Yes) − log P(No) equals the raw logit difference for single tokens. Confirm the stored quantity is not sigmoid probability or a difference of probabilities. Print unrounded quantiles, saturation, per-class predictions and paired gaps. Reconcile historical metrics before reusing them. Audit low-precision rounding by replaying near-ties in higher precision.
4. Run in evaluation mode. Test at least two training pairs from each construction, both wordings and directions, batch size one and batched, zero-shot and few-shot. Compare optimized patching with a simple full forward pass at early, middle and late blocks. Recompute every downstream cache entry affected by the edit. Compare logits and readouts, including a nonzero change. Do not reuse cached keys or values that bypass the intervention.
5. Require self-patches and zero-strength steering to leave outputs unchanged within numerical tolerance. Replacing the complete residual at the final prompt position after the last block must reproduce donor logits. Patching only a future position cannot change an earlier readout. Changing only a nonfinal story token after the last block cannot change the final prompt score. Save baseline discrepancies and tolerances. Use the full recomputation implementation if the optimized one disagrees. No reported effect may depend on errors of comparable size.

## 3. Run the behavioral screen on all model sizes

Use `meta-llama/Llama-3.2-1B-Instruct`, `meta-llama/Llama-3.2-3B-Instruct` and `meta-llama/Llama-3.1-8B-Instruct`. Use the larger machine for full sweeps and control runs. Use unquantized reference weights, BF16 where supported and higher precision for reductions and numerical audits. Keep model, prompt and precision conditions separate. Cache compatible activations by hash. Never transfer learned vectors directly between models.

Run zero-shot and the existing four-shot setup for every model. Use the exact existing “different subject?” and “same subject?” prompts as co-primary wordings. Run the team’s CharacterNew question separately, plus the existing mention and tense controls. Preserve the approved wording in the baseline. Check that control answers include both classes. If all 192 train/dev pairs are present, five questions × two stories × 192 pairs gives 1,920 screen rows per model and prompt setup before any documented demo exclusions. The primary dev export always has 288 rows.

**Priority.** Llama-3.1-8B-Instruct is the prespecified main model for behavior. Within a model prefer zero-shot if it passes, then four-shot. Report both. If 8B fails, retain its result and use an eligible 3B or 1B as a separately named behavioral case study, in that order. Run downstream readout experiments for all three, starting with the existing 1B zero-shot condition. Compare prompt effects within model. A newly prompted 8B analysis alone cannot confirm a 1B finding.

### Scores and routing

For wording q, let `r = logit(Yes) − logit(No)`. Set `s = r` for “different” and `s = −r` for “same.” On pair i, `Gᵢq = s(shift) − s(no_shift)`. Positive values support the expected ordering. Count absolute differences ≤ 0.000001 as ties and as misses for strict accuracy. Report ties. Keep wrong answers and near-ties in effect estimates.

Export one UTF-8 CSV per model and prompt configuration with the following headers.

~~~text
run_id,model,prompt_id,split,construction,pair_id,condition,question,logit_yes,logit_no,yesno_mass
~~~

Use `dev`, `shift` or `no_shift`, and `different` or `same`. Use full-precision logits in nats and the unconditional combined probability of the two tokens. The pair ID must be stable across both conditions and wordings within a construction. Adapt the repository output to this contract. The helper rejects mixed or incomplete screens. If the helper is unavailable, implement the following rules exactly.

~~~bash
python score_shift_screen.py dev_primary.csv > dev_gate.json
~~~

These are **proposed operational defaults** chosen after the historical 1B pilot. They determine which analyses to run. Use the held-out paired estimates for inference. Record them before inspecting new outcomes. All per-wording criteria must pass separately under each wording.

| Requirement | Reliable behavior | Graded sensitivity |
|---|---:|---:|
| Strict pairs correct per wording | ≥60/72 | ≥48/72 |
| Balanced accuracy per wording | ≥.75 | Report |
| Recall for each class per wording | ≥.70 | Report |
| Median Yes/No mass per wording | ≥.80 | ≥.50 |
| Mean G per wording in nats | ≥.20 | ≥.05 |
| Constructions with positive mean G per wording | ≥5/6 | ≥4/6 |
| Stories with opposite raw answers on reversal | ≥.80 | Report |
| Stories correct on both wordings | ≥.65 | Report |

- **behavior** — Run the full behavioral intervention study. Report individual accuracy and both classes, alongside continuous effects.
- **graded** — The scores respond to the manipulation but at least one reliable-behavior criterion failed. Estimate changes in signed gap as exploratory evidence. Continue the internal study. Avoid claims of reliable task performance.
- **format_check** — One median mass is below .50. Inspect formatted prompts and top next tokens. Fix verified scoring bugs, retaining the failed run. If another string format is genuinely needed, log a separate exploratory condition.
- **weak** — Prioritize the internal readout and the diagnostic alternatives below. Retain a fixed behavioral comparison at the primary internal site, including its uncertainty. Never divide by a near-zero baseline or interpret a small effect as proof of non-use.

If a run is incomplete, classify it as pending. The scorer has no pending route and rejects partial exports. Assign routes only to complete screens and list pending work separately. Evaluate sensitivity to modest threshold changes descriptively without changing the recorded route.

## 4. Run two parallel intervention studies

### Reproduce the representation results first

Run the existing probe check at every available site and block for every model and prompt. Recompute train-fitted mean differences, strict pair accuracy, ties, single-story AUROC and a train-threshold balanced accuracy. Include the last pre-target token, target name and target clause end. Save a per-layer curve stratified by construction, shift × mention order and manipulation. For strata without opposite-label pairs, use the individual scores and matched frame contrasts instead of inventing pairs. Check that identical pre-question activations are scored once. A strong pre-target result motivates checking what the prompt already reveals about the upcoming subject.

Use Study A for the model’s actual decisions and Study B for the frozen readout. Route them independently. A technical failure of one endpoint must not block a valid result on the other.

### Study A · Behavioral effects

For each eligible model and prompt, the primary effect is the decrease in the paired signed gap after **mean ablation**, compared with the decrease under a size-matched random edit. Estimate it under each wording and report the predeclared equal-weight mean across wordings. Whole-state patching, directional patching, steering, accuracy changes and other question types are supporting outcomes. Record the raw Yes-minus-No effects as well. A push toward “shift” should increase the raw Yes preference under “different” and decrease it under “same.”

Run the whole-state sweep using `phase1_patching.py` after verification. Patch shift into no-shift and the reverse at every block. Align earlier subject, other character, last prior mention, target subject, target verb, clause end, question cue and last prompt position. Add missing hooks. Collapse duplicate token indices in summaries while preserving role metadata. Keep the final full-state check separate. Among late positions, distinguish a location that merely changes the next answer from a location that affects several questions selectively.

### Study B · Downstream information flow

**Fix this endpoint now.** For a model with L decoder blocks, read the last token of the target clause, before any question or chat delimiter, after block `ceil(0.75 × L)`, counting blocks from one. This gives B12 for 16 blocks, B21 for 28 and B24 for 32. Confirm depths from configuration. Derive the token from clause offsets, including final punctuation when present. Do not substitute the last prompt token.

1. Fit a separate L2 logistic regression to the individual unedited **training** stories at that endpoint, predicting shift. Use one record per unique prefix, train-only feature centering and scaling, class-balanced weights and C in {0.01, 0.1, 1, 10}. Choose C by leave-one-training-construction-out mean log loss, preferring smaller C on ties. Fit once on eligible training data. Serialize preprocessing, coefficients, orientation, train IDs and endpoint. Use the frozen decision function in log-odds units for every intervention. Do not turn a probe probability into a model output.
2. Audit the endpoint on dev. Record story-level AUROC and balanced accuracy, strict pair accuracy, margins and per-construction results. For a usable primary readout require pair accuracy ≥60/72, story AUROC ≥.75 and positive mean gap in at least 5/6 constructions. If the primary fails, retain the failure. Evaluate preset alternatives at the clause end after `ceil(0.50 × L)` and BL in that order. Take the first eligible alternative as exploratory. If none pass, limit B to representation diagnostics. Continue A if behavior qualifies.
3. Patch **earlier blocks and strictly earlier positions** than the readout, starting with the target subject and earlier names. At the endpoint compare the frozen score before and after the edit. Do not patch the endpoint itself, refit the probe on patched data, patch a future token, or treat the two wordings as independent readings of one identical prefix. A projection removed and measured on the same vector is a mechanical check only.
4. Cross-check with a separately fitted mean-difference readout, and, where feasible, train the logistic readout and intervention direction on disjoint construction halves and swap halves. In each check freeze the downstream decoder before intervention. Report whether the effect replicates across readouts. A readout that succeeds only pairwise merits a separate paired-ranking analysis.
5. When Study A is available, run both endpoints after the same upstream edit in the same configuration. Report the two effects side by side in their own units. Never pool model logits with probe log odds. Compare 1B zero-shot and four-shot using their own fitted readouts, then optionally test cross-prompt transfer with frozen weights and training-only preprocessing.

**Interpretation.** A positive result in B establishes that a specified earlier intervention changes later, decodable information. An answer effect in A establishes sensitivity of the model’s output to that edit. Neither result alone locates the first computation of continuity. The question can retrieve either a precomputed relationship or information used for a later comparison.

### Select the intervention sites reproducibly

Use train for discovery, dev for selection and the sealed set once for evaluation. Localize only within the model and prompt under test. For every eligible endpoint report full train/dev maps, including null and negative effects. Use the unedited training readout for B. When ranking training sites for B, obtain out-of-fold scores by fitting a fresh copy on the other nine training constructions with inner grouped tuning. For dev and later analyses always use the single frozen training readout.

- Predefine a common anchor at the target subject after `ceil(0.25 × L)` blocks. Evaluate it even if whole-state patching is weak. An anchor’s negative result remains in the record.
- For each endpoint rank all eligible **target-subject** blocks on train by average signed whole-state patch effect, breaking ties toward earlier blocks. Keep the top three plus the anchor. A site must precede the readout. Use dev to choose one primary block by largest mean whole-state effect among candidates with positive effects in both donor directions and at least 4/6 constructions. For behavior also require positive means under both wordings. Otherwise use the anchor, mark localization inconclusive and avoid claiming a preferred layer. Freeze the site before evaluating directional effects there.
- When A and B coexist, also use the B-selected site for a linked comparison on A. When A is weak and B has no eligible endpoint, use the fixed anchor only as a behavioral diagnostic. Mark this comparison secondary. If the effect is concentrated elsewhere, record the strongest eligible non-subject site as an exploratory alternative. If several small effects occur, compare a prespecified joint edit at subject and verb with the two single edits, matched for total perturbation. Avoid summing recovery fractions across layers.
- For eligible A runs, include a secondary sweep at question positions. Align them by function and fit a separate direction at each site. Balance both question polarities and test cross-wording transfer. Treat prompt-end findings as possible answer preparation. Leave claims about reading-time comparison exploratory.

## 5. Interventions and controls

Fit each direction on train in the same model, prompt condition, block, hook and token role as the edit. Compute `u` as the unit vector along the average of the within-pair differences `h_shift − h_no_shift`, with equal construction weights. Let `μ` be the pooled training mean and `σ` the training standard deviation of the scalar projection. Check for degenerate norms. Fit on one prefix per story before the question. For a donor vector `g` and recipient `h`, run the following.

| Intervention | Replacement vector | What to examine |
|---|---|---|
| Whole-state patch | `g` | Can this site transmit a condition difference? |
| Direction patch | `h + u · [uᵀ(g − h)]` | Can the donor’s natural projection shift the result? |
| Mean ablation | `h − u · [uᵀ(h − μ)]` | Does removing this variation reduce the gap? |
| Steering | `h + α σ u` with α = −2, −1, −0.5, 0, 0.5, 1, 2 | Is there a signed response within the observed projection range? |
| LEACE | Fit a train-only affine eraser with a documented covariance estimator and numerical tolerance. | Does the result survive a different removal method? |

Report the actual edit norm, projection before/after, residual norm, answer mass, donor and recipient IDs, site and outcome for every edit. Flag points outside the central training range. Keep null results for steering and ablation separate. A successful large steering edit alone establishes manipulability.

**Controls required at primary sites**

- Run 200 independent random unit directions per model and site using saved seeds. First use the same operator on each random direction. Separately rotate the learned change into a random direction, preserving its signed scalar and per-example norm. Reuse each random direction across matched stories and wordings. For multi-position edits match the joint norm. The size-matched control is the primary comparator.
- Fit 200 shuffled-label directions with random within-pair label swaps on training data. Preserve pair structure, duplicate prompt views and construction grouping. Retain the full control distribution, not just the best or worst draw.
- Fit mention-order directions using within-shift, construction-balanced contrasts. Fit role or identity controls only when their labels vary independently enough to be evaluated. Report cosine, held-out ordering and story-level performance. Test the shift direction after projecting out the train-fitted order subspace and normalizing it. If almost no norm remains, report that instability and analyze the shared subspace separately. Repeat with order-matched examples. A near-chance shift score from an order probe does not exclude overlap.
- Include same-label donors with the same target and prior subject but changed distractors, then same-label donors with changed identities as a separate diagnostic. Changing both names can disrupt identity binding. Do not force this control to have a zero effect.
- Ask the original mention and tense questions using the same story edit. Include balanced previous-subject and current-subject identity questions for a small diagnostic if labels can be derived reliably. For these controls measure changes in correct-answer margin, accuracy, absolute logit movement and answer mass. A failed control task cannot demonstrate preservation. A large effect on matched controls weakens selectivity.
- Verify erasure by fitting a **new diagnostic** probe on edited training states, scoring held-out edited states and tracking re-emergence at later layers. Keep it separate from the frozen downstream endpoint. Residual decodability limits claims of full removal. It need not terminate a behavioral experiment.

### Measure paired effects

For either endpoint substitute its score into G. For behavioral specificity put the primary and control tasks on the same scale. Compare the learned-minus-control drop in mean correct-answer margin on the character questions with the corresponding drop on each control question for the same stories. On a balanced pair the character margin equals G/2. Show uncertainty on each paired difference of drops. For ablation compute `Aᵢ = Gᵢ(clean) − Gᵢ(edited)` and the primary contrast `Dᵢ = Aᵢ(learned) − meanⱼ Aᵢ(size-matched randomⱼ)`. Report the two terms as well as D. A control that improves the gap can yield a positive D even if the learned edit has no effect. Require the learned decrease itself to be positive before describing a loss of discrimination.

For each donor swap use `P = t_donor × [s(edited recipient) − s(clean recipient)]` where `t_donor` is +1 for shift and −1 for no-shift. Restrict this formula to opposite-label pairs. Report each direction separately. With same-label donors report the signed and absolute raw change. For steering report both wordings, ±1 SD contrasts and the full curve, checking for saturation or response-format collapse.

Keep the raw effect primary. For optional recovery, divide mean signed P by the corresponding mean clean G over aligned pairs. Omit ratios when baseline separation is weak, changes sign across constructions or its interval includes zero. Never average itemwise ratios or clip overshoots.

### Statistical decisions

- Keep train/dev exploratory. For the sealed run aggregate within item first, pairing wordings, donor directions and control draws. Treat a shared lexical frame or a four-cell matched group as one resampling unit when applicable. Weight constructions or families equally. Never count the 200 directions as 200 independent datasets.
- Report a paired 95% interval for D from 10,000 hierarchical bootstrap replicates resampling constructions or families, then intact matched units within them. Show every group estimate, number of independent groups and leave-one-group-out results. With six heterogeneous families these intervals are descriptive and potentially unstable. Also show a conditional within-family interval. Keep random seeds paired across methods and quantify dispersion over control draws separately.
- Predeclare one primary behavioral contrast for the first 8B condition classified as `behavior` (zero-shot first), and one separate primary internal contrast for 1B zero-shot. Each uses its frozen subject site, mean ablation and size-matched control. An absent endpoint stays unavailable. Other models, alternatives and sweeps are supporting or exploratory. For formal joint testing specify the test family and correct across primary tests, for example with Holm. Do not claim significance from a selected heatmap.
- For a clear result seek a positive learned decrease, positive paired D with interval above zero, positive effects under both wordings for A and consistent direction across families. When evidence is mixed, describe heterogeneity or imprecision. Report paired control effects directly. Without a defensible equivalence margin, a nonsignificant control effect leaves selectivity uncertain. A null result bounds only the intervention tested.

## 6. Exploratory routes when a result fails

Use this table during development. Run only relevant branches. Save the triggering result and the follow-up hypothesis **before** examining the new output. Never optimize until a positive result appears. Report alternative outcomes separately from the original test.

| Observation | Next experiment | Where to stop or what to conclude |
|---|---|---|
| 1B weak, 3B or 8B reliable | Run B on 1B plus A and B on passing models. Compare the same fractional-depth anchors and interventions with independently fitted directions. | Describe dissociation across model conditions. Model size, family revision and prompt can all contribute. |
| Only few-shot succeeds | Repeat with three fixed, balanced demonstration orders and a disjoint training-demo set. Keep prefixes identical across the two questions. Test the zero-shot direction in the four-shot condition and vice versa at aligned sites. | Report demonstration dependence. If performance varies by ordering, label it unstable. |
| All original screens weak or graded | Run the bounded prompt and task diagnostics below. Test the team prompt on natural clauses if inputs are available. Continue B independently. | A usable probe supports an information-flow study. Keep the failed primary behavioral outcome visible. |
| Paired ranking is high but single-story prediction is weak | Check subject identity, clause length, position, punctuation and lexical baselines. Score cross-construction and cross-manipulation performance. Compare a train-only threshold with threshold-free ranking. | Report a within-pair contrast if the signal does not transfer to individual stories. |
| Probe accuracy collapses after correcting leakage or balancing cues | Repeat with character-disjoint splits, recency challenge and a train-only regularized linear probe. If warranted, compare one small fixed-capacity nonlinear probe and a shuffled-label baseline under the same grouped protocol. | If these also fail, report no stable readout under this design. Skip claims about erasing a recovered representation. |
| Whole-state patch works, single direction fails | Test a low-rank subspace learned by SVD of stacked training pair differences, ranks 2, 4 and 8. Patch and ablate each with rank- and magnitude-matched controls. Compare with a regularized discriminative direction. | Report a broader or multi-feature effect if it generalizes. Preserve the failed rank-one test. |
| Probe succeeds, whole-state patch is weak | Recheck hook placement and cached equivalence. Compare a single site with a joint site edit and grouped earlier-name edits. Examine whether information reappears farther downstream. | Conclude limited evidence for the tested route. Redundancy and alternative routes remain possible. |
| Ablation fails but steering succeeds | Compare natural donor projections, ±0.5 and ±1 SD, answer-mass shifts and identity controls. | A direction may be useful for steering without evidence that natural behavior depends on it. |
| Ablation harms every question | Match edit magnitudes, inspect next-token distribution shifts, compare order and identity edits, and run the residualized direction. | Report nonspecific disruption or a shared contribution. Avoid claiming character selectivity. |
| B changes but A does not | Compare the frozen downstream score, post-question readouts and answer margins on the same examples. Check whether A was behaviorally eligible. | Establish an effect on the readout. A weak starting behavior makes a null behavioral effect especially difficult to interpret. |
| A changes but B does not | Inspect a second frozen readout and alternate routes to the question on dev. Check for response-polarity effects. | An effect on answers can bypass the selected readout. Skip claims of mediation through that endpoint. |
| Sealed or natural effects fail | Record the frozen result by family or story. Diagnose reference type, context, token alignment and baseline competence without refitting on those cases. | Restrict the claim to supported conditions. Use a genuinely new holdout for any revised hypothesis. |

### Bounded task diagnostics

If needed, apply these fixed alternatives on train/dev only. Preserve all results and stop after this set. Use the same train/dev groups for each condition. Do not replace the primary endpoint post hoc.

1. **Plain-language question.** Ask “Is the person who is the subject of the target clause different from the person who is the subject of the previous clause?” and the same question with “the same as.” Keep both anchored to the immediately preceding clause. Reuse the Yes/No screen as a separate run.
2. **Answer mapping.** Ask the model to choose A or B for “same character” and “different character.” Reverse the assignment on every story. Use the difference between the logits of the shift and same labels under each mapping. Report both mappings, label bias and combined mass. Apply analogous thresholds using an explicitly labeled adapter. A success here supports a mapping-sensitive classification task.
3. **Recall the participants.** Ask which of the two named people was the previous subject and which was the current one, with candidate order counterbalanced. Score the correct name against the alternative, using full answer log probabilities where needed. Good recall alongside poor comparison motivates a readout hypothesis. It does not localize the comparison.
4. **Optional scale check.** If all three original models remain weak and an authorized `meta-llama/Llama-3.1-70B-Instruct` checkpoint is available, run the unchanged zero- and four-shot screens once. Treat this as an exploratory extension. Do not wait for it to perform B.

If a diagnostic task succeeds, evaluate interventions for that task on dev as a separate exploratory study. Keep identity recall distinct from subject-change behavior. Do not assume the next token should favor a character shift without a justified ground-truth answer.

## 7. Freeze, confirm and transfer

**Before exposing sealed outputs**, write a machine-readable lock containing data and code hashes, eligible model/prompt combinations, scoring keys, selected sites, endpoint checks, weights and preprocessing hashes, fixed draws, control definitions, coverage rules and intended contrasts. Smoke-test the complete runner on a pseudo-holdout from train. Store the lock hash in every confirmation row. Keep any early exploratory use of sealed data in the audit trail. If it was already used for selection, downgrade it and generate an independent test set for renewed confirmation.

### Sealed families

Evaluate all frozen conditions in one scheduled pass on all 72 sealed pairs, including errors. Make it resumable by unique row IDs. Use the actual family metadata, separating unfamiliar syntax, lexical changes and referential phenomena where present. Verify clean behavioral and probe baselines alongside edits. Do not filter families by post hoc baseline accuracy. Keep a complete table of valid observations and exclusions. Report null and opposite-signed effects. A failed readout or failed behavior on a family limits interpretation of its intervention.

**Across models**, each fit and site choice must already have been locked on that model’s train/dev data before this pass. Apply the identical selection algorithm. Also test the fixed relative-depth anchor. Record whether matching direction of effect, specificity and performance transfer separately. Predict no mandatory increase in effect with scale. If only 8B is behaviorally capable, report one behavioral case plus cross-model readout comparisons.

### Natural narratives

1. Locate the 757-clause, four-story Zacks corpus. Check story boundaries, numeric clause ordering, missing text and exact prompt implementation. Reproduce the team’s unedited baseline, recording its context window and metrics. The original CharacterNew prompt is secondary on synthetic items and a distinct transfer outcome here. Use the paired subject questions on the eligible natural subset. Give exactly the immediately preceding clause for that primary comparison. Keep the team’s original context format separate. Exclude initial clauses or missing/ambiguous predecessors from adjacency analyses and log why.
2. Obtain candidate subject spans from spaCy in context. Before seeing intervention effects, create a blinded review table with the two clauses, spans, resolution and inclusion reason. Use human-checked spans for the primary subset, separating named, pronominal, descriptive, implied and ambiguous subjects. Do not equate a first word with a subject. Use existing verified annotations if available. If human review is pending, run parser-only exploratory results separately and continue all other work. Do not label automated checks as human review.
3. Freeze eligibility, align the last subtoken of the actual target subject and apply the synthetic **training** direction, mean, hook and matched controls unchanged within each model and prompt regime. Natural labels may evaluate the measurement but must not refit the frozen edit. Report the fraction mapped, pre/post projection ranges, both class counts and results by story. Do not assign a synthetic donor to an unmatched clause.
4. Use the change in class-balanced correct-answer margin relative to matched control edits. With label y in {0,1}, the margin is `(2y − 1)s`. Also report AUROC, average precision, balanced accuracy, answer mass and the effect of leaving each story out. Repeat for the team question. For Character × Goal show all four cell counts, including after eligibility filters. Compare movement on the character and goal questions within the same examples. Single-label cells cannot supply their own AUROC. Use margins there. Record near-empty cells and restrict inferences to these stories.
5. For B, also evaluate the frozen downstream probe on natural clauses, before and after the same ablation, reporting its ability to distinguish CharacterNew separately from model judgments. If the model answers natural questions well and synthetic questions poorly, test the frozen synthetic direction as exploratory transfer using the anchor if no site was selected. Report lexical and context-only baselines including name presence and sentence starts. Preserve the synthetic failure. No available character-shift label substitutes for human judgments of event boundaries.

## 8. Mechanism follow-up

Proceed only for a reproducible site effect on a named endpoint. With only readout evidence, identify components affecting that readout, keeping the behavioral question open.

- Use AtP* when available. Otherwise use exact scans or clearly labeled standard attribution patching. Verify the top candidates and a seeded sample of low-ranked heads and MLPs with exact patching. Test candidate paths from previous names to the target and from the target to downstream positions, alongside direct retrieval from earlier names.
- For each candidate writer, measure clean, ablated, ablated with the clean downstream directional component restored, and ablated with a matched random restoration. Restore upstream of the measured endpoint. Include restoration alone. Check that the component alters the projection and that restoring it selectively recovers the outcome. Examine readers separately.
- Evaluate circuit-only and circuit-removed behavior, individual component removal, mean versus matched resampling ablations and held-out generalization. Label circuits discovered after the locked test as exploratory until a separate fresh set is used.
- Optional timing extension only if warranted. Balance transitions A→A, A→B, B→A and B→B. Compare swaps that preserve the relation while changing identities against swaps that change the relation. Measure prior- and current-identity recall and intervene separately on direct and mediated paths. Earlier edits can damage memory and stored information can be redundant. Leave online versus question-time comparison unresolved if the data fit both.

## 9. Deliver the run

Implement a single resumable command or scheduler entry point with separate stages for audit, screening, extraction, frozen readouts, whole-state scans, controlled interventions, diagnostics, lock, confirmation, natural transfer, circuits and reporting. Use existing entry points when possible. Include actual invocations and dependencies in `RUN.md`. Give each job a stable key. Write results atomically, detect missing and duplicate combinations, and resume only matching hashes. Preserve a failed-job ledger. Avoid overwriting an incomplete result with empty output.

Return the following under the run directory.

| Output | Minimum contents |
|---|---|
| `protocol.yaml`, `manifest.json`, `confirmation.lock.json` | Planned choices, environment, exclusions, hashes, decisions and sealed access log |
| `audit/` | Prompt/token checks, split counts, layer mapping, numerical equivalence tests and wording review |
| `screen/` | Row-level scores, normalized dev exports, gate JSON, exact failure reasons and control performance |
| `probes/` | Frozen weights, preprocessing, train IDs, per-layer curves, order overlap and leakage diagnostics |
| `effects/` | All paired clean/edited scores, intervention metadata, controls, effect intervals and per-group summaries |
| `figures/` | Behavior by model and wording, probe curves, signed patch maps, ablation versus controls, steering, generalization |
| `report.md` | One-page conclusion followed by methods, outcomes, all explored alternatives, uncertainty, failures and remaining blockers |

In the report give one row per model × prompt with behavior route, baseline gap, frozen readout quality, selected sites, learned versus control effects, sealed and natural results, and the strongest justified conclusion. Clearly mark pending, failed, unavailable and genuinely null outcomes. Finish with the most informative next experiment conditional on the actual result. A well-supported dissociation or a clean negative result is a valid endpoint.

### Methods references

- [Zacks, Speer & Reynolds · human segmentation and situational coding](https://doi.org/10.1037/a0015305)
- [Zhang & Nanda · patching metrics and methods](https://arxiv.org/abs/2309.16042) and [Heimersheim & Nanda · interpreting activation patching](https://arxiv.org/abs/2404.15255)
- [Belrose et al. · LEACE](https://arxiv.org/abs/2306.03819) and [Canby et al. · completeness and selectivity](https://aclanthology.org/2025.ijcnlp-long.47/)
- [Makelov et al. · limits of subspace intervention evidence](https://arxiv.org/abs/2311.17030)
- [Goldowsky-Dill et al. · path patching](https://arxiv.org/abs/2304.05969), [Kramár et al. · AtP*](https://arxiv.org/abs/2403.00745) and [Miller et al. · sensitivity of circuit evaluation](https://proceedings.colm.cc/paper_files/paper/2024/hash/f7f5f501282771c96bb3fedcc96bedfe-Abstract-Conference.html)
- [Tang et al. · a separate entity-tracking task and query-time computation](https://proceedings.mlr.press/v306/tang26ah.html)
