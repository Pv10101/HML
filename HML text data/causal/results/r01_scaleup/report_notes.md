## 11. Strongest supported findings and competing explanations

_Hand-written; last edited 2026-12-18 02:00. Reflects only results on disk at that time; numbers in sections 1–10 above are regenerated automatically and take precedence._

### Completed, protocol-level (dev; confirmation set untouched)
1. **No model passes the behavioural gate.** All six conditions route *graded* or *weak*: the Yes−No gap ranks shift above no-shift, but answer bias dominates (dev balanced accuracy 0.50–0.65). Phi-4 not triggered: no model is weak in every condition.
2. **Every model represents the shift internally.** The frozen downstream readout passes its gate in all six conditions (72/72 dev pairs, AUROC 0.986–1.0). It also transfers across prompt formats (four-shot ↔ zero-shot pair accuracy 1.0).
3. **PRIMARY Study-B contrast (granite-2B zero-shot, B13):** mean-ablating the learned shift direction at the target subject lowers the frozen-readout gap by **D = +1.28 [0.99, 1.58]** compared with size-matched rotated controls. It beats all 200 random draws, and beats shuffled-label directions by +0.87 [0.68, 1.07]. At the anchor B10 the effect is +0.43 [0.29, 0.59]. Ablating the order direction gives ≈0; the order-residualised shift direction keeps most of the effect (+1.06).

4a. **The direction matters for behaviour too (granite-2B zs, B13; PRIMARY behavioural contrast).** The same edit lowers the signed answer gap, averaged over the two wordings, by **D = +0.216 [0.153, 0.276]** compared with rotated controls; every leave-one-construction-out estimate falls between 0.20 and 0.24. By wording: team +0.77, same +0.35, diff +0.08. Steering is monotone. Specificity is imperfect: the edit also lowers the 'is X mentioned' control margin by 0.11, though not the tense controls.
4b. **Cross-model and cross-prompt replication of the readout effect:** granite-2B four-shot B15 +2.33 [2.03, 2.62] (36% of G); Mistral zs B13 +5.79 [5.08, 6.54] (54%); Mistral fs B13 +5.29 [4.62, 6.01] (54%); granite-8B zs B13 +1.24 [1.06, 1.43] (21%). Order ablation ≈0 and the order-residualised direction keeps the effect in every model. The anchors are weaker (Mistral B8 +1.12, granite-2B fs B10 +0.49). granite-8B fs is pending. Selected sites converge on B13–B15 across models.

### Exploratory, supported
4. **Dissociation between representation and report.** The readout is unaffected by recency: 70–72/72 dev pairs in all six conditions whether or not the shift target is the last-mentioned name. The answers fail mostly when it is (granite-2B zs 'diff' 35/72).
5. **The answer pathway mixes shift with recency; the readout does not** (granite-2B B13). A recency direction fitted on a separate training set leaves the readout unchanged (≈0). The same direction moves the answers in the predicted direction: 'same' +0.27 when the target is not last and −0.40 when it is. The shift direction moves both readout and answers, regardless of recency.
6. **Previous-subject retrieval fails when a later clause has a different subject** (all three models). Asked for the subject of the preceding clause, the models name the *current* subject:
   - Mistral is 0% correct with the original wording and 26–44% with the clause quoted verbatim.
   - With the previous clause shown alone, they are mostly correct: 65–94% (Mistral 82–94%).
   - Neutral intervening text, distractor characters, and first-mention manipulations do not rescue it.
   - This is a plausible proximate cause of the behavioural failure: the comparison the question asks for needs a retrieval the models fail at, while the shift itself is represented.
7. **Calibration.** Fitting a bias correction or logistic calibration on train lifts dev balanced accuracy to 0.74–0.78 in Mistral zs/fs, granite-8B zs and granite-2B zs. The ranking information is present; the decision threshold is wrong.
8. **The rank-1 direction is close to the best linear handle.** Subspaces of rank 2, 4 and 8 add almost nothing (22% → 24% of the gap). Swapping only the shift projection with the partner's reproduces about 63% of the whole-state patch at B13.

9. **Zacks natural text (parser-only, exploratory).** Models track human CharacterNew labels moderately: AUROC 0.78–0.85 with the best wording, Goal near chance. The frozen synthetic readout transfers partially: granite-2B 0.85 and granite-8B 0.83, only modestly above the named-subject baseline of 0.78; Mistral 0.68, below that baseline. **granite-8B is the exception for causal transfer.** Its frozen synthetic B13 ablation moves the natural character answers (team +0.42 [0.35, 0.49], diff +0.23), is positive in every leave-one-story-out fold, and leaves the Goal question unchanged (+0.004). This is the strongest natural-text evidence that the synthetic direction is used. It is still parser-only and exploratory. Ablating the frozen direction moves the readout and the answers in the predicted direction in every leave-one-story-out fold. In granite-2B and Mistral those effects are 10–20× smaller than on the synthetic items.

### Competing explanations still open
- **The readout may be lexical, not "character continuity".** In this design the shift label is confounded with which name occupies the target subject relative to the prior subject. The rename_both diagnostic (A = +2.29 granite-2B) shows that name identity strongly affects the readout (identity probe rerun pending). Order-direction ablation ≈0 and recency robustness argue against the simplest shortcuts, but not against a "same-token-as-the-prior-subject" match detector. Testing this needs coreference via pronouns or descriptions, which the Zacks natural set partly provides.
- **The behavioural intervention effects are small.** They are 0.1–0.5 logits, close to bf16 per-story noise (unbiased, SD about 0.1). The FP32 rerun is pending.
- **Mean ablation vs. swap.** The 22% figure measures how much a mean-ablation removes, which is less than what a swap moves. It does not mean 78% of the information lies elsewhere.
- **Retrieval-question wording.** "Subject of the immediately preceding clause" could be read as referring to the target clause itself. The quoted wording mostly removes that reading and the models still fail, but the failure is milder there (26–57%).

### Unsupported or untested
- No claim yet about the behavioural interventions in Mistral/granite-8B (running), nor about any sealed result. The identity-accessibility analysis had a bug and is being rerun; no identity claim yet.

## 12. Recommended next experiments (ranked by information value)
1. **Retrieval-scaffolded behaviour.** Make the model state both subjects before answering (chain: name the previous subject, then the current subject, then answer), or give the previous subject explicitly. If accuracy recovers, the behavioural failure is retrieval, not shift detection. Cheap; all three models.
2. **Pronoun/description coreference stimuli** (new train/dev family, sealed untouched), to separate "same referent" from "same name token" in the readout and the interventions.
3. **Answer-pathway localisation for recency:** patch the target-subject site vs. the question tokens, to find where recency enters the answer but not the readout.
4. **Cross-model intervention replication** (granite-8B, Mistral): same frozen protocol; these runs are mostly in the queue.
5. **Freeze a calibrated decision rule on train/dev** (bias-corrected combined score) as a secondary behavioural endpoint *before* the confirmation lock, if the researchers want one. It must be pre-registered: no post-hoc use on sealed data.
6. Zacks with human-checked subject spans; parser-only results are exploratory.
