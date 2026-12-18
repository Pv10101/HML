# r01_scaleup — morning report

_Auto-generated 2026-12-18 08:30 by `sx_report.py` from files on disk; jobs may still be running. Labels: **PRIMARY** = pre-registered protocol contrast; everything marked exploratory was added on 2026-12-17 night and is not confirmatory. Sealed data untouched._


## 1. Job status, runtime, failures, remaining queue

### Queue now

| id | name | state | time | limit | reason |
|---|---|---|---|---|---|
| 7827960 | cpu_report_once | RUNNING | 0:07 | 30:00 | None |
| 7823236 | cpu_report_loop | RUNNING | 8:29:40 | 9:00:00 | None |
| 7825224 | chain_granite8b_fewshot4_r2 | RUNNING | 3:49:27 | 5:00:00 | None |
| 7825223 | chain_mistral7b_fewshot4_r2 | RUNNING | 4:10:59 | 5:00:00 | None |
| 7827956 | chain_mistral7b_fewshot4_r4 | PENDING | 0:00 | 5:00:00 | Dependency |
| 7827955 | chain_mistral7b_fewshot4_r3 | PENDING | 0:00 | 5:00:00 | Dependency |
| 7826567 | chain_granite8b_fewshot4_r3 | PENDING | 0:00 | 5:00:00 | Dependency |

### All jobs since 20:00 (76): COMPLETED 52, FAILED 9, CANCELLED by 3124183 7, TIMEOUT 4, RUNNING 4

Failed / cancelled / timed-out jobs (logs kept in HML/logs/<name>-<id>.out):

| id | name | state | elapsed | exit |
|---|---|---|---|---|
| 7820961 | interactive | FAILED | 00:03:34 | 137:0 |
| 7821481 | audit_granite2b | CANCELLED by 3124183 | 00:00:00 | 0:0 |
| 7821581 | audit_mistral7b | CANCELLED by 3124183 | 00:00:00 | 0:0 |
| 7821586 | audit_granite8b | CANCELLED by 3124183 | 00:00:00 | 0:0 |
| 7821774 | prep_granite2b | FAILED | 00:01:37 | 1:0 |
| 7821777 | prep_mistral7b | FAILED | 00:01:38 | 1:0 |
| 7821780 | prep_granite8b | FAILED | 00:01:37 | 1:0 |
| 7821824 | chain_mistral7b_zeroshot | CANCELLED by 3124183 | 03:52:35 | 0:0 |
| 7821825 | chain_mistral7b_fewshot4 | TIMEOUT | 05:00:11 | 0:0 |
| 7821827 | chain_granite8b_zeroshot | CANCELLED by 3124183 | 04:47:10 | 0:0 |
| 7821828 | chain_granite8b_fewshot4 | TIMEOUT | 05:00:00 | 0:0 |
| 7822757 | chain_granite2b_fewshot4_r2 | TIMEOUT | 05:00:28 | 0:0 |
| 7823063 | cpu_calib | FAILED | 00:00:14 | 1:0 |
| 7823113 | cpu_identity | CANCELLED by 3124183 | 01:26:28 | 0:0 |
| 7823123 | subspace_granite2b_zeroshot | FAILED | 00:00:04 | 1:0 |
| 7823142 | interv_behavior_granite2b_zeroshot_asite_fp32 | TIMEOUT | 05:00:20 | 0:0 |
| 7823168 | zacks_granite2b | FAILED | 00:00:18 | 1:0 |
| 7823169 | zacks_mistral7b | FAILED | 00:01:24 | 1:0 |
| 7823229 | cpu_report_loop | CANCELLED by 3124183 | 00:00:33 | 0:0 |
| 7825219 | effects_behavior_granite2b_zeroshot_asite_fp32 | FAILED | 00:00:18 | 2:0 |

Failed chain steps (jobs/failed.tsv; each was diagnosed and resubmitted, see LOG.md):

```
2026-12-17T22:24:19  audit_granite8b  sx_audit.py --model granite8b
2026-12-17T22:24:19  audit_granite2b  sx_audit.py --model granite2b
2026-12-17T22:24:19  audit_mistral7b  sx_audit.py --model mistral7b
2026-12-17T22:38:19  interv_readout_bsite  sx_interv.py --model granite2b --prompt zeroshot --outcome readout --block 13 --label bsite
2026-12-17T22:38:38  interv_readout_anchor  sx_interv.py --model granite2b --prompt zeroshot --outcome readout --block 10 --label anchor
2026-12-17T23:08:31  interv_readout_bsite  sx_interv.py --model granite2b --prompt fewshot4 --outcome readout --block 15 --label bsite
2026-12-17T23:08:51  interv_readout_anchor  sx_interv.py --model granite2b --prompt fewshot4 --outcome readout --block 10 --label anchor
2026-12-17T23:09:14  interv_behavior_bsite  sx_interv.py --model granite2b --prompt fewshot4 --outcome behavior --block 15 --label bsite
2026-12-17T23:19:29  interv_behavior_asite  sx_interv.py --model granite2b --prompt zeroshot --outcome behavior --block 13 --label asite
2026-12-17T23:38:45  interv_readout_bsite  sx_interv.py --model mistral7b --prompt zeroshot --outcome readout --block 13 --label bsite
2026-12-17T23:39:35  interv_readout_anchor  sx_interv.py --model mistral7b --prompt zeroshot --outcome readout --block 8 --label anchor
```


## 2. Behavioural results, six original conditions

| model | prompt | route | different: pairs/72 | different: bal acc | different: gap | different: Yes rate | same: pairs/72 | same: bal acc | same: gap | same: Yes rate |
|---|---|---|---|---|---|---|---|---|---|---|
| granite2b | zeroshot | graded | 53 | 0.5 | 0.244 | 1 | 70 | 0.604 | 1.73 | 0.812 |
| granite2b | fewshot4 | weak | 31 | 0.5 | -0.0795 | 1 | 42 | 0.5 | 0.222 | 0 |
| mistral7b | zeroshot | graded | 60 | 0.5 | 3.88 | 1 | 71 | 0.514 | 3.05 | 0.986 |
| mistral7b | fewshot4 | graded | 72 | 0.646 | 6.53 | 0.174 | 69 | 0.5 | 1.57 | 1 |
| granite8b | zeroshot | graded | 65 | 0.597 | 1.88 | 0.889 | 62 | 0.549 | 1.43 | 0.785 |
| granite8b | fewshot4 | graded | 68 | 0.604 | 1.8 | 0.201 | 62 | 0.632 | 3.07 | 0.382 |

![screen](figures/report_screen.png)

Bounded diagnostics (zero-shot, dev; recall = accuracy of naming the subject, by candidate order):

| model | recall_curr|order0.0 | recall_curr|order1.0 | recall_prev|order0.0 | recall_prev|order1.0 | plain_route | ab_route |
|---|---|---|---|---|---|---|
| granite2b | 1 | 0.94 | 0.84 | 0.61 | graded | graded |
| mistral7b | 1 | 1 | 0.5 | 0.5 | graded | graded |
| granite8b | 1 | 1 | 0.56 | 0.5 | graded | graded |


## 3. Primary granite-2B Study B (frozen downstream readout)

Frozen readouts (dev; gate: ≥60/72 pairs, AUROC ≥.75, ≥5/6 constructions):

| model | prompt | status | readout_block | pairs | auroc | constructions | selected_site |
|---|---|---|---|---|---|---|---|
| granite2b | zeroshot | usable | B30 | 72 | 0.986 | 6 | B13 (selected) |
| granite2b | fewshot4 | usable | B30 | 72 | 0.998 | 6 | B15 (selected) |
| mistral7b | zeroshot | usable | B24 | 72 | 0.999 | 6 | B13 (selected) |
| mistral7b | fewshot4 | usable | B24 | 72 | 1 | 6 | B13 (selected) |
| granite8b | zeroshot | usable | B30 | 72 | 0.986 | 6 | B13 (selected) |
| granite8b | fewshot4 | usable | B30 | 72 | 0.999 | 6 | B13 (selected) |

Controlled interventions, readout endpoint (A = drop in the frozen-readout pair gap G; D = A(learned) − A(control); 10k hierarchical bootstrap, construction then pair; primary contrast = D vs rotated):

| model | prompt | label | block | endpoint | clean_G | A_learned | D_vs_rotated | D_vs_random | D_vs_shuffled | A_leace | A_order | A_resid | frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| granite-3.3-2b-instruct | fewshot4 | anchor | 10 | readout | +6.51 [+5.82, +7.24] | +0.50 [+0.38, +0.63] | +0.49 [+0.38, +0.63] | +0.49 [+0.38, +0.63] | +0.29 [+0.23, +0.37] | +0.45 [+0.31, +0.59] | +0.18 [+0.11, +0.26] | +0.26 [+0.18, +0.34] | 0.0765 |
| granite-3.3-2b-instruct | fewshot4 | bsite | 15 | readout | +6.51 [+5.82, +7.24] | +2.32 [+2.02, +2.62] | +2.33 [+2.03, +2.62] | +2.32 [+2.02, +2.62] | +1.83 [+1.59, +2.05] | +1.72 [+1.46, +2.00] | +0.02 [-0.09, +0.14] | +2.35 [+1.96, +2.72] | 0.357 |
| granite-3.3-2b-instruct | zeroshot | anchor | 10 | readout | +5.80 [+4.54, +7.10] | +0.44 [+0.29, +0.60] | +0.43 [+0.29, +0.59] | +0.43 [+0.29, +0.59] | +0.28 [+0.19, +0.37] | +0.46 [+0.31, +0.61] | +0.06 [-0.03, +0.15] | +0.31 [+0.21, +0.41] | 0.0756 |
| granite-3.3-2b-instruct | zeroshot | bsite | 13 | readout | +5.80 [+4.54, +7.10] | +1.28 [+0.99, +1.59] | +1.27 [+0.99, +1.58] | +1.28 [+0.99, +1.60] | +0.87 [+0.68, +1.07] | +1.25 [+1.05, +1.46] | +0.07 [-0.02, +0.15] | +1.06 [+0.81, +1.34] | 0.221 |
| granite-3.3-8b-instruct | fewshot4 | anchor | 10 | readout | +8.50 [+7.30, +9.83] | +1.28 [+0.96, +1.62] | +1.28 [+0.96, +1.61] | +1.28 [+0.97, +1.62] | +0.85 [+0.64, +1.07] | +1.08 [+0.81, +1.33] | +0.60 [+0.40, +0.81] | +0.64 [+0.43, +0.85] | 0.15 |
| granite-3.3-8b-instruct | fewshot4 | bsite | 13 | readout | +8.50 [+7.30, +9.83] | +2.31 [+1.73, +2.93] | +2.35 [+1.77, +2.97] | +2.32 [+1.75, +2.93] | +1.81 [+1.36, +2.29] | +1.71 [+1.33, +2.11] | -0.04 [-0.12, +0.02] | +2.46 [+1.86, +3.08] | 0.272 |
| granite-3.3-8b-instruct | zeroshot | anchor | 10 | readout | +5.83 [+5.20, +6.44] | +0.61 [+0.42, +0.81] | +0.60 [+0.42, +0.80] | +0.61 [+0.43, +0.81] | +0.42 [+0.29, +0.55] | +0.53 [+0.38, +0.68] | +0.19 [+0.12, +0.27] | +0.44 [+0.30, +0.57] | 0.104 |
| granite-3.3-8b-instruct | zeroshot | bsite | 13 | readout | +5.83 [+5.20, +6.44] | +1.24 [+1.06, +1.42] | +1.24 [+1.06, +1.43] | +1.25 [+1.06, +1.44] | +0.95 [+0.81, +1.09] | +1.11 [+0.96, +1.27] | +0.01 [-0.06, +0.07] | +1.25 [+1.07, +1.45] | 0.213 |
| Mistral-7B-Instruct-v0.3 | fewshot4 | anchor | 8 | readout | +10.07 [+8.87, +11.32] | +0.83 [+0.64, +1.04] | +0.81 [+0.63, +1.02] | +0.82 [+0.64, +1.03] | +0.56 [+0.44, +0.70] | +0.82 [+0.63, +1.01] | +0.09 [-0.00, +0.21] | +0.71 [+0.58, +0.83] | 0.0821 |
| Mistral-7B-Instruct-v0.3 | fewshot4 | bsite | 13 | readout | +10.07 [+8.87, +11.32] | +5.47 [+4.77, +6.22] | +5.29 [+4.62, +6.01] | +5.45 [+4.75, +6.20] | +3.93 [+3.44, +4.45] | +4.87 [+4.41, +5.33] | +0.10 [+0.03, +0.19] | +5.33 [+4.61, +6.05] | 0.544 |
| Mistral-7B-Instruct-v0.3 | zeroshot | anchor | 8 | readout | +10.76 [+9.23, +12.22] | +1.14 [+0.92, +1.38] | +1.12 [+0.91, +1.35] | +1.13 [+0.91, +1.36] | +0.82 [+0.67, +1.00] | +1.07 [+0.87, +1.33] | +0.07 [-0.11, +0.24] | +0.95 [+0.75, +1.15] | 0.106 |
| Mistral-7B-Instruct-v0.3 | zeroshot | bsite | 13 | readout | +10.76 [+9.23, +12.22] | +5.95 [+5.19, +6.76] | +5.79 [+5.08, +6.54] | +5.96 [+5.19, +6.77] | +4.34 [+3.80, +4.91] | +5.49 [+4.62, +6.29] | -0.02 [-0.15, +0.12] | +5.61 [+4.91, +6.28] | 0.553 |

PENDING readout interventions (bsite): none

Exploratory rank-k subspace ablation, granite-2B zero-shot B13 (item 12; size-matched random k-frames):

| endpoint | subspace | rank | D_vs_rotated | frac_of_clean_G |
|---|---|---|---|---|
| diff | meandiff | 1 | +0.08 [+0.04, +0.14] | 0.347 |
| diff | pca2 | 2 | +0.10 [+0.04, +0.16] | 0.416 |
| diff | pca4 | 4 | +0.11 [+0.04, +0.17] | 0.386 |
| diff | pca8 | 8 | +0.13 [+0.07, +0.19] | 0.554 |
| diff | probe | 1 | -0.04 [-0.09, +0.01] | -0.125 |
| readout | meandiff | 1 | +1.30 [+1.01, +1.60] | 0.223 |
| readout | pca2 | 2 | +1.32 [+1.00, +1.66] | 0.225 |
| readout | pca4 | 4 | +1.36 [+1.04, +1.67] | 0.232 |
| readout | pca8 | 8 | +1.42 [+1.11, +1.73] | 0.243 |
| readout | probe | 1 | +0.61 [+0.49, +0.75] | 0.103 |
| same | meandiff | 1 | +0.36 [+0.21, +0.49] | 0.207 |
| same | pca2 | 2 | +0.39 [+0.25, +0.54] | 0.204 |
| same | pca4 | 4 | +0.40 [+0.23, +0.58] | 0.234 |
| same | pca8 | 8 | +0.54 [+0.41, +0.68] | 0.294 |
| same | probe | 1 | +0.11 [+0.01, +0.18] | 0.0445 |

![patch map](figures/report_patchmap_granite2b.png)


## 4. Behavioural versus internal intervention effects

Same edited forward passes: answer endpoints (signed gap per wording) and the frozen readout.

| run | endpoint | clean_G | A_learned | D_vs_rotated | D_vs_shuffled | A_leace | frac |
|---|---|---|---|---|---|---|---|
| granite2b_fewshot4_bsite | diff | -0.07 [-0.23, +0.07] | -0.07 [-0.13, -0.01] | -0.06 [-0.11, -0.00] | -0.04 [-0.09, +0.01] | -0.07 [-0.11, -0.04] | 0.998 |
| granite2b_fewshot4_bsite | same | +0.19 [-0.29, +0.71] | +0.11 [+0.03, +0.20] | +0.11 [+0.02, +0.20] | +0.10 [+0.02, +0.17] | +0.11 [+0.04, +0.17] | 0.59 |
| granite2b_fewshot4_bsite | team | +0.24 [-0.17, +0.67] | -0.07 [-0.18, +0.02] | -0.06 [-0.16, +0.04] | -0.04 [-0.12, +0.05] | -0.03 [-0.11, +0.05] | -0.317 |
| granite2b_fewshot4_bsite | readout | +6.49 [+5.80, +7.22] | +2.32 [+2.02, +2.62] | +2.33 [+2.04, +2.60] | +1.82 [+1.59, +2.04] | +1.71 [+1.44, +1.99] | 0.358 |
| granite2b_fewshot4_bsite | PRIMARY mean(diff,same) |  |  | +0.03 [-0.01, +0.07] |  |  |  |
| granite2b_zeroshot_asite | diff | +0.27 [+0.06, +0.45] | +0.09 [+0.05, +0.14] | +0.08 [+0.04, +0.12] | +0.03 [+0.00, +0.06] | +0.10 [+0.04, +0.15] | 0.337 |
| granite2b_zeroshot_asite | same | +1.77 [+1.31, +2.27] | +0.38 [+0.23, +0.51] | +0.35 [+0.22, +0.48] | +0.26 [+0.17, +0.35] | +0.34 [+0.19, +0.46] | 0.216 |
| granite2b_zeroshot_asite | team | +1.78 [+1.42, +2.10] | +0.78 [+0.66, +0.90] | +0.77 [+0.66, +0.87] | +0.50 [+0.44, +0.57] | +0.77 [+0.68, +0.89] | 0.438 |
| granite2b_zeroshot_asite | readout | +5.80 [+4.55, +7.10] | +1.29 [+1.00, +1.60] | +1.28 [+1.00, +1.58] | +0.87 [+0.69, +1.07] | +1.25 [+1.04, +1.48] | 0.222 |
| granite2b_zeroshot_asite | PRIMARY mean(diff,same) |  |  | +0.22 [+0.15, +0.28] |  |  |  |
| granite2b_zeroshot_asite_fp32 | diff | +0.26 [+0.06, +0.43] | +0.09 [+0.06, +0.14] | +0.09 [+0.05, +0.13] | +0.05 [+0.02, +0.07] | +0.10 [+0.05, +0.15] | 0.367 |
| granite2b_zeroshot_asite_fp32 | same | +1.74 [+1.29, +2.23] | +0.36 [+0.23, +0.48] | +0.35 [+0.22, +0.47] | +0.26 [+0.16, +0.34] | +0.30 [+0.18, +0.40] | 0.209 |
| granite2b_zeroshot_asite_fp32 | team | +1.81 [+1.46, +2.12] | +0.78 [+0.68, +0.88] | +0.77 [+0.67, +0.87] | +0.50 [+0.44, +0.56] | +0.77 [+0.67, +0.88] | 0.43 |
| granite2b_zeroshot_asite_fp32 | readout | +5.81 [+4.55, +7.10] | +1.29 [+1.00, +1.60] | +1.28 [+0.99, +1.59] | +0.87 [+0.69, +1.08] | +1.25 [+1.05, +1.47] | 0.222 |
| granite2b_zeroshot_asite_fp32 | PRIMARY mean(diff,same) |  |  | +0.22 [+0.16, +0.28] |  |  |  |
| granite8b_zeroshot_bsite | diff | +1.91 [+1.07, +2.92] | +0.72 [+0.56, +0.91] | +0.69 [+0.54, +0.88] | +0.55 [+0.42, +0.70] | +0.58 [+0.46, +0.71] | 0.377 |
| granite8b_zeroshot_bsite | same | +1.42 [+0.77, +2.14] | +0.55 [+0.27, +0.82] | +0.59 [+0.30, +0.86] | +0.43 [+0.21, +0.65] | +0.43 [+0.14, +0.72] | 0.39 |
| granite8b_zeroshot_bsite | team | +1.76 [+1.09, +2.53] | +0.79 [+0.58, +1.02] | +0.78 [+0.59, +0.99] | +0.58 [+0.43, +0.75] | +0.69 [+0.50, +0.89] | 0.448 |
| granite8b_zeroshot_bsite | readout | +5.83 [+5.20, +6.44] | +1.24 [+1.05, +1.43] | +1.24 [+1.05, +1.43] | +0.94 [+0.80, +1.09] | +1.11 [+0.95, +1.27] | 0.212 |
| granite8b_zeroshot_bsite | PRIMARY mean(diff,same) |  |  | +0.64 [+0.47, +0.79] |  |  |  |
| mistral7b_zeroshot_asite | diff | +3.90 [+2.53, +5.33] | +1.93 [+1.32, +2.60] | +1.90 [+1.30, +2.56] | +1.42 [+0.95, +1.92] | +1.67 [+1.13, +2.23] | 0.495 |
| mistral7b_zeroshot_asite | same | +3.09 [+1.56, +5.24] | +0.71 [+0.38, +1.17] | +0.74 [+0.40, +1.20] | +0.51 [+0.26, +0.85] | +0.68 [+0.36, +1.17] | 0.228 |
| mistral7b_zeroshot_asite | team | +7.36 [+4.68, +10.39] | +3.45 [+2.77, +4.21] | +3.30 [+2.66, +4.02] | +2.44 [+1.93, +3.01] | +2.79 [+2.20, +3.46] | 0.469 |
| mistral7b_zeroshot_asite | readout | +10.76 [+9.24, +12.23] | +2.41 [+2.06, +2.78] | +2.43 [+2.08, +2.80] | +1.81 [+1.54, +2.08] | +2.18 [+1.85, +2.52] | 0.224 |
| mistral7b_zeroshot_asite | PRIMARY mean(diff,same) |  |  | +1.32 [+1.03, +1.65] |  |  |  |
| mistral7b_zeroshot_bsite | diff | +3.90 [+2.53, +5.33] | +0.44 [+0.16, +0.79] | +0.42 [+0.13, +0.82] | +0.26 [+0.03, +0.54] | +0.41 [+0.19, +0.71] | 0.112 |
| mistral7b_zeroshot_bsite | same | +3.09 [+1.56, +5.24] | +0.29 [+0.10, +0.50] | +0.35 [+0.07, +0.60] | +0.20 [+0.04, +0.36] | +0.29 [+0.07, +0.51] | 0.0953 |
| mistral7b_zeroshot_bsite | team | +7.36 [+4.67, +10.39] | +0.87 [+0.51, +1.48] | +0.79 [+0.44, +1.37] | +0.57 [+0.31, +1.00] | +0.81 [+0.45, +1.43] | 0.119 |
| mistral7b_zeroshot_bsite | readout | +10.76 [+9.24, +12.23] | +6.00 [+5.23, +6.82] | +5.81 [+5.11, +6.56] | +4.37 [+3.83, +4.94] | +5.53 [+4.63, +6.35] | 0.557 |
| mistral7b_zeroshot_bsite | PRIMARY mean(diff,same) |  |  | +0.38 [+0.26, +0.52] |  |  |  |

Control-question selectivity: mean |Δ answer log-odds| under the learned ablation minus the mean over rotated controls (point estimates; target questions diff/same/team vs controls mentioned/mentioned_absent/tense/tense_future):

| run | diff | mentioned | mentioned_absent | same | team | tense | tense_future |
|---|---|---|---|---|---|---|---|
| granite2b_fewshot4_bsite | -0.03 | +0.07 | +0.01 | +0.06 | -0.03 | -0.06 | +0.03 |
| granite2b_zeroshot_asite | +0.04 | +0.11 | -0.00 | +0.18 | +0.38 | +0.00 | +0.05 |
| granite2b_zeroshot_asite_fp32 | +0.05 | +0.12 | -0.00 | +0.18 | +0.38 | +0.01 | +0.03 |
| granite8b_zeroshot_bsite | +0.35 | +0.05 | +0.00 | +0.29 | +0.39 | -0.02 | +0.00 |
| mistral7b_zeroshot_asite | +0.95 | +0.10 | +0.07 | +0.37 | +1.65 | -0.12 | +0.27 |
| mistral7b_zeroshot_bsite | +0.21 | -0.16 | +0.07 | +0.17 | +0.40 | -0.14 | +0.22 |


## 5. Recency challenge and recency interventions

Recency challenge (dev; 'target last=0' = the shift target is NOT the most recently mentioned name):

| model | prompt | readout pairs (target last=0) | readout pairs (target last=1) | diff pairs (target last=0) | diff pairs (target last=1) | same pairs (target last=0) | same pairs (target last=1) |
|---|---|---|---|---|---|---|---|
| granite2b | zeroshot | 70/72 | 72/72 | 66/72 | 35/72 | 64/72 | 58/72 |
| granite2b | fewshot4 | 72/72 | 72/72 | 37/72 | 32/72 | 46/72 | 22/72 |
| mistral7b | zeroshot | 72/72 | 72/72 | 64/72 | 56/72 | 72/72 | 48/72 |
| mistral7b | fewshot4 | 72/72 | 72/72 | 72/72 | 63/72 | 69/72 | 70/72 |
| granite8b | zeroshot | 71/72 | 72/72 | 68/72 | 59/72 | 62/72 | 57/72 |
| granite8b | fewshot4 | 72/72 | 72/72 | 66/72 | 58/72 | 68/72 | 43/72 |

Recency intervention study `granite2b_zeroshot_B13` (exploratory). cos between directions: order|recency=-0.07, order|shift=-0.54, recency|shift=+0.17

| eval | subset | endpoint | clean_G | D_shift | D_recency | D_order | dirpatch_P |
|---|---|---|---|---|---|---|---|
| orig_dev | all | diff | +0.27 [+0.07, +0.45] | +0.08 [+0.04, +0.12] | -0.03 [-0.06, -0.01] | +0.07 [+0.03, +0.11] | 0.103 |
| orig_dev | all | readout | +5.80 [+4.54, +7.05] | +1.29 [+0.99, +1.59] | -0.01 [-0.08, +0.06] | +0.06 [-0.02, +0.15] | 1.66 |
| orig_dev | all | same | +1.77 [+1.31, +2.26] | +0.36 [+0.22, +0.48] | -0.09 [-0.14, -0.05] | -0.13 [-0.20, -0.05] | 0.481 |
| recency_dev | all | diff | +0.30 [+0.08, +0.55] | +0.10 [+0.06, +0.14] | -0.03 [-0.08, +0.02] | +0.06 [+0.01, +0.09] | 0.128 |
| recency_dev | all | readout | +5.58 [+4.74, +6.37] | +1.22 [+0.96, +1.50] | -0.06 [-0.11, -0.00] | +0.07 [-0.04, +0.18] | 1.58 |
| recency_dev | all | same | +1.57 [+1.19, +1.98] | +0.34 [+0.22, +0.46] | -0.06 [-0.13, +0.00] | -0.15 [-0.23, -0.08] | 0.42 |
| recency_dev | stl=0 | diff | +0.63 [+0.35, +0.92] | +0.08 [+0.04, +0.13] | +0.15 [+0.09, +0.21] | +0.02 [-0.05, +0.08] | 0.106 |
| recency_dev | stl=0 | readout | +5.10 [+4.03, +6.03] | +1.19 [+0.87, +1.52] | -0.08 [-0.17, -0.00] | +0.09 [-0.06, +0.23] | 1.55 |
| recency_dev | stl=0 | same | +2.01 [+1.46, +2.58] | +0.31 [+0.20, +0.41] | +0.27 [+0.19, +0.35] | -0.11 [-0.20, -0.03] | 0.392 |
| recency_dev | stl=1 | diff | -0.02 [-0.24, +0.20] | +0.12 [+0.08, +0.17] | -0.20 [-0.25, -0.15] | +0.09 [+0.04, +0.14] | 0.15 |
| recency_dev | stl=1 | readout | +6.07 [+5.04, +7.10] | +1.24 [+0.98, +1.50] | -0.03 [-0.13, +0.10] | +0.05 [-0.07, +0.15] | 1.61 |
| recency_dev | stl=1 | same | +1.13 [+0.65, +1.58] | +0.37 [+0.20, +0.53] | -0.40 [-0.50, -0.32] | -0.19 [-0.28, -0.10] | 0.449 |


## 6. Previous-subject retrieval (exploratory)


**granite2b** (dev, 216 prompts per cell max; acc = correct name has the highest teacher-forced log-prob)

| variant | style | condition | acc | margin | picks_current | n | acc_first_listed_minus_not |
|---|---|---|---|---|---|---|---|
| V1_prev_alone | pos | no_shift | 0.826 | 4.16 | 0 | 144 | 0.347 |
| V1_prev_alone | pos | shift | 0.924 | 5.02 | 0.076 | 144 | 0.153 |
| V1_prev_alone | quoted | no_shift | 0.736 | 4.45 | 0 | 144 | 0.528 |
| V1_prev_alone | quoted | shift | 0.875 | 4.79 | 0.125 | 144 | 0.25 |
| V2_both | curr | no_shift | 1 | 7.57 | 0 | 144 | 0 |
| V2_both | curr | shift | 0.944 | 4.87 | 0 | 144 | 0.111 |
| V2_both | pos | no_shift | 0.993 | 6.26 | 0 | 144 | 0.014 |
| V2_both | pos | shift | 0.451 | -0.675 | 0.549 | 144 | 0.458 |
| V2_both | quoted | no_shift | 0.889 | 5.65 | 0 | 144 | 0.222 |
| V2_both | quoted | shift | 0.792 | 2.87 | 0.208 | 144 | 0.389 |
| V3_neutral | curr | no_shift | 1 | 8.88 | 0 | 144 | 0 |
| V3_neutral | curr | shift | 0.965 | 5.68 | 0 | 144 | 0.069 |
| V3_neutral | pos | no_shift | 0.847 | 4.93 | 0 | 144 | 0.167 |
| V3_neutral | pos | shift | 0.806 | 4.65 | 0.194 | 144 | 0.278 |
| V3_neutral | quoted | no_shift | 0.868 | 5.55 | 0 | 144 | 0.264 |
| V3_neutral | quoted | shift | 0.792 | 2.93 | 0.208 | 144 | 0.333 |
| V4_distractor | curr | no_shift | 1 | 8.3 | 0 | 144 | 0 |
| V4_distractor | curr | shift | 0.951 | 5.63 | 0 | 144 | 0.097 |
| V4_distractor | pos | no_shift | 0.917 | 5.78 | 0 | 216 | 0.125 |
| V4_distractor | pos | shift | 0.704 | 2.73 | 0.296 | 216 | 0.382 |
| V4_distractor | quoted | no_shift | 0.833 | 5.84 | 0 | 216 | 0.25 |
| V4_distractor | quoted | shift | 0.583 | 1.68 | 0.417 | 216 | 0.625 |
| V5_other_first | pos | no_shift | 0.688 | 1.22 | 0 | 144 | 0.264 |
| V5_other_first | pos | shift | 0 | -6.28 | 1 | 144 | 0 |
| V5_other_first | quoted | no_shift | 0.729 | 1.81 | 0 | 144 | 0.403 |
| V5_other_first | quoted | shift | 0.431 | -0.337 | 0.569 | 144 | 0.389 |
| V6_subject_first | pos | no_shift | 0.979 | 6.48 | 0 | 144 | 0.042 |
| V6_subject_first | pos | shift | 0.639 | 0.982 | 0.361 | 144 | 0.361 |
| V6_subject_first | quoted | no_shift | 0.826 | 5.18 | 0 | 144 | 0.347 |
| V6_subject_first | quoted | shift | 0.826 | 3.72 | 0.174 | 144 | 0.347 |

**mistral7b** (dev, 216 prompts per cell max; acc = correct name has the highest teacher-forced log-prob)

| variant | style | condition | acc | margin | picks_current | n | acc_first_listed_minus_not |
|---|---|---|---|---|---|---|---|
| V1_prev_alone | pos | no_shift | 0.986 | 14.2 | 0 | 144 | -0.028 |
| V1_prev_alone | pos | shift | 0.819 | 5.51 | 0.181 | 144 | 0.083 |
| V1_prev_alone | quoted | no_shift | 0.965 | 12.4 | 0 | 144 | 0.069 |
| V1_prev_alone | quoted | shift | 0.938 | 9.9 | 0.062 | 144 | 0.125 |
| V2_both | curr | no_shift | 1 | 21 | 0 | 144 | 0 |
| V2_both | curr | shift | 1 | 20.7 | 0 | 144 | 0 |
| V2_both | pos | no_shift | 1 | 18.2 | 0 | 144 | 0 |
| V2_both | pos | shift | 0 | -15.7 | 1 | 144 | 0 |
| V2_both | quoted | no_shift | 1 | 14 | 0 | 144 | 0 |
| V2_both | quoted | shift | 0.306 | -2.81 | 0.694 | 144 | 0.167 |
| V3_neutral | curr | no_shift | 1 | 21.3 | 0 | 144 | 0 |
| V3_neutral | curr | shift | 1 | 20.8 | 0 | 144 | 0 |
| V3_neutral | pos | no_shift | 1 | 17.3 | 0 | 144 | 0 |
| V3_neutral | pos | shift | 0.049 | -7.63 | 0.951 | 144 | -0.097 |
| V3_neutral | quoted | no_shift | 0.986 | 12.7 | 0 | 144 | 0.028 |
| V3_neutral | quoted | shift | 0.438 | -1.74 | 0.562 | 144 | 0.236 |
| V4_distractor | curr | no_shift | 1 | 21 | 0 | 144 | 0 |
| V4_distractor | curr | shift | 1 | 20.6 | 0 | 144 | 0 |
| V4_distractor | pos | no_shift | 1 | 15 | 0 | 216 | 0 |
| V4_distractor | pos | shift | 0.06 | -8.31 | 0.94 | 216 | 0.076 |
| V4_distractor | quoted | no_shift | 1 | 13.5 | 0 | 216 | 0 |
| V4_distractor | quoted | shift | 0.329 | -2.12 | 0.671 | 216 | 0.299 |
| V5_other_first | pos | no_shift | 1 | 16.1 | 0 | 144 | 0 |
| V5_other_first | pos | shift | 0 | -18.1 | 1 | 144 | 0 |
| V5_other_first | quoted | no_shift | 0.972 | 10.2 | 0 | 144 | 0.056 |
| V5_other_first | quoted | shift | 0.444 | -1.04 | 0.556 | 144 | 0.417 |
| V6_subject_first | pos | no_shift | 1 | 18.2 | 0 | 144 | 0 |
| V6_subject_first | pos | shift | 0 | -15 | 1 | 144 | 0 |
| V6_subject_first | quoted | no_shift | 0.91 | 9.68 | 0 | 144 | 0.181 |
| V6_subject_first | quoted | shift | 0.257 | -2.49 | 0.743 | 144 | 0.375 |

**granite8b** (dev, 216 prompts per cell max; acc = correct name has the highest teacher-forced log-prob)

| variant | style | condition | acc | margin | picks_current | n | acc_first_listed_minus_not |
|---|---|---|---|---|---|---|---|
| V1_prev_alone | pos | no_shift | 0.812 | 6.5 | 0 | 144 | 0.375 |
| V1_prev_alone | pos | shift | 0.646 | 4.25 | 0.354 | 144 | 0.653 |
| V1_prev_alone | quoted | no_shift | 0.931 | 9.13 | 0 | 144 | 0.139 |
| V1_prev_alone | quoted | shift | 0.896 | 6.44 | 0.104 | 144 | 0.153 |
| V2_both | curr | no_shift | 1 | 13.3 | 0 | 144 | 0 |
| V2_both | curr | shift | 1 | 12.3 | 0 | 144 | 0 |
| V2_both | pos | no_shift | 1 | 8.92 | 0 | 144 | 0 |
| V2_both | pos | shift | 0.069 | -6.35 | 0.931 | 144 | 0.139 |
| V2_both | quoted | no_shift | 0.972 | 7.72 | 0 | 144 | 0.056 |
| V2_both | quoted | shift | 0.521 | 0.397 | 0.479 | 144 | 0.181 |
| V3_neutral | curr | no_shift | 1 | 13.2 | 0 | 144 | 0 |
| V3_neutral | curr | shift | 0.993 | 12.2 | 0 | 144 | 0.014 |
| V3_neutral | pos | no_shift | 0.972 | 8.63 | 0 | 144 | 0.056 |
| V3_neutral | pos | shift | 0.271 | -3.36 | 0.729 | 144 | 0.458 |
| V3_neutral | quoted | no_shift | 0.979 | 8.64 | 0 | 144 | 0.042 |
| V3_neutral | quoted | shift | 0.458 | 0.018 | 0.542 | 144 | 0.389 |
| V4_distractor | curr | no_shift | 1 | 12.7 | 0 | 144 | 0 |
| V4_distractor | curr | shift | 0.993 | 12.1 | 0 | 144 | 0.014 |
| V4_distractor | pos | no_shift | 0.991 | 7.83 | 0 | 216 | 0.014 |
| V4_distractor | pos | shift | 0.093 | -3.83 | 0.907 | 216 | 0.194 |
| V4_distractor | quoted | no_shift | 0.991 | 8.78 | 0 | 216 | 0.014 |
| V4_distractor | quoted | shift | 0.514 | 0.383 | 0.486 | 216 | 0.333 |
| V5_other_first | pos | no_shift | 1 | 9.01 | 0 | 144 | 0 |
| V5_other_first | pos | shift | 0.014 | -8.06 | 0.986 | 144 | 0.028 |
| V5_other_first | quoted | no_shift | 0.965 | 5.89 | 0 | 144 | 0.069 |
| V5_other_first | quoted | shift | 0.451 | -0.51 | 0.549 | 144 | 0.097 |
| V6_subject_first | pos | no_shift | 1 | 9.59 | 0 | 144 | 0 |
| V6_subject_first | pos | shift | 0.021 | -7.63 | 0.979 | 144 | 0.042 |
| V6_subject_first | quoted | no_shift | 0.979 | 7.53 | 0 | 144 | 0.042 |
| V6_subject_first | quoted | shift | 0.569 | 0.683 | 0.431 | 144 | 0.111 |


## 7. Answer-bias calibration (exploratory)

Dev balanced accuracy (all parameters fitted on train; original routes unchanged):

| condition | biascorr_combined | biascorr_diff | biascorr_same | combined | logistic | raw_diff | raw_same |
|---|---|---|---|---|---|---|---|
| granite2b_fewshot4 | 0.562 | 0.465 | 0.569 | 0.5 | 0.514 | 0.5 | 0.5 |
| granite2b_zeroshot | 0.743 | 0.521 | 0.694 | 0.514 | 0.681 | 0.5 | 0.604 |
| granite8b_fewshot4 | 0.653 | 0.674 | 0.639 | 0.667 | 0.674 | 0.604 | 0.632 |
| granite8b_zeroshot | 0.722 | 0.667 | 0.653 | 0.757 | 0.729 | 0.597 | 0.549 |
| mistral7b_fewshot4 | 0.771 | 0.75 | 0.764 | 0.507 | 0.778 | 0.646 | 0.5 |
| mistral7b_zeroshot | 0.757 | 0.757 | 0.611 | 0.597 | 0.771 | 0.5 | 0.514 |

Recency challenge (dev), same frozen calibrators:

| condition | eval_set | biascorr_combined | biascorr_diff | biascorr_same | combined | logistic | raw_diff | raw_same |
|---|---|---|---|---|---|---|---|---|
| granite2b_fewshot4 | recency_dev | 0.538 | 0.517 | 0.535 | 0.5 | 0.524 | 0.5 | 0.503 |
| granite2b_fewshot4 | recency_dev_shift_target_is_last=0 | 0.646 | 0.556 | 0.632 | 0.5 | 0.618 | 0.5 | 0.507 |
| granite2b_fewshot4 | recency_dev_shift_target_is_last=1 | 0.431 | 0.479 | 0.438 | 0.5 | 0.431 | 0.5 | 0.5 |
| granite2b_zeroshot | recency_dev | 0.729 | 0.556 | 0.688 | 0.51 | 0.726 | 0.5 | 0.618 |
| granite2b_zeroshot | recency_dev_shift_target_is_last=0 | 0.785 | 0.646 | 0.715 | 0.521 | 0.826 | 0.5 | 0.66 |
| granite2b_zeroshot | recency_dev_shift_target_is_last=1 | 0.674 | 0.465 | 0.66 | 0.5 | 0.625 | 0.5 | 0.576 |
| granite8b_fewshot4 | recency_dev | 0.681 | 0.694 | 0.66 | 0.67 | 0.684 | 0.642 | 0.635 |
| granite8b_fewshot4 | recency_dev_shift_target_is_last=0 | 0.778 | 0.75 | 0.743 | 0.75 | 0.778 | 0.681 | 0.736 |
| granite8b_fewshot4 | recency_dev_shift_target_is_last=1 | 0.583 | 0.639 | 0.576 | 0.59 | 0.59 | 0.604 | 0.535 |
| granite8b_zeroshot | recency_dev | 0.743 | 0.67 | 0.66 | 0.764 | 0.722 | 0.622 | 0.608 |
| granite8b_zeroshot | recency_dev_shift_target_is_last=0 | 0.771 | 0.715 | 0.681 | 0.778 | 0.75 | 0.667 | 0.646 |
| granite8b_zeroshot | recency_dev_shift_target_is_last=1 | 0.715 | 0.625 | 0.639 | 0.75 | 0.694 | 0.576 | 0.569 |
| mistral7b_fewshot4 | recency_dev | 0.816 | 0.774 | 0.809 | 0.535 | 0.809 | 0.722 | 0.5 |
| mistral7b_fewshot4 | recency_dev_shift_target_is_last=0 | 0.951 | 0.924 | 0.84 | 0.562 | 0.938 | 0.819 | 0.5 |
| mistral7b_fewshot4 | recency_dev_shift_target_is_last=1 | 0.681 | 0.625 | 0.778 | 0.507 | 0.681 | 0.625 | 0.5 |
| mistral7b_zeroshot | recency_dev | 0.781 | 0.743 | 0.615 | 0.622 | 0.771 | 0.507 | 0.521 |
| mistral7b_zeroshot | recency_dev_shift_target_is_last=0 | 0.889 | 0.785 | 0.681 | 0.708 | 0.861 | 0.514 | 0.528 |
| mistral7b_zeroshot | recency_dev_shift_target_is_last=1 | 0.674 | 0.701 | 0.549 | 0.535 | 0.681 | 0.5 | 0.514 |

![calibration](figures/calibration_balacc.png)


## 8. Cross-layer / cross-prompt representations (exploratory)

Frozen readout applied across prompts (dev):

| transfer | pair_acc | story_auroc |
|---|---|---|
| granite2b|frozen_readout_fewshot4->zeroshot | 1 | 0.976 |
| granite2b|frozen_readout_zeroshot->fewshot4 | 1 | 0.999 |
| mistral7b|frozen_readout_fewshot4->zeroshot | 1 | 0.939 |
| mistral7b|frozen_readout_zeroshot->fewshot4 | 1 | 0.986 |

![xlayer_granite2b_fewshot4](figures/xlayer_granite2b_fewshot4.png)

![xlayer_granite2b_zeroshot](figures/xlayer_granite2b_zeroshot.png)

![xlayer_granite8b_fewshot4](figures/xlayer_granite8b_fewshot4.png)

![xlayer_granite8b_zeroshot](figures/xlayer_granite8b_zeroshot.png)

![xlayer_mistral7b_fewshot4](figures/xlayer_mistral7b_fewshot4.png)

![xlayer_mistral7b_zeroshot](figures/xlayer_mistral7b_zeroshot.png)

![xprompt_granite2b](figures/xprompt_granite2b.png)

![xprompt_granite8b](figures/xprompt_granite8b.png)

![xprompt_mistral7b](figures/xprompt_mistral7b.png)

![shift_order_overlap](figures/shift_order_overlap.png)

![identity_granite2b_fewshot4](figures/identity_granite2b_fewshot4.png)

![identity_granite2b_zeroshot](figures/identity_granite2b_zeroshot.png)

![identity_granite8b_fewshot4](figures/identity_granite8b_fewshot4.png)

![identity_granite8b_zeroshot](figures/identity_granite8b_zeroshot.png)

![identity_mistral7b_fewshot4](figures/identity_mistral7b_fewshot4.png)

![identity_mistral7b_zeroshot](figures/identity_mistral7b_zeroshot.png)


## 9. Zacks natural transfer (exploratory, parser-only)

**EXPLORATORY, PARSER-ONLY (spaCy); no human review of subject spans.** Corpus: 757 clauses, stories {'A': 178, 'B': 192, 'C': 172, 'D': 215}; inclusion {'behavior_only': 195, 'eligible': 558, 'exclude': 4}; subject types {'descriptive': 100, 'implied': 195, 'named': 184, 'pronominal': 278}.


**granite2b** behaviour vs human CharacterNew (goal_x vs Goal):

| subset | question | n | pos | auroc | ap | bal_acc | pred_pos | mass |
|---|---|---|---|---|---|---|---|---|
| with_pred | diff | 753 | 225 | 0.706 | 0.436 | 0.542 | 0.896 | 1 |
| with_pred | goal_x | 753 | 167 | 0.473 | 0.217 | 0.476 | 0.606 | 1 |
| with_pred | same | 753 | 225 | 0.793 | 0.583 | 0.72 | 0.518 | 1 |
| with_pred | team | 753 | 225 | 0.78 | 0.494 | 0.749 | 0.473 | 1 |
| with_pred | team_ctx3 | 753 | 225 | 0.745 | 0.477 | 0.696 | 0.538 | 1 |
| eligible | diff | 558 | 220 | 0.719 | 0.553 | 0.541 | 0.905 | 1 |
| eligible | goal_x | 558 | 152 | 0.508 | 0.289 | 0.503 | 0.556 | 1 |
| eligible | same | 558 | 220 | 0.771 | 0.646 | 0.691 | 0.591 | 1 |
| eligible | team | 558 | 220 | 0.783 | 0.595 | 0.758 | 0.511 | 1 |
| eligible | team_ctx3 | 558 | 220 | 0.749 | 0.579 | 0.698 | 0.573 | 1 |

Frozen synthetic readout: {"with_pred": {"auroc_CharacterNew": 0.852, "auroc_Goal": 0.677, "corr_with_diff_answer": 0.295}, "eligible": {"auroc_CharacterNew": 0.824, "auroc_Goal": 0.626, "corr_with_diff_answer": 0.338}}

Lexical/context baselines (AUROC for CharacterNew): {"with_pred": {"subject_named": 0.782, "subject_implied(neg)": 0.669, "has_capitalized_name": 0.594, "starts_sentence": 0.744, "begins_raymond": 0.662, "parser_different_named": 0.56}, "eligible": {"subject_named": 0.769, "subject_implied(neg)": 0.5, "has_capitalized_name": 0.583, "starts_sentence": 0.654, "begins_raymond": 0.655, "parser_different_named": 0.559}}

Frozen ablation vs 50 rotated controls (class-balanced correct-answer margin; item bootstrap within story×class):

| endpoint | D_balanced | ci95 | loso_min | loso_max | n |
|---|---|---|---|---|---|
| diff|margin | 0.0153 | [+0.008, +0.023] | 0.0133 | 0.0166 | 558 |
| diff|ro_margin | 0.0626 | [+0.050, +0.074] | 0.055 | 0.0701 | 558 |
| goal_x|margin | -0.00942 | [-0.018, -0.001] | -0.0119 | -0.00494 | 558 |
| same|margin | 0.0468 | [+0.034, +0.059] | 0.0369 | 0.0605 | 558 |
| team|margin | 0.0727 | [+0.058, +0.089] | 0.0662 | 0.0764 | 558 |

Projection range pre -1.20..1.78, post 0.24..0.24

**mistral7b** behaviour vs human CharacterNew (goal_x vs Goal):

| subset | question | n | pos | auroc | ap | bal_acc | pred_pos | mass |
|---|---|---|---|---|---|---|---|---|
| with_pred | diff | 753 | 225 | 0.854 | 0.677 | 0.627 | 0.813 | 1 |
| with_pred | goal_x | 753 | 167 | 0.602 | 0.308 | 0.553 | 0.768 | 1 |
| with_pred | same | 753 | 225 | 0.72 | 0.496 | 0.534 | 0.0412 | 1 |
| with_pred | team | 753 | 225 | 0.823 | 0.64 | 0.658 | 0.742 | 1 |
| with_pred | team_ctx3 | 753 | 225 | 0.794 | 0.586 | 0.653 | 0.745 | 1 |
| eligible | diff | 558 | 220 | 0.828 | 0.722 | 0.598 | 0.873 | 1 |
| eligible | goal_x | 558 | 152 | 0.622 | 0.381 | 0.574 | 0.754 | 1 |
| eligible | same | 558 | 220 | 0.696 | 0.567 | 0.53 | 0.0502 | 1 |
| eligible | team | 558 | 220 | 0.796 | 0.686 | 0.636 | 0.799 | 1 |
| eligible | team_ctx3 | 558 | 220 | 0.765 | 0.639 | 0.626 | 0.806 | 1 |

Frozen synthetic readout: {"with_pred": {"auroc_CharacterNew": 0.683, "auroc_Goal": 0.55, "corr_with_diff_answer": 0.342}, "eligible": {"auroc_CharacterNew": 0.662, "auroc_Goal": 0.517, "corr_with_diff_answer": 0.281}}

Lexical/context baselines (AUROC for CharacterNew): {"with_pred": {"subject_named": 0.782, "subject_implied(neg)": 0.669, "has_capitalized_name": 0.594, "starts_sentence": 0.744, "begins_raymond": 0.662, "parser_different_named": 0.56}, "eligible": {"subject_named": 0.769, "subject_implied(neg)": 0.5, "has_capitalized_name": 0.583, "starts_sentence": 0.654, "begins_raymond": 0.655, "parser_different_named": 0.559}}

Frozen ablation vs 50 rotated controls (class-balanced correct-answer margin; item bootstrap within story×class):

| endpoint | D_balanced | ci95 | loso_min | loso_max | n |
|---|---|---|---|---|---|
| diff|margin | 0.0293 | [+0.017, +0.042] | 0.0225 | 0.0355 | 558 |
| diff|ro_margin | 0.144 | [+0.112, +0.175] | 0.125 | 0.167 | 558 |
| goal_x|margin | 0.00566 | [-0.009, +0.020] | 0.00122 | 0.00952 | 558 |
| same|margin | 0.02 | [+0.007, +0.034] | 0.0141 | 0.0265 | 558 |
| team|margin | 0.0267 | [+0.015, +0.039] | 0.0241 | 0.0314 | 558 |

Projection range pre -1.00..1.09, post -0.04..-0.04

**granite8b** behaviour vs human CharacterNew (goal_x vs Goal):

| subset | question | n | pos | auroc | ap | bal_acc | pred_pos | mass |
|---|---|---|---|---|---|---|---|---|
| with_pred | diff | 753 | 225 | 0.863 | 0.736 | 0.727 | 0.624 | 0.999 |
| with_pred | goal_x | 753 | 167 | 0.608 | 0.288 | 0.564 | 0.235 | 1 |
| with_pred | same | 753 | 225 | 0.76 | 0.525 | 0.636 | 0.227 | 0.999 |
| with_pred | team | 753 | 225 | 0.827 | 0.623 | 0.75 | 0.481 | 1 |
| with_pred | team_ctx3 | 753 | 225 | 0.775 | 0.553 | 0.706 | 0.471 | 1 |
| eligible | diff | 558 | 220 | 0.849 | 0.775 | 0.703 | 0.699 | 0.999 |
| eligible | goal_x | 558 | 152 | 0.639 | 0.367 | 0.58 | 0.226 | 1 |
| eligible | same | 558 | 220 | 0.754 | 0.603 | 0.632 | 0.258 | 0.999 |
| eligible | team | 558 | 220 | 0.81 | 0.688 | 0.732 | 0.547 | 1 |
| eligible | team_ctx3 | 558 | 220 | 0.773 | 0.651 | 0.709 | 0.502 | 1 |

Frozen synthetic readout: {"with_pred": {"auroc_CharacterNew": 0.833, "auroc_Goal": 0.693, "corr_with_diff_answer": 0.413}, "eligible": {"auroc_CharacterNew": 0.802, "auroc_Goal": 0.654, "corr_with_diff_answer": 0.429}}

Lexical/context baselines (AUROC for CharacterNew): {"with_pred": {"subject_named": 0.782, "subject_implied(neg)": 0.669, "has_capitalized_name": 0.594, "starts_sentence": 0.744, "begins_raymond": 0.662, "parser_different_named": 0.56}, "eligible": {"subject_named": 0.769, "subject_implied(neg)": 0.5, "has_capitalized_name": 0.583, "starts_sentence": 0.654, "begins_raymond": 0.655, "parser_different_named": 0.559}}

Frozen ablation vs 50 rotated controls (class-balanced correct-answer margin; item bootstrap within story×class):

| endpoint | D_balanced | ci95 | loso_min | loso_max | n |
|---|---|---|---|---|---|
| diff|margin | 0.234 | [+0.189, +0.278] | 0.206 | 0.268 | 558 |
| diff|ro_margin | 0.0698 | [+0.059, +0.081] | 0.0639 | 0.0765 | 558 |
| goal_x|margin | 0.00407 | [-0.007, +0.015] | -0.000883 | 0.0132 | 558 |
| same|margin | 0.0834 | [+0.064, +0.103] | 0.076 | 0.101 | 558 |
| team|margin | 0.418 | [+0.349, +0.488] | 0.354 | 0.457 | 558 |

Projection range pre -2.52..3.87, post 1.24..1.24


## 10. Numerical stability verification


**granite2b** at its Study-B site, 20 train stories, reference = FP32 batch size 1. Null edits (self-patch, identical input, zero steer) non-zero in: none (all exactly 0 in every method).

| endpoint | method | learned_err_mean | learned_err_sd | max_abs_err | fp32_learned_effect_mean_abs | contrast_err_mean | contrast_corr_fp32 |
|---|---|---|---|---|---|---|---|
| d_s | batched (production) | 0.0205 | 0.0918 | 0.201 | 0.125 | 0.0363 | 0.833 |
| d_s | batched, reversed order | 0.0205 | 0.0918 | 0.201 | 0.125 | 0.0363 | 0.833 |
| d_s | batch size 1 (bf16) | -0.0071 | 0.0971 | 0.274 | 0.125 | -0.0188 | 0.907 |
| d_readout | batched (production) | 0.00419 | 0.0347 | 0.104 | 0.947 | 0.00579 | 0.999 |
| d_readout | batched, reversed order | 0.00419 | 0.0347 | 0.104 | 0.947 | 0.00579 | 0.999 |
| d_readout | batch size 1 (bf16) | 0.0109 | 0.0437 | 0.0933 | 0.947 | 0.0172 | 1 |

**mistral7b** at its Study-B site, 20 train stories, reference = FP32 batch size 1. Null edits (self-patch, identical input, zero steer) non-zero in: none (all exactly 0 in every method).

| endpoint | method | learned_err_mean | learned_err_sd | max_abs_err | fp32_learned_effect_mean_abs | contrast_err_mean | contrast_corr_fp32 |
|---|---|---|---|---|---|---|---|
| d_s | batched (production) | -0.0156 | 0.143 | 0.351 | 0.29 | 0.00533 | 0.984 |
| d_s | batched, reversed order | -0.0156 | 0.143 | 0.351 | 0.29 | 0.00533 | 0.984 |
| d_s | batch size 1 (bf16) | 0.00171 | 0.194 | 0.616 | 0.29 | -0.0112 | 0.975 |
| d_readout | batched (production) | 0.0178 | 0.0932 | 0.213 | 3.91 | 0.0402 | 1 |
| d_readout | batched, reversed order | 0.0178 | 0.0932 | 0.213 | 3.91 | 0.0402 | 1 |
| d_readout | batch size 1 (bf16) | 0.0321 | 0.136 | 0.249 | 3.91 | 0.0234 | 1 |

FP32 vs bf16 rerun of the granite-2B B13 behavioural intervention:

| endpoint | bf16 | fp32 |
|---|---|---|
| diff | +0.078 [+0.039, +0.119] | +0.090 [+0.053, +0.132] |
| same | +0.354 [+0.217, +0.477] | +0.354 [+0.216, +0.469] |
| team | +0.766 [+0.663, +0.874] | +0.765 [+0.666, +0.867] |
| readout | +1.282 [+0.997, +1.582] | +1.281 [+0.995, +1.585] |
| PRIMARY | +0.216 [+0.153, +0.276] | +0.222 [+0.160, +0.276] |


## 11. Strongest supported findings and competing explanations

_Hand-written; last edited 2026-12-18 02:00. Reflects only results on disk at that time; numbers in sections 1–10 above are regenerated automatically and take precedence._

### Completed, protocol-level (dev; confirmation set untouched)
1. **No model passes the behavioural gate.** All six conditions route *graded* or *weak*: the Yes−No gap ranks shift above no-shift, but answer bias dominates (dev balanced accuracy 0.50–0.65). Phi-4 not triggered: no model is weak in every condition.
2. **Every model represents the shift internally.** The frozen downstream readout passes its gate in all six conditions (72/72 dev pairs, AUROC 0.986–1.0). It also transfers across prompt formats (four-shot ↔ zero-shot pair accuracy 1.0).
3. **PRIMARY Study-B contrast (granite-2B zero-shot, B13):** mean-ablating the learned shift direction at the target subject lowers the frozen-readout gap by **D = +1.28 [0.99, 1.58]** compared with size-matched rotated controls. It beats all 200 random draws, and beats shuffled-label directions by +0.87 [0.68, 1.07]. At the anchor B10 the effect is +0.43 [0.29, 0.59]. Ablating the order direction gives ≈0; the order-residualised shift direction keeps most of the effect (+1.06).

4a. **The direction matters for behaviour too (granite-2B zs, B13; PRIMARY behavioural contrast).** The same edit lowers the signed answer gap, averaged over the two wordings, by **D = +0.216 [0.153, 0.276]** compared with rotated controls; every leave-one-construction-out estimate falls between 0.20 and 0.24. By wording: team +0.77, same +0.35, diff +0.08. Steering is monotone. Specificity is imperfect: the edit also lowers the 'is X mentioned' control margin by 0.11, though not the tense controls.
4b. **Cross-model and cross-prompt replication of the readout effect:** granite-2B four-shot B15 +2.33 [2.03, 2.62] (36% of G); Mistral zs B13 +5.79 [5.08, 6.54] (54%); Mistral fs B13 +5.29 [4.62, 6.01] (54%); granite-8B zs B13 +1.24 [1.06, 1.43] (21%); granite-8B fs B13 +2.35 [1.77, 2.97] (27%). Order ablation ≈0 and the order-residualised direction keeps the effect in every model. The anchors are weaker in every condition: Mistral zs B8 +1.12, Mistral fs B8 +0.81, granite-8B zs B10 +0.60, granite-2B zs B10 +0.43, granite-2B fs B10 +0.49. All six readout conditions are complete. Selected sites converge on B13–B15 across models.

4c. **Mistral zs behavioural intervention (primary behavioural model, behaviour-selected site B10).** Primary mean-of-wordings D vs rotated +1.32 [1.03, 1.65], positive in every leave-one-construction-out fold. By wording: diff +1.90 (49% of its G), team +3.30, same +0.75. The same edits move the readout +2.43. Selectivity is good: the learned-minus-rotated change on the target questions is 0.95 (diff) and 1.65 (team), against 0.10 (mentioned), −0.12 (tense) and 0.27 (tense_future) on the controls. This is about 6× the granite-2B zs behavioural effect (+0.22) and far above bf16 per-story noise. 
4d. **granite-8B zs behavioural, B13 (selected for both readout and behaviour).** Primary +0.64 [0.47, 0.79], positive in every leave-one-construction-out fold. This condition has the cleanest selectivity: the target questions move 0.29–0.39 beyond random edits, the four control questions 0.00–0.05. **Mistral zs at B13 (the readout site):** primary +0.38 [0.26, 0.52] while the same edits remove 54% of the readout gap. This is a dissociation: Mistral's answers depend more on the direction at B10 than at B13, so the frozen readout's sensitivity profile and the behavioural pathway are not identical.

4e. **granite-2B fs behavioural (B15): null, uninformative.** D +0.03 [−0.01, 0.07] while the readout moves +2.33. This model's four-shot answers do not distinguish shift from no-shift (clean G ≈0), so there is nothing to remove. It is a readout-without-behaviour case, not evidence against use.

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

10. **Identity accessibility (v2, exploratory).** The previous character's identity is linearly decodable at the end of the prior clause (0.82–0.93). It is not decodable at the target subject token in shift stories: at B13, granite-2B 0.42–0.49, Mistral 0.43–0.67, granite-8B zs 0.61 (chance 0.5). The exception is granite-8B four-shot (0.87). Together with the retrieval failure (6), this favours a same/different comparison signal at the subject over an explicit, readable previous-subject register.

### Competing explanations still open
- **The readout may be lexical, not "character continuity".** In this design the shift label is confounded with which name occupies the target subject relative to the prior subject. The rename_both diagnostic (A = +2.29 granite-2B) shows that name identity strongly affects the readout (identity v2: prior identity is mostly not decodable at the subject token, so a 'same-token match' detector remains a live alternative). Order-direction ablation ≈0 and recency robustness argue against the simplest shortcuts, but not against a "same-token-as-the-prior-subject" match detector. Testing this needs coreference via pronouns or descriptions, which the Zacks natural set partly provides.
- **Behavioural effect sizes vs numerical noise: resolved.** The FP32 rerun of granite-2B zs B13 reproduces the bf16 result: primary +0.222 [0.16, 0.28] vs +0.216 [0.15, 0.28], with per-wording and readout effects equal to two decimals. Mistral zs (+1.32) and granite-8B zs (+0.64) are far above noise in any case.
- **Mean ablation vs. swap.** The 22% figure measures how much a mean-ablation removes, which is less than what a swap moves. It does not mean 78% of the information lies elsewhere.
- **Retrieval-question wording.** "Subject of the immediately preceding clause" could be read as referring to the target clause itself. The quoted wording mostly removes that reading and the models still fail, but the failure is milder there (26–57%).

### Unsupported or untested
- No claim yet about behavioural interventions in the four-shot conditions (granite-2B fs bsite resume queued; Mistral fs behaviour site selected B10 with its intervention running; granite-8B fs behaviour patching continues until ~11:00. Mistral fs asite intervention ~9 h, in resume chains), nor about any sealed result. 

## 12. Recommended next experiments (ranked by information value)
1. **Retrieval-scaffolded behaviour.** Make the model state both subjects before answering (chain: name the previous subject, then the current subject, then answer), or give the previous subject explicitly. If accuracy recovers, the behavioural failure is retrieval, not shift detection. Cheap; all three models.
2. **Pronoun/description coreference stimuli** (new train/dev family, sealed untouched), to separate "same referent" from "same name token" in the readout and the interventions.
3. **Answer-pathway localisation for recency:** patch the target-subject site vs. the question tokens, to find where recency enters the answer but not the readout.
4. **Cross-model intervention replication** (granite-8B, Mistral): same frozen protocol; these runs are mostly in the queue.
5. **Freeze a calibrated decision rule on train/dev** (bias-corrected combined score) as a secondary behavioural endpoint *before* the confirmation lock, if the researchers want one. It must be pre-registered: no post-hoc use on sealed data.
6. Zacks with human-checked subject spans; parser-only results are exploratory.
