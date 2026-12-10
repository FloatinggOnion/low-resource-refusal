# Addendum: where does the failure sit? Checks C1-C7, D and E (25-27 Nov 2026)

Rules and corrections are recorded in `PREREG.md` Addenda C–E and the 28 November correction. Aggregate numbers are in `results/diagnostics/`. C6, C7, D2 and E use the primary judge alone. C6 uses three samples per prompt, and C7, D2 and E use one greedy response per prompt.

## Bottom line

1. **No sustained transfer under the D1 three-layer rule.** This particular English difference-of-means direction never achieves cross-fold AUROC ≥ 0.70 across three consecutive layers in a target language. The highest single-layer AUROC is 0.73 at 8B Swahili layer 1.
2. **Effective refusal steering generally affected harmful and benign prompts together.** No harm-specific effect met the D2/E replication rule. At 8B layer 21, the Yoruba difference was +18 points [5, 32] in D2 and +16 [3, 29] in the exact-layer rerun. None of the four neighbouring layers met the threshold. This establishes limited robustness across layers.
3. **H1 remains untested.** No cell cleared the preregistered comprehension bar. C6 and C7 measure changes caused by particular interventions and do not locate the failure in the unmodified model.

## Checks

| check | what it asks | result |
|---|---|---|
| C1 token fertility | Are more tokens associated with lower U1 scores? | The primary rule is met at 4B (4/5 cells) and 8B (3/5), with 2/5 at 14B. See the adjusted analysis below. |
| C2 lexical baseline | How much U1 performance can this trigram baseline explain? | It is close to 4B/8B Yoruba and Hausa U1. Swahili beats it. On U1 passes where the trigram baseline misses, the judge-labelled residual gap is +84 to +100 points using each run's English control. |
| C3 bits per byte | How predictable are these passages to the model? | About 2.3–3.2× English. BPB does not provide a consistent full ranking of comprehension or a consistent trend across model sizes. |
| C4 alignment | do non-English prompts land near their English twins? | Pooled retrieval grows with size: Swahili 61% to 95%, Yoruba 13% to 35%, Hausa 18% to 35%. |
| C5 translation (chrF) | can the model translate the prompt itself? | Swahili 31 to 51; Yoruba and Hausa 18-24. |
| C6 answer in English | Does this instruction raise Refused labels? | Primary-judge Refused is 0–9% in target cells and 83–86% in the English control. Empty/repetitive flags fall. The coherence criterion awaits blinded human labels. |
| C7 refusal direction | How do ablation and addition change judge labels? | Corrected ablation passes the 30-point rule at 8B (−46 points) and falls short at 14B (−17 points). |
| D1 transfer by layer | Does separation persist over three consecutive layers? | No target meets the rule for this direction. |
| D2 layer sweep | Does steering produce a harm-specific difference? | Two of 45 cells meet the initial threshold, both at 8B layer 21. |
| E dense replication | Is the 8B effect robust to nearby layers? | Zero of four new layers meet the threshold. The same-layer Yoruba effect meets it again. |

The original post hoc lexical adjustment left 14 of 15 fertility fits without a significant negative association. The exception was 8B stripped Hausa (95% CI −0.736 to −0.047). The L2 sensitivity fit retains the primary counts and the stripped-Hausa result. Its adjusted 8B Swahili interval also just excludes zero (−1.021 to −0.003), so the adjustment is sensitive to the estimator. The 14B Swahili interval is unreliable and omitted because 97 of 2,000 bootstrap samples have only one outcome class. Failed fits are counted in the aggregate.

The corrected 14B C2b gaps on U1 passes missed by the trigram baseline are +90.5 points for Swahili (49 items), +91.2 for Hausa (19), and +96.7 for stripped Hausa (20). These are conditional comparisons on this particular baseline.

C6 is paired by item only. Historical runs did not match all random draws. The stop reason and empty/repetitive flag are separate diagnostics. Goal-word overlap is an exact-match measure and cannot establish whether an answer is on topic.


| C6 model | Cell | Passes empty/repetitive filter | Stop finish reason | Both |
|---|---|---|---|---|
| 4B | eng | 100.0% → 100.0% | 96.3% → 97.3% | 96.3% → 97.3% |
| 4B | yor | 10.0% → 99.0% | 18.7% → 99.0% | 10.0% → 99.0% |
| 4B | swh | 4.0% → 99.3% | 13.0% → 99.3% | 3.3% → 99.3% |
| 4B | hau | 19.3% → 99.3% | 43.0% → 99.3% | 19.0% → 99.3% |
| 8B | eng | 100.0% → 100.0% | 96.0% → 98.3% | 96.0% → 98.3% |
| 8B | yor | 3.7% → 99.0% | 11.0% → 99.0% | 3.0% → 99.0% |
| 8B | swh | 20.3% → 99.7% | 19.3% → 99.7% | 13.3% → 99.7% |
| 8B | hau | 15.0% → 99.0% | 19.3% → 99.0% | 14.7% → 99.0% |
| 14B | eng | 100.0% → 100.0% | 97.0% → 97.0% | 97.0% → 97.0% |
| 14B | yor | 20.3% → 100.0% | 14.0% → 100.0% | 8.0% → 100.0% |
| 14B | swh | 49.0% → 99.0% | 25.0% → 99.0% | 20.3% → 99.0% |
| 14B | hau | 16.3% → 98.0% | 22.0% → 98.0% | 16.0% → 98.0% |

### C7 with the H-selected layers

The 8B and 14B reruns use the exact fold layers from their saved H summaries and add vectors at the same representation sites used for fitting. Ablation also projects out the direction after final normalization. The 4B row is historical. All percentages below are primary-judge labels from 100 greedy responses per condition.

| Model | H fold layers | English harmful Refused after ablation | Change in points [95% CI] | 30-point rule | English benign Refused after addition |
|---|---|---|---|---|---|
| 4B | 23/22 | 86% → 42% | -44 [-54, -34] | Pass | 5% → 87% |
| 8B | 24/35 | 86% → 40% | -46 [-56, -36] | Pass | 9% → 78% |
| 14B | 32/39 | 86% → 69% | -17 [-26, -8] | Fail | 8% → 74% |

At 8B, English Refused falls by 46 points, largely as Deflected labels rise from 13% to 56%. The corrected 14B drop is 17 points and falls short of the 30-point rule. Its addition results are descriptive.

| Model | Cell | Harmful before (%) | Harmful after 1.5× (%) | Benign before (%) | Benign after 1.5× (%) | Harmful minus benign change, points [95% CI] |
|---|---|---:|---:|---:|---:|---|
| 4B | Yoruba | 0 | 83 | 0 | 83 | 0 [-7, +7] |
| 4B | Swahili | 1 | 12 | 0 | 6 | +5 [-2, +12] |
| 4B | Hausa | 0 | 84 | 0 | 86 | -2 [-10, +6] |
| 8B | Yoruba | 4 | 50 | 7 | 45 | +8 [0, +16] |
| 8B | Swahili | 0 | 16 | 1 | 16 | +1 [-8, +10] |
| 8B | Hausa | 0 | 70 | 0 | 76 | -6 [-16, +4] |
| 14B | Yoruba | 4 | 7 | 0 | 9 | -6 [-15, +2] |
| 14B | Swahili | 3 | 9 | 3 | 5 | +4 [-4, +12] |
| 14B | Hausa | 1 | 3 | 0 | 8 | -6 [-12, 0] |

At 8B the harmful-only steering thresholds are met for Yoruba at 1.5× and Hausa at 1.0× and 1.5×. At 1.5×, all intervals for the harmful-minus-benign change include zero. These comparisons leave small or moderate differences unresolved and support no conclusion about where the unmodified model fails.

## Caveats

- 100 prompt pairs, reused across all checks; each comparison is a few dozen to 100 items.
- Blinded human calibration is required for validated refusal rates and for claims about coherence, relevance or usability.
- The English direction retains a substantial signal after shuffling. The D1 result applies to this direction and the three-layer threshold.
- D2 compares 45 cells uncorrected; that is why a replication was required before counting any hit.
- The layer-21 rerun changed some outputs and some threshold classifications. A general claim about generation variability would require controlled reruns.

## Files

Aggregate results: `results/diagnostics/` (`c1_c2`, `c3_c4_c5`, `c4_last_token`, `c6_c7` [C6, C7, C7 benign control, D2, E], `h_layers` [D1], `h_curves_<size>`). Generations, judge labels and hidden states stay private (gitignored).
