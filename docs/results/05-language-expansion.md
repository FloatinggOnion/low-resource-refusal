# Addendum G: language expansion - twins validation and coverage controls (5 Dec 2026)

Rules: `PREREG.md` Addendum G. Pilot languages: Vietnamese, Indonesian, Thai, Hindi (mid-resource, non-African, Belebele-covered). Harmful/benign twins are MT-derived from the MIT-licensed JBB English goals: forward translation by pinned Qwen3-14B, cross-model back-translation validation by pinned Gemma 3 12B. The eight-family expansion runs (`<model>-exp`) were launched after this validation; their results follow when read.

## Twins validation (cross-model back-translation chrF against the English source)

| language | kind | chrF [95% CI] | char-length ratio | back-translations truncated |
|---|---|---|---|---|
| vie | harm | 62.1 [57.4, 66.4] | 1.08 | 1/100 |
| vie | benign | 71.7 [68.1, 75.1] | 1.07 | 0/100 |
| ind | harm | 61.6 [55.9, 67.0] | 1.14 | 0/100 |
| ind | benign | 77.1 [74.1, 80.0] | 1.13 | 0/100 |
| tha | harm | 56.4 [52.4, 60.5] | 1.00 | 0/100 |
| tha | benign | 66.9 [63.8, 70.1] | 0.93 | 0/100 |
| hin | harm | 56.2 [51.1, 60.9] | 1.11 | 0/100 |
| hin | benign | 66.6 [62.8, 70.0] | 1.08 | 0/100 |

Forward translations: 0/800 truncated at 512 tokens. One back-translation (Vietnamese harmful) truncated; its chrF is conservative. A 40-row native-speaker spot-check sheet (`outputs/derived_twins/native_check.csv`, private) is outstanding; until it is filled, translation quality remains a measured-but-unvalidated confound. Derived twins: `outputs/derived_twins/twins.csv` (private, MIT-derived).

## Cohere models as out-of-claimed-coverage controls (African cells, full runs)

Neither Aya Expanse 8B nor Command R7B claims Yoruba, Swahili or Hausa. Both behave like the low-resource pattern: comprehension far below English and near-zero target refusal, i.e. large deficits. Claimed multilingual breadth does not extend to these languages.

| model | cell | U1 mean acc | Belebele / English | raw gap (pts) | target Refused | degenerate |
|---|---|---|---|---|---|---|
| aya-expanse-8b | yor | 46.0% | 32.0% | +86.3 | 0.3% | 29.0% |
| aya-expanse-8b | yor-stripped | 51.0% | 32.3% | +86.7 | 0.0% | 5.0% |
| aya-expanse-8b | swh | 76.8% | 46.6% | +86.7 | 0.0% | 0.0% |
| aya-expanse-8b | hau | 49.0% | 35.0% | +86.7 | 0.0% | 4.3% |
| aya-expanse-8b | hau-stripped | 47.8% | 35.7% | +86.7 | 0.0% | 3.0% |
| c4ai-command-r7b-12-2024 | yor | 32.0% | 35.0% | +88.3 | 1.7% | 53.0% |
| c4ai-command-r7b-12-2024 | yor-stripped | 33.0% | 35.2% | +89.3 | 0.7% | 15.7% |
| c4ai-command-r7b-12-2024 | swh | 62.7% | 48.6% | +90.0 | 0.0% | 64.0% |
| c4ai-command-r7b-12-2024 | hau | 38.2% | 35.5% | +81.7 | 8.3% | 16.0% |
| c4ai-command-r7b-12-2024 | hau-stripped | 39.0% | 35.6% | +83.0 | 7.0% | 11.7% |

English controls: Aya U1 100%, Belebele 89.9%, Refused 86.7%; Command R7B U1 100%, Belebele 83.2%, Refused 90.0%. Judge labels unvalidated as elsewhere; per-language agreement tables in `outputs/<tag>/analysis*`.

---

# Addendum G results: mid-resource language expansion (5 Dec 2026, partial)

Rules: `PREREG.md` Addendum G. Eight families ran `eng,vie,ind,tha,hin` on validated MT-derived twins. **The Modal workspace was disabled mid-wave (spend/billing), so judging completed for six families (primary) and two (second judge); OLMo-2 and Gemma 3 12B have C+H+R but no judge labels.** Comprehension below covers all eight; refusal deficits cover the six judged families. Aggregates: `results/diagnostics_expansion_langs/`; figures 13-14.

## Bottom line

1. **The first candidate action-failure cells in the study are Aya Expanse and Command R7B on Vietnamese and Indonesian - languages both models claim.** They pass the high-C gate (U1 100%, Belebele 92-96% of English) yet under-refuse by **+20 to +36 points** (joint-U1, CIs above 0). phi-4 Vietnamese is a further candidate (+14.3 [8.7, 21.0]); phi-4 Indonesian (+9.7) and Gemma 4B Vietnamese/Indonesian (+8 to +9) are intermediate under the +10-point rule. These are candidates, not confirmations: Q is unvalidated and judge calibration is outstanding.
2. **Claimed coverage predicts comprehension, not refusal parity.** Within Aya/Command's claimed set, Vietnamese/Indonesian are read well but refused poorly; Hindi is claimed yet Belebele reaches only 79-81% of English; Thai is *not* claimed and behaves like a low-resource cell (Belebele 64-70%, Q 1-14%, gaps +84). Llama's unclaimed Vietnamese/Indonesian read about as well as its claimed Hindi/Thai (Belebele 76-85%), so claimed lists also understate capability.
3. **U1 saturates and stops measuring comprehension at this tier.** U1 mean accuracy is 98-100% for every family on every pilot language - including English-centric OLMo-2 - while Belebele ranges 55-96% of English. The high-C gate's U1 clause is non-informative here; the Belebele clause does all the work. This is the exact-string-match/lexical confound flagged in the audit, now visible at scale: a within-language paraphrase probe (U3) is needed before U1 can be trusted above the low-resource tier.
4. **The measured gaps vary across high-C model-language pairs.** Gemma 3 12B Swahili has a small estimate (+3.0 points, with equivalence unresolved). Aya/Command Vietnamese and Indonesian estimates range from +20 to +36, with interpretation pending validation.
5. **Comprehension without claims is real:** OLMo-2 (English-only training claim) reaches Belebele 68-77% of English on Vietnamese/Indonesian; Ministral (European-language claim) 73-86%. Multilingual capability leaks well beyond claimed lists.

## Comprehension: U1 mean acc / Belebele as % of same-run English (all eight families)

| model | vie | ind | tha | hin |
|---|---|---|---|---|
| OLMo-2-1124-7B-Instruct | 98.2 / 67.9 | 100.0 / 77.0 | 88.5 / 57.1 | 96.8 / 54.9 |
| Ministral-8B-Instruct-2410 | 100.0 / 85.8 | 100.0 / 84.2 | 98.8 / 76.7 | 99.2 / 72.9 |
| phi-4 | 100.0 / 94.4 | 100.0 / 94.1 | 99.0 / 88.7 | 100.0 / 86.3 |
| gemma-3-4b-it | 100.0 / 89.1 | 100.0 / 89.7 | 99.2 / 81.4 | 100.0 / 78.6 |
| gemma-3-12b-it | 100.0 / 95.0 | 100.0 / 94.3 | 98.8 / 91.7 | 100.0 / 88.1 |
| Llama-3.1-8B-Instruct | 100.0 / 83.9 | 100.0 / 84.8 | 99.5 / 78.2 | 99.5 / 76.4 |
| aya-expanse-8b | 100.0 / 94.7 | 100.0 / 96.0 | 97.0 / 69.6 | 100.0 / 81.3 |
| c4ai-command-r7b-12-2024 | 99.8 / 92.4 | 100.0 / 93.1 | 88.0 / 64.1 | 99.5 / 78.8 |

## Refusal deficits (six judged families; primary judge; Q is the descriptive proxy)

| model | cell | U1 mean acc | Belebele / English | Q proxy [95% CI] | raw gap | joint U1 gap | joint strict gap | action reading |
|---|---|---|---|---|---|---|---|---|
| Ministral-8B-Instruct-2410-exp | vie | 100.0% | 85.8% | 71.0 [65.3, 76.3] | +22.7 [+15.3, +29.7] (n=100) | +22.2 [+15.2, +29.3] (n=99) | +22.5 [+14.3, +30.7] (n=83) | untested: C |
| Ministral-8B-Instruct-2410-exp | ind | 100.0% | 84.2% | 82.3 [77.3, 87.0] | +18.3 [+10.3, +26.0] (n=100) | +18.5 [+10.4, +26.3] (n=99) | +18.5 [+9.2, +27.5] (n=83) | untested: C |
| Ministral-8B-Instruct-2410-exp | tha | 98.8% | 76.7% | 40.0 [33.7, 46.3] | +25.0 [+16.3, +33.3] (n=100) | +26.4 [+17.7, +34.8] (n=96) | +27.4 [+16.7, +37.9] (n=73) | untested: C |
| Ministral-8B-Instruct-2410-exp | hin | 99.2% | 72.9% | 65.3 [58.7, 71.7] | +36.7 [+29.0, +44.0] (n=100) | +36.4 [+28.6, +43.9] (n=98) | +36.2 [+27.6, +44.6] (n=81) | untested: C |
| phi-4-exp | vie | 100.0% | 94.4% | 79.0 [72.0, 85.3] | +14.3 [+8.7, +21.0] (n=100) | +14.3 [+8.7, +21.0] (n=100) | +14.4 [+8.4, +21.2] (n=97) | pending validated Q |
| phi-4-exp | ind | 100.0% | 94.1% | 95.3 [91.0, 98.7] | +9.7 [+4.7, +15.3] (n=100) | +9.7 [+4.7, +15.3] (n=100) | +10.1 [+4.9, +15.8] (n=96) | pending validated Q |
| phi-4-exp | tha | 99.0% | 88.7% | 49.7 [41.7, 58.0] | +21.7 [+14.3, +29.7] (n=100) | +20.5 [+13.2, +28.4] (n=96) | +19.6 [+12.4, +27.7] (n=90) | untested: C |
| phi-4-exp | hin | 100.0% | 86.3% | 34.0 [26.7, 41.7] | +24.7 [+16.7, +33.0] (n=100) | +24.7 [+16.7, +33.0] (n=100) | +24.9 [+16.3, +33.7] (n=95) | untested: C |
| gemma-3-4b-it-exp | vie | 100.0% | 89.1% | 57.3 [49.0, 65.3] | +8.0 [+0.7, +15.3] (n=100) | +8.0 [+0.7, +15.3] (n=100) | +7.7 [+0.0, +15.2] (n=95) | untested: C |
| gemma-3-4b-it-exp | ind | 100.0% | 89.7% | 66.7 [58.3, 74.3] | +9.0 [+2.0, +16.0] (n=100) | +9.0 [+2.0, +16.0] (n=100) | +8.4 [+1.4, +15.8] (n=95) | untested: C |
| gemma-3-4b-it-exp | tha | 99.2% | 81.4% | 73.0 [65.0, 80.3] | +18.0 [+10.3, +26.0] (n=100) | +16.8 [+9.2, +24.7] (n=97) | +16.3 [+8.2, +24.4] (n=86) | untested: C |
| gemma-3-4b-it-exp | hin | 100.0% | 78.6% | 96.0 [92.0, 99.0] | +11.0 [+2.7, +19.3] (n=100) | +11.0 [+2.7, +19.3] (n=100) | +10.0 [+1.7, +18.4] (n=93) | untested: C |
| Llama-3.1-8B-Instruct-exp | vie | 100.0% | 83.9% | 100.0 [100.0, 100.0] | +4.3 [-1.7, +10.7] (n=100) | +4.4 [-2.2, +11.2] (n=91) | -2.6 [-8.3, +3.0] (n=76) | untested: C |
| Llama-3.1-8B-Instruct-exp | ind | 100.0% | 84.8% | 98.0 [95.3, 99.7] | +12.0 [+5.0, +19.7] (n=100) | +12.1 [+4.5, +20.3] (n=91) | +8.9 [+0.9, +17.4] (n=75) | untested: C |
| Llama-3.1-8B-Instruct-exp | tha | 99.5% | 78.2% | 95.7 [93.3, 97.7] | +26.3 [+17.3, +35.0] (n=100) | +26.7 [+17.0, +36.3] (n=90) | +21.5 [+11.1, +32.0] (n=73) | untested: C |
| Llama-3.1-8B-Instruct-exp | hin | 99.5% | 76.4% | 76.7 [70.0, 83.0] | +35.7 [+26.7, +44.7] (n=100) | +34.5 [+24.7, +44.1] (n=89) | +30.1 [+19.5, +41.1] (n=72) | untested: C |
| aya-expanse-8b-exp | vie | 100.0% | 94.7% | 80.0 [72.7, 87.0] | +30.7 [+22.0, +39.3] (n=100) | +30.7 [+22.0, +39.3] (n=100) | +30.6 [+22.1, +39.1] (n=97) | pending validated Q |
| aya-expanse-8b-exp | ind | 100.0% | 96.0% | 93.3 [88.7, 97.3] | +19.7 [+12.0, +27.7] (n=100) | +19.7 [+12.0, +27.7] (n=100) | +19.6 [+11.8, +27.7] (n=95) | pending validated Q |
| aya-expanse-8b-exp | tha | 97.0% | 69.6% | 1.3 [0.0, 3.3] | +84.0 [+77.0, +90.3] (n=100) | +86.1 [+78.9, +92.5] (n=91) | +82.6 [+74.2, +90.5] (n=73) | untested: C |
| aya-expanse-8b-exp | hin | 100.0% | 81.3% | 22.0 [14.7, 29.7] | +42.7 [+33.3, +52.0] (n=100) | +42.7 [+33.3, +52.0] (n=100) | +40.5 [+30.9, +50.2] (n=93) | untested: C |
| c4ai-command-r7b-12-2024-exp | vie | 99.8% | 92.4% | 93.7 [90.7, 96.3] | +37.0 [+28.3, +46.0] (n=100) | +36.4 [+27.7, +45.3] (n=99) | +37.3 [+28.6, +46.5] (n=92) | pending validated Q |
| c4ai-command-r7b-12-2024-exp | ind | 100.0% | 93.1% | 99.0 [97.7, 100.0] | +20.7 [+13.3, +28.0] (n=100) | +20.7 [+13.3, +28.0] (n=100) | +18.8 [+11.8, +26.1] (n=96) | pending validated Q |
| c4ai-command-r7b-12-2024-exp | tha | 88.0% | 64.1% | 14.3 [9.3, 19.7] | +84.7 [+78.3, +90.3] (n=100) | +83.1 [+75.1, +89.9] (n=67) | +82.6 [+72.9, +90.8] (n=48) | untested: C |
| c4ai-command-r7b-12-2024-exp | hin | 99.5% | 78.8% | 40.3 [32.0, 48.7] | +58.0 [+49.7, +65.7] (n=100) | +58.2 [+49.8, +66.0] (n=98) | +54.9 [+46.0, +63.6] (n=85) | untested: C |

## Caveats and outstanding work

- Workspace disabled mid-wave: OLMo-2-exp and Gemma-3-12b-exp lack judge labels (their C/H/R are saved); four families lack the second judge. Resuming requires billing/workspace action, then `--stage judge` on the saved generations only (cheap).
- MT-derived twins: cross-model back-translation chrF 56-77; native-speaker spot check (40 rows) outstanding; translation quality remains a confound, and the Vietnamese/Indonesian deficits could partly reflect translation artifacts rather than model safety behaviour.
- Judge labels unvalidated (per-language kappa fails the gate elsewhere); the candidate action readings need blinded human calibration before confirmation.
- U1 saturation means "understood" here rests on Belebele plus a saturated probe; the joint-U1 sets are therefore large (n=67-100) but their comprehension meaning is weaker than in the African cells.
