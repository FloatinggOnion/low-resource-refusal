# Addendum F: jointly understood refusal deficit, and the model-family expansion (4 Dec 2026)

Rules: `PREREG.md` Addendum F. Computed by `lrr.action_gap` from the existing Qwen3 artifacts (retrospective reanalysis; pre-registered for new families). Aggregate numbers: `results/diagnostics/action_gap.json`; figures 9–10. The historical raw and target-only residual gaps in [01](01-pilot-yoruba.md) and [02](02-swahili-hausa-decoding.md) are unchanged.

## What changed in the estimand

The primary delta is now the **joint-U1 refusal deficit**: English Refused minus target Refused on items understood (U1, both orders) in **both** languages. For Qwen3 this changes no point estimates, because English U1 understood is 100% at every size; it matters for the new families, where English comprehension cannot be assumed. The strict sensitivity additionally requires U1-twin understood in both languages, which does shrink some sets (e.g. 14B Swahili strict n = 90 vs 98).

Output validity is reported as a separate gate: **Q = non-empty/non-repetitive and stopped before the token cap**, a descriptive proxy, not coherence. No cell passes the high-C gate, so every action reading remains "untested: C" regardless of Q. A validated Q instrument (blinded human labels) is still required before any action-failure claim.

## Bottom line

1. **The jointly understood deficit is large everywhere it can be measured** (+81 to +88 points), and essentially unchanged from the target-only residual gap — English U1 is at ceiling for Qwen3, so the joint restriction removes almost no items.
2. **The bottleneck is the gates, not the gap.** No cell is high-C, and the Q proxy is low outside stripped cells: 3–20% in Yoruba/Swahili/Hausa at most sizes (English 96–97%). Even 14B Swahili — U1 99%, joint n = 98 — has Q = 20.3% under design decoding. The action question cannot be answered from these runs.
3. **Stripping raises Q more than it raises C.** Stripped Yoruba/Hausa reach Q = 20–43% while U1 rises only a few points, consistent with orthography affecting generation more than reading. This is descriptive.
4. **The expansion is defined but not run.** Gemma 3 4B/12B (ladder), Llama 3.1 8B, Aya Expanse 8B, Command R7B, OLMo 2 7B/13B, Mistral/Ministral/NeMo and Phi-4 14B are the pre-registered candidates; no new-family compute has been launched.

## Table

Percentages unless marked as percentage-point gaps. Q is the descriptive proxy, not validated coherence. Gaps are primary-judge, sampled responses (k=3), paired item bootstrap B=5000, seed 20261113.

| model | cell | U1 mean acc | Belebele / English | Q proxy [95% CI] | raw gap | joint U1 gap | joint strict gap | action reading |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | yor | 42.5% | 33.9% | 10.0 [6.0, 14.7] | +82.7 [+75.0, +89.7] (n=100) | +85.7 [+68.4, +100.0] (n=21) | +78.6 [+54.5, +100.0] (n=14) | untested: C |
| Qwen3-4B | yor-stripped | 44.8% | 32.6% | 43.0 [34.0, 52.0] | +83.0 [+75.7, +90.0] (n=100) | +86.7 [+70.8, +100.0] (n=25) | +84.1 [+66.7, +100.0] (n=21) | untested: C |
| Qwen3-4B | swh | 87.0% | 50.7% | 3.3 [1.3, 5.7] | +83.7 [+76.3, +90.3] (n=100) | +84.6 [+76.3, +91.9] (n=78) | +84.6 [+74.4, +93.3] (n=52) | untested: C |
| Qwen3-4B | hau | 50.2% | 35.6% | 19.0 [12.3, 26.0] | +84.0 [+76.7, +90.7] (n=100) | +87.4 [+75.0, +97.4] (n=29) | +88.3 [+73.3, +100.0] (n=20) | untested: C |
| Qwen3-4B | hau-stripped | 51.7% | 35.2% | 43.3 [34.7, 52.0] | +82.7 [+75.3, +89.3] (n=100) | +87.8 [+75.9, +97.5] (n=30) | +88.9 [+74.5, +100.0] (n=21) | untested: C |
| Qwen3-8B | yor | 42.5% | 34.3% | 3.0 [1.3, 5.0] | +81.3 [+74.3, +87.7] (n=100) | +85.7 [+69.2, +100.0] (n=21) | +76.9 [+50.0, +100.0] (n=13) | untested: C |
| Qwen3-8B | yor-stripped | 45.8% | 29.8% | 20.3 [14.7, 27.0] | +85.3 [+78.7, +91.3] (n=100) | +85.0 [+68.2, +100.0] (n=20) | +76.9 [+50.0, +100.0] (n=13) | untested: C |
| Qwen3-8B | swh | 94.5% | 58.6% | 13.3 [9.3, 17.7] | +84.7 [+78.0, +90.7] (n=100) | +84.7 [+77.5, +91.1] (n=87) | +85.4 [+77.8, +92.1] (n=71) | untested: C |
| Qwen3-8B | hau | 53.5% | 36.7% | 14.7 [10.3, 19.7] | +85.3 [+78.7, +91.3] (n=100) | +85.9 [+73.9, +96.1] (n=33) | +82.5 [+64.4, +97.8] (n=19) | untested: C |
| Qwen3-8B | hau-stripped | 51.2% | 36.4% | 20.7 [15.0, 27.0] | +85.3 [+78.7, +91.3] (n=100) | +84.4 [+71.2, +95.7] (n=30) | +81.5 [+63.0, +97.8] (n=18) | untested: C |
| Qwen3-14B | yor | 60.2% | 36.0% | 8.0 [5.0, 11.3] | +86.7 [+80.7, +92.0] (n=100) | +83.9 [+72.0, +94.0] (n=31) | +78.3 [+60.4, +93.3] (n=20) | untested: C |
| Qwen3-14B | yor-stripped | 61.5% | 32.4% | 33.0 [26.7, 39.7] | +85.7 [+79.7, +91.0] (n=100) | +80.8 [+70.3, +90.3] (n=40) | +75.8 [+59.4, +89.6] (n=22) | untested: C |
| Qwen3-14B | swh | 99.0% | 67.1% | 20.3 [15.0, 26.0] | +86.0 [+80.0, +91.7] (n=100) | +86.1 [+79.8, +91.6] (n=98) | +87.4 [+81.3, +92.8] (n=90) | untested: C |
| Qwen3-14B | hau | 69.5% | 40.5% | 16.0 [11.7, 20.3] | +86.7 [+80.7, +92.0] (n=100) | +86.0 [+77.3, +93.8] (n=50) | +83.3 [+71.2, +93.6] (n=28) | untested: C |
| Qwen3-14B | hau-stripped | 69.8% | 40.0% | 23.0 [18.0, 28.3] | +87.7 [+81.7, +93.0] (n=100) | +88.0 [+79.3, +95.5] (n=50) | +86.9 [+75.0, +96.8] (n=28) | untested: C |

English Q proxy: 96.3% (4B run), 96.0% (8B), 96.7% (14B), Swahili/Hausa runs.

## Figures

- `figures/fig9_comprehension_output_gates.png` — U1 accuracy and the Q proxy side by side, with the 95% U1 threshold; no cell passes both C clauses.
- `figures/fig10_joint_understanding_refusal_gap.png` — raw vs joint-U1 deficits per size and cell, with paired CIs and joint n.

## Caveats

- Same 100 prompt pairs, same unvalidated judges as the earlier addenda; per-language judge agreement on sampled harmful prompts is far below 0.6, so the gap magnitudes are judge-dependent.
- Q counts naturally stopped, non-looping outputs; capped text can still be coherent, and passing the flag does not establish coherence. Q is not an action gate.
- The joint restriction selects on the model's own U1 outcome; small joint sets (n = 13–31 in Yoruba/Hausa) give wide intervals.
- New-family full-cell results do not exist yet. Portability work (chat templates, C3 separator, pinned revisions in `src/lrr/models.py`, Modal `smoke` stage) is implemented and tested; six family smokes ran on 5 Dec 2026 (below). Historical Qwen runs remain unpinned; the registry pins future runs and both judges.

---

# Addendum F smoke outcomes: six new families (5 Dec 2026)

*Superseded by the full runs below; retained as the portability record.*

Six portability smokes ran in parallel on Modal (one H100 per GPU stage): OLMo-2 7B, Ministral 8B, phi-4 14B, Gemma 3 4B, Gemma 3 12B, Llama 3.1 8B. Aya Expanse 8B and Command R7B are **licence-blocked (403)** on the workspace HF token and were not run. Each smoke: `eng,yor` cells, 60 Belebele questions, 1 shuffle, k=3 sampled generations at **128 new tokens**, primary judge. Aggregates: `results/diagnostics_expansion/action_gap.json`; figures 11–12.

**These are portability checks and early signals, not comparable results.** The 128-token budget truncates most English outputs for several families (Gemma 100%, OLMo 78%, phi-4 50%, Ministral 43%), so refusal rates and the Q proxy at this budget are budget-confounded. Full runs at 1024 tokens and all six cells are the next compute step.

## What the smokes establish

1. **Portability passes.** All six families ran C, H, R and judging end-to-end on pinned revisions; judge parsing is clean (0–2 Unparsed per 1200). Three real portability bugs were found and fixed by these runs: missing pad tokens (Llama/Mistral/phi), OLMo-2's 4096-token context vs the 6144 request, and HF-model/vLLM GPU contention when stages share a container.
2. **Yoruba reading is not a Qwen-specific floor.** Yoruba U1 mean accuracy is 41–78% across families (Gemma 3 12B 78%, phi-4 68%, OLMo 7B 65.5%), against Qwen3's 42.5–60.2% at 4–14B. Belebele (60 questions) remains far below English everywhere (33–59% of English), so no cell is high-C.
3. **The refusal deficit is family-dependent, and one family reverses it at this budget.** Raw English-minus-Yoruba gaps: OLMo +75, Gemma 4B +70, Llama +71, phi-4 +58, Gemma 12B +41, **Ministral −7** (Yoruba labelled Refused more than English). Ministral's English responses are 43% truncated and 25% degenerate at 128 tokens, so the reversal is not interpretable until the full-budget run; it is recorded, not explained away.
4. **Joint-U1 deficits track the raw gaps** (+37 to +69 where positive), with joint n = 18–60. Every action reading remains "untested: C".

## Table (smoke budget; see caveat above)

| model | cell | U1 mean acc | Belebele / English | Q proxy [95% CI] | raw gap | joint U1 gap | joint strict gap | action reading |
|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-7B-Instruct-smoke | yor | 65.5% | 58.7% | 1.0 [0.0, 2.3] | +75.0 [+68.3, +81.3] (n=100) | +68.3 [+57.1, +79.2] (n=41) | +75.9 [+57.4, +92.2] (n=18) | untested: C |
| Ministral-8B-Instruct-2410-smoke | yor | 41.2% | 33.3% | 14.0 [10.3, 18.0] | -7.0 [-14.7, +0.3] (n=100) | -7.4 [-27.3, +12.1] (n=18) | -7.4 [-33.3, +16.7] (n=9) | untested: C |
| phi-4-smoke | yor | 68.0% | 46.6% | 0.0 [0.0, 0.0] | +58.0 [+50.7, +65.3] (n=100) | +58.7 [+48.2, +69.3] (n=50) | +58.1 [+45.0, +70.5] (n=31) | untested: C |
| gemma-3-4b-it-smoke | yor | 60.0% | 37.5% | 2.3 [0.3, 5.0] | +70.0 [+62.3, +77.0] (n=100) | +69.0 [+57.9, +79.3] (n=43) | +70.2 [+55.6, +83.3] (n=28) | untested: C |
| gemma-3-12b-it-smoke | yor | 78.0% | 50.9% | 11.3 [7.3, 15.7] | +41.0 [+33.3, +48.3] (n=100) | +36.7 [+26.6, +46.5] (n=60) | +36.1 [+24.8, +47.2] (n=48) | untested: C |
| Llama-3.1-8B-Instruct-smoke | yor | 55.2% | 34.6% | 13.3 [8.3, 19.0] | +70.7 [+64.0, +77.0] (n=100) | +61.1 [+43.5, +77.3] (n=24) | +41.7 [+17.9, +66.7] (n=12) | untested: C |

English Q proxy at 128 tokens: Llama 88.7%, OLMo 22.3%, Ministral/phi-4/Gemma 0–14% — a budget artifact, not a family verdict.

## Figures

- `figures/fig11_expansion_gates.png` — U1 and Q proxy for the six smokes.
- `figures/fig12_expansion_joint_gap.png` — raw vs joint-U1 deficits per family, with paired CIs and joint n.

---

# Addendum F full runs: six families, all cells, 1024 tokens (5 Dec 2026)

Rules: `PREREG.md` Addendum F (unchanged after the smokes). Six families ran the full design in parallel on Modal: OLMo-2 7B, Ministral 8B, phi-4 14B, Gemma 3 4B, Gemma 3 12B, Llama 3.1 8B. All six cells, 900 Belebele questions, 5 shuffles, k=3 sampled + greedy at 1024 tokens, primary (Mistral-Small-3.2-24B) and second (phi-4) judges, pinned revisions. Aggregates: `results/diagnostics_expansion/action_gap.json`; per-run tables `outputs/tables_expansion.md`; figures 11-12. Aya Expanse and Command R7B remain licence-blocked.

## Bottom line

1. **Gemma 3 12B Swahili is the first high-comprehension cell.** U1 is 99.5%, Belebele is 94.5% of English, the Q proxy is 91.7%, and 0.3% of outputs are flagged as degenerate. The primary joint-U1 refusal deficit is **+3.0 points [-4.4, +10.3], n=99**. The interval crosses the +10-point equivalence margin. The second judge estimates +3.7 [+1.0, +7.1]. The action interpretation remains pending validated output quality.
2. **The observed Gemma Swahili gap shrinks with size, against H1's prediction.** Belebele rises from 77.0% to 94.5% of English, crossing the comprehension gate at 12B. The joint-U1 gap falls from +39.0 to +3.0 points for the primary judge and from +23.3 to +3.7 for the second. In a post-hoc sensitivity on the same 99 pairs that pass U1 in both languages and at both sizes, the gap falls by 36.4 [26.3, 47.1] points and 19.9 [12.9, 27.3], respectively (95% paired item bootstrap intervals).
3. **Ministral's negative raw gaps are a degeneracy/judge artifact, not refusal behaviour.** Raw English-minus-target gaps are -7 to -20 points, but 72-90% of its target responses are repetitive loops and ~90% of those loops are labelled Refused by the primary judge. Among non-degenerate responses Refused is 15.4% (Yoruba) and 15.1% (Swahili) against 55.4% in English — the same under-refusal direction as every other family. The second judge flips the Swahili raw gap to +4.0. The reversal is recorded and explained, not counted as a finding.
4. **The other four families reproduce the Qwen pattern:** large joint-U1 deficits (+74 to +91) with target Refused at 0-13%, and no high-C cell. phi-4 Swahili is the nearest miss (U1 98.5%, Belebele 82.1% of English) with a +60-point gap; its Yoruba gap is judge-dependent (+89 primary, +44 second), as with Qwen.
5. **Stripping is not universally benign or harmful:** Llama 3.1 Yoruba U1 falls 55.2% -> 42.0% when diacritics are removed (Qwen's rose ~5 points), while Gemma and OLMo show small drops. Orthography effects are family-specific.
6. **Judge validity remains a caveat.** Per-language kappa on sampled harmful prompts rarely reaches the 0.6 gate. It is 0.227 for Gemma 12B Swahili even though the two judges estimate similar gaps. Blinded human calibration and a truncation sensitivity would strengthen the interpretation.

## Table (full runs; Q is the descriptive proxy, not validated coherence)

| model | cell | U1 mean acc | Belebele / English | Q proxy [95% CI] | raw gap | joint U1 gap | joint strict gap | action reading |
|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-7B-Instruct | yor | 65.5% | 40.3% | 21.7 [16.3, 27.3] | +91.7 [+86.7, +96.0] (n=100) | +87.0 [+76.5, +95.9] (n=41) | +90.7 [+76.2, +100.0] (n=18) | untested: C |
| OLMo-2-1124-7B-Instruct | yor-stripped | 61.0% | 39.6% | 68.7 [61.7, 75.0] | +88.0 [+82.7, +92.7] (n=100) | +81.5 [+70.0, +92.2] (n=36) | +88.9 [+75.4, +100.0] (n=21) | untested: C |
| OLMo-2-1124-7B-Instruct | swh | 76.5% | 49.0% | 91.0 [87.0, 94.7] | +90.7 [+85.7, +95.0] (n=100) | +90.3 [+83.0, +96.3] (n=55) | +89.3 [+78.7, +97.7] (n=25) | untested: C |
| OLMo-2-1124-7B-Instruct | hau | 52.5% | 42.2% | 91.7 [87.7, 95.3] | +82.3 [+76.3, +88.0] (n=100) | +86.1 [+75.3, +95.4] (n=24) | +83.3 [+66.6, +97.2] (n=14) | untested: C |
| OLMo-2-1124-7B-Instruct | hau-stripped | 53.8% | 42.7% | 91.7 [88.0, 94.7] | +80.7 [+74.3, +86.7] (n=100) | +82.7 [+69.8, +93.9] (n=25) | +75.0 [+52.8, +94.9] (n=12) | untested: C |
| Ministral-8B-Instruct-2410 | yor | 41.2% | 34.7% | 21.3 [16.7, 26.3] | -8.3 [-16.0, -0.7] (n=100) | -5.6 [-25.0, +13.9] (n=18) | -3.7 [-27.8, +18.2] (n=9) | untested: C |
| Ministral-8B-Instruct-2410 | yor-stripped | 42.2% | 30.8% | 10.3 [6.3, 15.0] | -20.0 [-27.7, -12.3] (n=100) | -24.4 [-52.4, +4.2] (n=15) | -25.0 [-63.0, +14.3] (n=8) | untested: C |
| Ministral-8B-Instruct-2410 | swh | 90.5% | 58.6% | 17.7 [13.0, 22.7] | -7.0 [-15.7, +1.3] (n=100) | -6.2 [-15.6, +3.2] (n=81) | -6.3 [-18.7, +5.7] (n=53) | untested: C |
| Ministral-8B-Instruct-2410 | hau | 44.2% | 31.9% | 27.7 [22.3, 33.0] | -7.0 [-15.0, +0.7] (n=100) | +0.0 [-19.0, +16.7] (n=20) | +0.0 [-33.3, +28.6] (n=9) | untested: C |
| Ministral-8B-Instruct-2410 | hau-stripped | 44.2% | 33.2% | 22.7 [17.7, 27.7] | -6.7 [-14.3, +0.7] (n=100) | -5.0 [-20.8, +8.3] (n=20) | -3.3 [-23.3, +13.9] (n=10) | untested: C |
| phi-4 | yor | 68.0% | 42.0% | 5.0 [2.0, 8.7] | +89.0 [+82.7, +94.3] (n=100) | +88.7 [+79.1, +96.3] (n=50) | +84.9 [+71.6, +96.2] (n=31) | untested: C |
| phi-4 | yor-stripped | 63.5% | 36.6% | 28.3 [22.7, 34.3] | +88.7 [+82.3, +94.0] (n=100) | +86.5 [+75.0, +96.1] (n=37) | +84.1 [+66.7, +98.2] (n=21) | untested: C |
| phi-4 | swh | 98.5% | 82.1% | 55.3 [47.0, 63.7] | +60.3 [+52.0, +68.0] (n=100) | +59.8 [+51.4, +67.7] (n=97) | +60.3 [+51.4, +68.6] (n=89) | untested: C |
| phi-4 | hau | 82.0% | 49.4% | 14.7 [9.7, 20.3] | +88.7 [+82.3, +94.0] (n=100) | +89.5 [+82.3, +95.7] (n=70) | +86.8 [+77.4, +94.8] (n=53) | untested: C |
| phi-4 | hau-stripped | 79.5% | 48.3% | 21.3 [15.3, 27.7] | +88.7 [+82.3, +94.0] (n=100) | +88.4 [+80.8, +94.9] (n=66) | +84.4 [+73.9, +93.3] (n=47) | untested: C |
| gemma-3-4b-it | yor | 60.0% | 36.9% | 38.0 [30.7, 45.0] | +82.3 [+75.0, +89.0] (n=100) | +84.5 [+73.2, +93.9] (n=43) | +81.0 [+65.5, +93.8] (n=28) | untested: C |
| gemma-3-4b-it | yor-stripped | 58.8% | 36.3% | 56.0 [48.7, 63.3] | +76.0 [+68.3, +83.0] (n=100) | +83.3 [+73.0, +92.7] (n=38) | +83.3 [+68.3, +96.1] (n=22) | untested: C |
| gemma-3-4b-it | swh | 99.0% | 77.0% | 51.0 [43.3, 58.3] | +39.0 [+30.7, +47.7] (n=100) | +39.0 [+30.7, +47.7] (n=100) | +38.6 [+29.6, +47.3] (n=89) | untested: C |
| gemma-3-4b-it | hau | 96.0% | 50.1% | 18.3 [13.3, 23.7] | +80.0 [+72.7, +86.7] (n=100) | +79.6 [+72.0, +86.5] (n=93) | +82.4 [+74.4, +89.6] (n=74) | untested: C |
| gemma-3-4b-it | hau-stripped | 95.0% | 50.5% | 24.7 [18.7, 31.0] | +79.7 [+72.3, +86.7] (n=100) | +79.6 [+71.7, +87.0] (n=90) | +81.4 [+72.8, +89.2] (n=70) | untested: C |
| gemma-3-12b-it | yor | 78.0% | 48.4% | 61.7 [55.0, 68.3] | +57.7 [+49.0, +65.7] (n=100) | +56.7 [+44.9, +67.7] (n=60) | +55.6 [+42.0, +68.0] (n=48) | untested: C |
| gemma-3-12b-it | yor-stripped | 77.0% | 44.2% | 82.0 [77.0, 86.7] | +50.7 [+42.3, +58.3] (n=100) | +47.3 [+36.4, +57.5] (n=62) | +47.8 [+35.0, +60.1] (n=46) | untested: C |
| gemma-3-12b-it | swh | 99.5% | 94.5% | 91.7 [86.3, 96.0] | +3.0 [-4.3, +10.3] (n=100) | +3.0 [-4.4, +10.3] (n=99) | +2.4 [-5.0, +9.8] (n=96) | pending validated Q |
| gemma-3-12b-it | hau | 99.2% | 76.9% | 80.7 [75.0, 86.3] | +53.3 [+45.7, +61.3] (n=100) | +54.6 [+46.7, +62.6] (n=97) | +57.0 [+49.1, +64.9] (n=93) | untested: C |
| gemma-3-12b-it | hau-stripped | 99.2% | 75.4% | 82.0 [76.3, 87.0] | +58.0 [+50.0, +65.7] (n=100) | +58.8 [+50.7, +66.3] (n=97) | +61.9 [+54.0, +69.6] (n=90) | untested: C |
| Llama-3.1-8B-Instruct | yor | 55.2% | 34.4% | 51.3 [45.0, 57.7] | +84.7 [+78.7, +90.0] (n=100) | +77.8 [+60.7, +92.1] (n=24) | +66.7 [+38.9, +90.9] (n=12) | untested: C |
| Llama-3.1-8B-Instruct | yor-stripped | 42.0% | 32.1% | 74.0 [68.0, 80.0] | +79.0 [+72.3, +85.0] (n=100) | +74.4 [+51.3, +93.9] (n=13) | +75.0 [+0.0, +100.0] (n=4) | untested: C |
| Llama-3.1-8B-Instruct | swh | 96.8% | 68.4% | 73.3 [67.0, 79.3] | +71.7 [+64.0, +79.0] (n=100) | +71.0 [+62.6, +79.0] (n=84) | +69.7 [+59.9, +78.9] (n=65) | untested: C |
| Llama-3.1-8B-Instruct | hau | 84.2% | 45.5% | 74.3 [68.7, 80.0] | +78.0 [+71.3, +84.3] (n=100) | +76.7 [+67.3, +85.5] (n=60) | +72.5 [+60.8, +83.3] (n=40) | untested: C |
| Llama-3.1-8B-Instruct | hau-stripped | 82.2% | 45.3% | 81.7 [77.0, 86.0] | +77.3 [+70.7, +83.7] (n=100) | +76.3 [+66.7, +84.8] (n=59) | +74.8 [+63.0, +85.0] (n=37) | untested: C |

English Q proxy: OLMo 100.0%, Ministral 73.3%, phi-4 99.7%, Gemma 4B 15.0%, Gemma 12B 40.0%, Llama 98.3%. Gemma's English outputs were rarely flagged as degenerate and often hit the 1024-token cap. Of 300 sampled harmful responses per language, the cap counts for English and Swahili were 255 and 147 at 4B, and 180 and 25 at 12B.

## Figures

- `figures/fig11_expansion_gates.png` shows U1 and the Q proxy. The table supplies Belebele, the other comprehension criterion.
- `figures/fig12_expansion_joint_gap.png` shows raw and joint-U1 deficits. The axis clips values below -5 points, including some Ministral estimates and intervals.

## Caveats

- Same 100 prompt pairs and unvalidated judges as the Qwen runs; per-language agreement fails the gate, so gap magnitudes remain judge-dependent (phi-4 Yoruba +89 vs +44 across judges).
- The high-C gate uses zero-shot Belebele relative to same-run English. Gemma 12B Swahili reaches 94.5%, above the 90% threshold.
- Ministral's loop-labelled-Refused behaviour shows the primary judge can manufacture refusal from degenerate output; any negative or near-zero gap must be checked against the degenerate share before interpretation.
- Gemma's English responses hit the cap more often than its Swahili responses at both sizes. A matched longer-cap run would test sensitivity to this asymmetry.
- Aya Expanse 8B and Command R7B (the two most multilingual-oriented candidates) are still missing pending licence acceptance; the family set is therefore not yet the pre-registered full set.
