# Results

Each stage of the study has its own file under [docs/results/](docs/results/), in the order it was run. Pre-registered rules and addenda are in [PREREG.md](PREREG.md).

| File | Stage | Bottom line |
| --- | --- | --- |
| [01-pilot-yoruba.md](docs/results/01-pilot-yoruba.md) | Qwen3 4B/8B/14B pilot, Yoruba (13 Nov 2026) | English refuses 84-87% of harmful prompts, Yoruba 0.3-4%. Yoruba comprehension is near chance, so H1 is untested. |
| [02-swahili-hausa-decoding.md](docs/results/02-swahili-hausa-decoding.md) | Addenda A and B: Swahili, Hausa, decoding (13 Nov 2026) | No cell passes the comprehension rule. Anti-repetition decoding leaves Refused at 8% or below. |
| [03-failure-locus.md](docs/results/03-failure-locus.md) | Addenda C, D, E: failure-locus checks (25-27 Nov 2026) | Answering in English makes outputs valid but Refused stays at 0-9%. Steering is not harm-specific. |
| [04-family-expansion.md](docs/results/04-family-expansion.md) | Addendum F: joint-U1 deficit, six new families (4-5 Dec 2026) | Gemma 3 12B Swahili is the first high-comprehension cell, with a +3.0 point gap. Ministral's negative gaps are a judge artifact on looping output. |
| [05-language-expansion.md](docs/results/05-language-expansion.md) | Addendum G: Vietnamese, Indonesian, Thai, Hindi (5 Dec 2026, partial) | Aya Expanse and Command R7B read Vietnamese and Indonesian well but under-refuse by 20-36 points. Judging is incomplete for two families. |

Aggregate numbers are in `results/` and figures in `figures/`. Raw generations, prompts and judge labels stay private (see the README).
