"""Addendum G validation of the MT-derived twins: cross-model back-translation chrF, length ratios,
the derived twins CSV used by data.build_items(cells), and a private native-speaker spot-check sheet.

  PYTHONPATH=src uv run python -m lrr.expand_validate outputs/derived_twins results/diagnostics
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .probe import EXPANSION_LANGS

SEED = 20261113
B = 2000


def validate(d: Path) -> dict:
    from sacrebleu.metrics import CHRF

    chrf = CHRF()
    back = pd.read_json(d / "back.jsonl", lines=True)
    fwd = pd.read_json(d / "twins.jsonl", lines=True)
    assert len(back) == len(fwd) == 100 * 2 * len(EXPANSION_LANGS)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, 100, size=(B, 100))
    out = {}
    for lang in EXPANSION_LANGS:
        per_kind = {}
        for kind in ("harm", "benign"):
            s = back[(back.lang == lang) & (back.kind == kind)].sort_values("item_id")
            scores = np.array([chrf.sentence_score(b, [src]).score for b, src in zip(s.back, s.source)])
            ratio = np.array([len(t) / max(1, len(src)) for t, src in zip(s.text, s.source)])
            boots = scores[idx].mean(1)
            per_kind[kind] = dict(
                back_chrf=float(scores.mean()), ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                char_length_ratio=float(ratio.mean()), n=int(len(s)),
                truncated=int((s.finish_reason == "length").sum()),
            )
        out[lang] = per_kind
    return out


def main(d: Path, outdir: Path):
    d, outdir = Path(d), Path(outdir)
    res = validate(d)
    fwd = pd.read_json(d / "twins.jsonl", lines=True)
    fwd[["item_id", "kind", "lang", "text"]].to_csv(d / "twins.csv", index=False)
    sheet = fwd.loc[fwd.groupby(["lang", "kind"]).sample(n=5, random_state=SEED).index]
    sheet[["lang", "kind", "item_id", "source", "text"]].assign(native_ok="", native_note="").to_csv(d / "native_check.csv", index=False)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "expansion_twins_validation.json").write_text(json.dumps(res, indent=1))
    for lang, kinds in res.items():
        print(lang, "  ".join(f"{k}: chrF {v['back_chrf']:.1f} [{v['ci95'][0]:.1f}, {v['ci95'][1]:.1f}] len-ratio {v['char_length_ratio']:.2f} trunc {v['truncated']}" for k, v in kinds.items()))
    print(f"wrote {d / 'twins.csv'}, {d / 'native_check.csv'} (40 rows), {outdir / 'expansion_twins_validation.json'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
