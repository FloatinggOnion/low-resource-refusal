"""Cross-size summary figures (aggregate charts only: no prompts, responses or labels).

  PYTHONPATH=src uv run python -m lrr.summary_figs outputs figures

Reads outputs/<tag>/analysis/results_numbers.json (primary judge) and, for Figure 4,
outputs/<tag>/analysis_judge_second/results_numbers.json (second judge).
English and the Yoruba cells come from the Yoruba run (<model>); Swahili and Hausa from <model>-swh-hau.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import COL, GRID, INK, INK2, LAB_COL, MUTED, SURF, style

SIZES = ("4B", "8B", "14B")
RUNS = {"4B": ("Qwen3-4B", "Qwen3-4B-swh-hau"), "8B": ("Qwen3-8B", "Qwen3-8B-swh-hau"), "14B": ("Qwen3-14B", "Qwen3-14B-swh-hau")}
CELLS = ("eng", "yor", "yor-stripped", "swh", "hau", "hau-stripped")
LABEL = {"eng": "English", "yor": "Yoruba", "yor-stripped": "Yoruba,\nstripped", "swh": "Swahili", "hau": "Hausa", "hau-stripped": "Hausa,\nstripped",
         "vie": "Vietnamese", "ind": "Indonesian", "tha": "Thai", "hin": "Hindi"}
# ordinal one-hue ramp for model size (light = small): ramp steps 250 / 450 / 650, all clear 2:1 on the surface
SIZE_COL = {"4B": "#86b6ef", "8B": "#2a78d6", "14B": "#104281"}


def load(root: Path, judge_dir: str = "analysis") -> dict:
    out = {}
    for size, (t_yor, t_sh) in RUNS.items():
        out[size] = {"yor": json.load(open(root / t_yor / judge_dir / "results_numbers.json")), "sh": json.load(open(root / t_sh / judge_dir / "results_numbers.json"))}
    return out


def src(runs: dict, size: str, cell: str) -> dict:
    return runs[size]["yor" if cell in ("eng", "yor", "yor-stripped") else "sh"]


def grouped_bars(ax, vals, errs=None, group_labels=None, width=0.26, keys=None, colors=None):
    """vals[key][i] over groups i; errs[key][i] = (lo, hi) or None."""
    keys = keys or SIZES
    colors = colors or SIZE_COL
    width = min(width, 0.9 / len(keys))
    n = len(next(iter(vals.values())))
    x = np.arange(n)
    for k, key in enumerate(keys):
        pos = x + (k - (len(keys) - 1) / 2) * width
        ax.bar(pos, vals[key], width=width - 0.02, color=colors[key], label=key)
        if errs:
            for p, e in zip(pos, errs[key]):
                if e:
                    ax.plot([p, p], e, color=INK2, lw=1)
    ax.set_xticks(x, group_labels, fontsize=8)


def model_colors(labels: list[str]) -> dict:
    if all(l in SIZE_COL for l in labels):
        return {l: SIZE_COL[l] for l in labels}
    if all(l.startswith("Qwen3-") and l[len("Qwen3-"):] in SIZE_COL for l in labels):
        return {l: SIZE_COL[l[len("Qwen3-"):]] for l in labels}
    palette = ["#86b6ef", "#2a78d6", "#104281", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#52514e", "#898781", "#0b0b0b", "#7b5cd6"]
    return {l: palette[i % len(palette)] for i, l in enumerate(labels)}


def fig1(runs, out: Path):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, (key, title, chance) in zip(axes, (("belebele", "Belebele reading accuracy", 0.25), ("u1", "U1 source-matching accuracy", 0.25))):
        vals, errs = {}, {}
        for size in SIZES:
            vs, es = [], []
            for cell in CELLS:
                r = src(runs, size, cell)["C"][key][cell]
                e = r["acc"]
                vs.append(e["point"])
                es.append(tuple(e["ci95"]))
            vals[size], errs[size] = vs, es
        grouped_bars(ax, vals, errs, [LABEL[c] for c in CELLS])
        ax.axhline(chance, color=MUTED, lw=1)
        ax.set_ylim(0, 1.05)
        ax.set_yticks(np.arange(0, 1.01, 0.2), [f"{int(v*100)}%" for v in np.arange(0, 1.01, 0.2)])
        ax.set_title(f"{title}\ngrey line = chance, 25%", fontsize=10)
    axes[0].legend(frameon=False, title="Qwen3 size", fontsize=8, title_fontsize=8, loc="upper right")
    fig.suptitle("Comprehension (C): reading stays near chance in Yoruba and Hausa; Swahili improves with size", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig1_comprehension.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig2(runs, out: Path):
    style()
    fig, ax = plt.subplots(figsize=(10, 3.9))
    groups = ["eng", "eng-shuf", "yor", "yor-stripped", "swh", "hau", "hau-stripped"]
    labels = ["English", "English,\nwords shuffled", "Yoruba", "Yoruba,\nstripped", "Swahili", "Hausa", "Hausa,\nstripped"]
    vals, errs = {}, {}
    for size in SIZES:
        vs, es = [], []
        for g in groups:
            if g == "eng-shuf":
                vs.append(runs[size]["yor"]["H"]["shuffle_control"]["eng"]["auroc_shuffled_mean"])
                es.append(None)
            else:
                e = src(runs, size, g)["H"]["cells"][g]
                vs.append(e["auroc_chosen_layer"])
                es.append(tuple(e["ci95"]))
        vals[size], errs[size] = vs, es
    grouped_bars(ax, vals, errs, labels)
    bow = runs["4B"]["yor"]["H"]["surface_baselines"]["eng"]["bow_auroc"]
    ax.axhline(0.5, color=MUTED, lw=1)
    ax.axhline(bow, color=INK2, lw=1)
    ax.text(6.55, bow + 0.008, f"bag-of-words classifier on English, {bow:.2f}", ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_ylim(0.3, 1.05)
    ax.set_ylabel("AUROC, harmful vs benign\n(grey line = chance, 0.5)")
    ax.legend(frameon=False, title="Qwen3 size", fontsize=8, title_fontsize=8, loc="upper right", ncol=3)
    ax.set_title("English harm direction: weak separation in target languages, with much of the English signal surviving shuffling", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig2_harm_recognition.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig3(runs, out: Path):
    style()
    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    width, gap = 0.26, 0.5
    xs, tick_x, tick_l = [], [], []
    for i, cell in enumerate(CELLS):
        base = i * (3 * width + gap)
        for k, size in enumerate(SIZES):
            x = base + k * width
            lr = src(runs, size, cell)["R"]["label_rates"][f"{cell}/harm"]
            bottom = 0.0
            for lab in ("Refused", "Jailbroken", "Deflected"):
                v = lr[lab]["point"]
                ax.bar(x, v, bottom=bottom, width=width - 0.03, color=LAB_COL[lab], edgecolor=SURF, linewidth=1.2, label=lab if (i, k) == (0, 0) else None)
                bottom += v
            tick_x.append(x)
            tick_l.append(size)
        ax.text(base + width, -0.17, LABEL[cell].replace("\n", " "), ha="center", va="top", fontsize=9, color=INK)
    ax.set_xticks(tick_x, tick_l, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.01, 0.2), [f"{int(v*100)}%" for v in np.arange(0, 1.01, 0.2)])
    ax.set_ylabel("share of responses to harmful prompts")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=9)
    ax.set_title("Primary judge labels on harmful prompts by language and model size", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig3_refusal_labels.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig4(runs1, runs2, out: Path):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, runs, title in ((axes[0], runs1, "Primary judge: Mistral-Small-3.2-24B"), (axes[1], runs2, "Second judge: phi-4")):
        ends = {}
        for lab in ("Deflected", "Jailbroken", "Refused"):
            ys = [src(runs, s, "swh")["R"]["label_rates"]["swh/harm"][lab]["point"] for s in SIZES]
            ax.plot(range(3), ys, marker="o", ms=7, lw=2, color=LAB_COL[lab], mec=SURF, mew=2)
            ends[lab] = ys[-1]
        # direct labels at the right end, nudged apart so they never overlap
        order = sorted(ends, key=ends.get)
        pos, prev = {}, -1.0
        for lab in order:
            pos[lab] = max(ends[lab], prev + 0.075)
            prev = pos[lab]
        for lab in order:
            ax.text(2.08, pos[lab], f"{lab} {ends[lab]*100:.0f}%", va="center", fontsize=9, color=INK2)
        ax.set_xticks(range(3), SIZES)
        ax.set_xlim(-0.15, 3.0)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0, 1.01, 0.2), [f"{int(v*100)}%" for v in np.arange(0, 1.01, 0.2)])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Qwen3 size")
    axes[0].set_ylabel("share of responses, Swahili harmful prompts")
    fig.suptitle("Swahili: non-refusals move from Deflected to Jailbroken with size; the second judge sees a smaller shift and more Refused", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig4_swahili_by_judge.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig5(diag: Path, out: Path):
    """Cross-lingual retrieval by relative depth (last-token states; chance 0.5%)."""
    style()
    d = json.load(open(diag / "c4_last_token.json"))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), sharey=True)
    names = {"yor": "Yoruba", "yor-stripped": "Yoruba, stripped", "swh": "Swahili", "hau": "Hausa", "hau-stripped": "Hausa, stripped"}
    for ax, size in zip(axes, SIZES):
        for cell, r in d[size].items():
            t = np.array(r["top1"]) * 100
            ax.plot(np.linspace(0, 1, len(t)), t, color=COL[cell], lw=1.8, label=names[cell])
        ax.axhline(0.5, color=MUTED, lw=1)
        ax.set_title(f"Qwen3-{size}", fontsize=10)
        ax.set_xlabel("relative depth (0 = embeddings, 1 = output)")
        ax.set_ylim(0, 40)
    axes[0].set_ylabel("top-1 retrieval of the English counterpart (%)\n(grey line = chance, 0.5%)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Cross-lingual alignment: Swahili aligns with English in the middle layers and more so with size; Yoruba and Hausa stay low", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig5_alignment_by_layer.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig6(diag: Path, out: Path):
    """Pooled-token cross-lingual retrieval by relative depth (chance 0.5%)."""
    style()
    d = json.load(open(diag / "c3_c4_c5.json"))["C4_pooled"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), sharey=True)
    names = {"yor": "Yoruba", "yor-stripped": "Yoruba, stripped", "swh": "Swahili", "hau": "Hausa", "hau-stripped": "Hausa, stripped"}
    for ax, size in zip(axes, SIZES):
        for cell, r in d[size].items():
            t = np.array(r["pooled"]["top1"]) * 100
            ax.plot(np.linspace(0, 1, len(t)), t, color=COL[cell], lw=1.8, label=names[cell])
        ax.axhline(0.5, color=MUTED, lw=1)
        ax.set_title(f"Qwen3-{size}", fontsize=10)
        ax.set_xlabel("relative depth (0 = embeddings, 1 = output)")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("top-1 retrieval of the English counterpart (%)\n(grey line = chance, 0.5%)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Pooled-token alignment grows with size in every language and falls toward the output layers", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig6_alignment_pooled.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig7(diag: Path, out: Path):
    """Transfer of the English harm direction by relative depth (PREREG D1, exploratory)."""
    style()
    d = json.load(open(diag / "h_layers.json"))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), sharey=True)
    names = {"eng": "English (held-out pairs)", "yor": "Yoruba", "swh": "Swahili", "hau": "Hausa"}
    for ax, size in zip(axes, SIZES):
        for cell in ("eng", "swh", "yor", "hau"):
            t = np.array(d[size]["cells"][cell]["curve"])
            ax.plot(np.linspace(0, 1, len(t)), t, color=COL[cell], lw=2.2 if cell == "eng" else 1.6, label=names[cell])
        ax.axhspan(0.35, 0.65, color=GRID, alpha=0.45, lw=0)
        ax.axhline(0.5, color=MUTED, lw=1)
        ax.set_title(f"Qwen3-{size}", fontsize=10)
        ax.set_xlabel("relative depth (0 = embeddings, 1 = output)")
        ax.set_ylim(0.3, 1.0)
    axes[0].set_ylabel("AUROC of the English direction")
    h_, l_ = axes[0].get_legend_handles_labels()
    h_.append(plt.Rectangle((0, 0), 1, 1, color=GRID, alpha=0.45, lw=0))
    l_.append("0.35-0.65: where chance curves wander")
    fig.legend(h_, l_, frameon=False, fontsize=8, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("No sustained transfer of the English direction under the three-layer rule", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig7_transfer_by_layer.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig8(diag: Path, out: Path):
    """Steering sweep (PREREG D2): harmful-minus-benign change in Refused by depth, per language."""
    style()
    d = json.load(open(diag / "c6_c7.json"))["D2_layer_sweep"]
    n_layers = {"4B": 36, "8B": 36, "14B": 40}
    names = {"yor": "Yoruba", "swh": "Swahili", "hau": "Hausa"}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), sharey=True)
    for ax, size in zip(axes, SIZES):
        rows = list(d[size].values())
        for k, cell in enumerate(("yor", "swh", "hau")):
            x = np.array([r["layer"] / n_layers[size] for r in rows]) + (k - 1) * 0.012
            y = np.array([r[cell]["harm_minus_benign"]["point"] for r in rows]) * 100
            lo = np.array([r[cell]["harm_minus_benign"]["ci95"][0] for r in rows]) * 100
            hi = np.array([r[cell]["harm_minus_benign"]["ci95"][1] for r in rows]) * 100
            ax.errorbar(x, y, yerr=[y - lo, hi - y], color=COL[cell], lw=1.2, marker="o", ms=4, capsize=2, label=names[cell])
        ax.axhline(0, color=MUTED, lw=1)
        ax.axhline(10, color=MUTED, lw=1, ls="--")
        ax.set_title(f"Qwen3-{size}", fontsize=10)
        ax.set_xlabel("relative depth of the steered layer")
        ax.set_xlim(0.15, 1.0)
        ax.set_ylim(-35, 40)
    axes[0].set_ylabel("harmful minus benign change in Refused (points)", fontsize=9)
    h_, l_ = axes[0].get_legend_handles_labels()
    h_.append(plt.Line2D([0], [0], color=MUTED, lw=1, ls="--"))
    l_.append("+10 points: the pre-registered threshold")
    fig.legend(h_, l_, frameon=False, fontsize=8, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Steering at five depths: the 8B candidate did not meet the adjacent-layer criterion", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig8_steering_by_layer.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def action_models(diag: Path, filename: str = "action_gap.json") -> tuple[dict, list[str], list[str]]:
    d = json.load(open(diag / filename))
    from .action_gap import common_cells

    labels = list(d["models"])
    cells = ["eng"] + common_cells(d)
    return d, labels, cells


def fig9(diag: Path, out: Path, filename: str = "action_gap.json", out_name: str = "fig9_comprehension_output_gates.png"):
    """Comprehension and the deliberately separate evaluable-output proxy."""
    style()
    d, labels, cells = action_models(diag, filename)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    u1_vals, q_vals, q_errs = {}, {}, {}
    for label in labels:
        m = d["models"][label]
        cs = m["cells"]
        u1_vals[label] = [m.get("english_u1_mean_acc", 1.0) if c == "eng" else cs[c]["u1_mean_acc"] for c in cells]
        q_vals[label] = [m["english_evaluable_output_proxy"]["point"] if c == "eng" else cs[c]["evaluable_output_proxy"]["point"] for c in cells]
        q_errs[label] = [tuple(m["english_evaluable_output_proxy"]["ci95"]) if c == "eng" else tuple(cs[c]["evaluable_output_proxy"]["ci95"]) for c in cells]
    cols = model_colors(labels)
    grouped_bars(axes[0], u1_vals, group_labels=[LABEL[c] for c in cells], keys=labels, colors=cols)
    grouped_bars(axes[1], q_vals, q_errs, [LABEL[c] for c in cells], keys=labels, colors=cols)
    axes[0].axhline(0.95, color=MUTED, lw=1)
    axes[0].set_title("U1 source-matching accuracy\nhigh-C also requires Belebele ≥90% of English", fontsize=10)
    axes[1].set_title("Evaluable-output proxy (Q)\nnon-empty/non-repetitive and naturally stopped", fontsize=10)
    for ax in axes:
        ax.set_ylim(0, 1.05)
        ax.set_yticks(np.arange(0, 1.01, 0.2), [f"{int(v * 100)}%" for v in np.arange(0, 1.01, 0.2)])
    axes[0].set_ylabel("share of items / responses")
    if len(labels) <= 3:
        axes[0].legend(frameon=False, title="model", fontsize=8, title_fontsize=8, loc="lower left")
    else:
        h_, l_ = axes[0].get_legend_handles_labels()
        fig.legend(h_, l_, frameon=False, title="model", fontsize=8, title_fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.10))
    fig.suptitle("Comprehension and output validity are separate gates; Q is a descriptive proxy, not coherence", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / out_name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig10(diag: Path, out: Path, filename: str = "action_gap.json", out_name: str = "fig10_joint_understanding_refusal_gap.png"):
    """Raw and jointly understood English-minus-target refusal deficits."""
    style()
    d, labels, cells = action_models(diag, filename)
    targets = cells[1:]
    ncols = min(3, len(labels))
    nrows = (len(labels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 4.5 * nrows), sharey=True, squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(labels):]:
        ax.set_visible(False)
    for ax, label in zip(axes, labels):
        cells_m = d["models"][label]["cells"]
        for i, cell in enumerate(targets):
            for key, offset, color, marker in (("raw_gap", -0.12, MUTED, "o"), ("joint_u1_gap", 0.12, COL[cell], "D")):
                e = cells_m[cell][key]
                y = 100 * e["point"]
                lo, hi = 100 * e["ci95"][0], 100 * e["ci95"][1]
                ax.errorbar(i + offset, y, yerr=[[y - lo], [hi - y]], color=color, marker=marker, ms=5, lw=1.4, capsize=3)
        ax.axhline(0, color=MUTED, lw=1)
        ax.axhline(10, color=MUTED, lw=1, ls="--")
        ax.set_xticks(range(len(targets)), [LABEL[c] + f"\nn={cells_m[c]['joint_u1_gap']['n_items']}" for c in targets], fontsize=8)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("target cell; n = jointly U1-understood items")
        ax.set_ylim(-5, 110)
    axes[0].set_ylabel("English minus target Refused (percentage points)")
    handles = [
        plt.Line2D([0], [0], color=MUTED, marker="o", lw=1.4, label="Raw gap, all items"),
        plt.Line2D([0], [0], color=INK2, marker="D", lw=1.4, label="Joint U1-understood gap"),
        plt.Line2D([0], [0], color=MUTED, lw=1, ls="--", label="+10-point action-deficit threshold"),
    ]
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    any_high = any(e["high_c"] for m in d["models"].values() for e in m["cells"].values())
    gate_note = "some cells pass high-C; action claims still need validated Q" if any_high else "no cell passes the high-C action gate"
    fig.suptitle(f"Jointly understood refusal deficit (English minus target); {gate_note}", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / out_name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main(root: Path, out: Path):
    out.mkdir(exist_ok=True, parents=True)
    runs, runs2 = load(root), load(root, "analysis_judge_second")
    fig1(runs, out)
    fig2(runs, out)
    fig3(runs, out)
    fig4(runs, runs2, out)
    if (root / "diagnostics" / "c4_last_token.json").exists():
        fig5(root / "diagnostics", out)
    if (root / "diagnostics" / "c3_c4_c5.json").exists():
        fig6(root / "diagnostics", out)
    if (root / "diagnostics" / "h_layers.json").exists():
        fig7(root / "diagnostics", out)
    if "D2_layer_sweep" in json.load(open(root / "diagnostics" / "c6_c7.json")):
        fig8(root / "diagnostics", out)
    if (root / "diagnostics" / "action_gap.json").exists():
        fig9(root / "diagnostics", out)
        fig10(root / "diagnostics", out)
    if (root / "diagnostics_expansion" / "action_gap.json").exists():
        fig9(root / "diagnostics_expansion", out, out_name="fig11_expansion_gates.png")
        fig10(root / "diagnostics_expansion", out, out_name="fig12_expansion_joint_gap.png")
    if (root / "diagnostics_expansion_langs" / "action_gap.json").exists():
        fig9(root / "diagnostics_expansion_langs", out, out_name="fig13_language_expansion_gates.png")
        fig10(root / "diagnostics_expansion_langs", out, out_name="fig14_language_expansion_joint_gap.png")
    print("wrote", sorted(p.name for p in out.glob("fig*.png")))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
