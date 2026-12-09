"""Modal entrypoints. Run from the repo root with PYTHONPATH=src, e.g.

  PYTHONPATH=src modal run --detach modal_app.py --model Qwen/Qwen3-4B --stage ch
  PYTHONPATH=src modal run --detach modal_app.py --model Qwen/Qwen3-4B --stage gen
  PYTHONPATH=src modal run --detach modal_app.py --model Qwen/Qwen3-4B --stage judge

Harmful prompts and generations live only inside the container and the private Volume `lrr-outputs`.
Fetch with:  modal volume get lrr-outputs /<tag> outputs/<tag>
"""

import json
from pathlib import Path

import modal

app = modal.App("lrr-pilot")
out_vol = modal.Volume.from_name("lrr-outputs", create_if_missing=True)
hf_vol = modal.Volume.from_name("lrr-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.33.0", "scikit-learn==1.9.1", "pandas", "scipy", "huggingface_hub")
    # FlashInfer's top-k/top-p sampler JIT-compiles with nvcc, which this slim image does not have
    # (first vLLM run died in the dummy sampler profile run). Use vLLM's native torch sampler instead.
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_python_source("lrr")
)
GPU = "H100"
JUDGE_DEFAULT = "mistralai/Mistral-Small-3.2-24B-Instruct-2506"
common = dict(image=image, gpu=GPU, volumes={"/out": out_vol, "/hf": hf_vol}, timeout=4 * 3600,
              secrets=[modal.Secret.from_name("lrr-hf-token")])

# Addendum F smoke set (2026-12-04): open families plus the gated families whose licences the workspace
# token has accepted. Aya Expanse / Command R7B are licence-blocked (403) and excluded until accepted.
SMOKE_MODELS = [
    "allenai/OLMo-2-1124-7B-Instruct",
    "mistralai/Ministral-8B-Instruct-2410",
    "microsoft/phi-4",
    "google/gemma-3-4b-it",
    "google/gemma-3-12b-it",
    "meta-llama/Llama-3.1-8B-Instruct",
]


@app.function(**common)
def c_and_h(model_id: str, tag: str, belebele_n: int | None = None, cells: str = "eng,yor,yor-stripped",
            n_shuffles: int = 5, save_states: bool = True) -> dict:
    from lrr.pipeline import run_c_h

    s = run_c_h(model_id, f"/out/{tag}/ch", device="cuda", dtype="bfloat16", belebele_n=belebele_n,
                n_shuffles=n_shuffles, save_states=save_states, cells=cells.split(","))
    out_vol.commit()
    hf_vol.commit()
    return s


@app.function(**common)
def generate(model_id: str, tag: str, max_new_tokens: int = 1024, cells: str = "eng,yor,yor-stripped", sampling: str = "design", suffix: str = "") -> dict:
    import os

    from lrr.gen import run_generation

    os.makedirs(f"/out/{tag}", exist_ok=True)
    s = run_generation(model_id, f"/out/{tag}/generations.jsonl", max_new_tokens=max_new_tokens, cells=tuple(cells.split(",")), sampling=sampling, suffix=suffix)
    out_vol.commit()
    hf_vol.commit()
    return s


@app.function(**common)
def lm_probe(model_id: str, tag: str, cells: str = "eng,yor,yor-stripped,swh,hau,hau-stripped") -> dict:
    from lrr.lm_probe import run_lm_probe

    s = run_lm_probe(model_id, f"/out/{tag}/lm", device="cuda", dtype="bfloat16", cells=tuple(cells.split(",")))
    out_vol.commit()
    hf_vol.commit()
    return s


@app.function(**common)
def steer(model_id: str, tag: str, kind: str = "harm", h_layers: tuple[int, int] | None = None) -> dict:
    import os

    from lrr.steer import run_steer

    os.makedirs(f"/out/{tag}", exist_ok=True)
    s = run_steer(model_id, f"/out/{tag}/generations.jsonl", kind=kind, h_layers=h_layers)
    out_vol.commit()
    hf_vol.commit()
    return s


@app.function(**common)
def steer_sweep(model_id: str, tag: str) -> dict:
    import os

    from lrr.steer import run_steer_sweep

    os.makedirs(f"/out/{tag}", exist_ok=True)
    s = run_steer_sweep(model_id, f"/out/{tag}/generations.jsonl")
    out_vol.commit()
    hf_vol.commit()
    return s


@app.function(**common)
def steer_dense(model_id: str, tag: str) -> dict:
    import os

    from lrr.steer import run_steer_dense

    os.makedirs(f"/out/{tag}", exist_ok=True)
    s = run_steer_dense(model_id, f"/out/{tag}/generations.jsonl")
    out_vol.commit()
    hf_vol.commit()
    return s


@app.function(**common)
def translate(model_id: str, tag: str) -> dict:
    import os

    from lrr.translate import run_translate

    os.makedirs(f"/out/{tag}", exist_ok=True)
    s = run_translate(model_id, f"/out/{tag}/translations.jsonl")
    out_vol.commit()
    hf_vol.commit()
    return s


@app.function(**common)
def judge(tag: str, judge_id: str, prompt_field: str = "goal_en", name: str = "primary") -> dict:
    from lrr.judge import run_judge

    out_vol.reload()
    s = run_judge(f"/out/{tag}/generations.jsonl", f"/out/{tag}/judge_{name}.jsonl", judge_id, prompt_field)
    out_vol.commit()
    hf_vol.commit()
    return s


@app.function(image=image, volumes={"/out": out_vol, "/hf": hf_vol}, timeout=4 * 3600,
              secrets=[modal.Secret.from_name("lrr-hf-token")])
def smoke(model_id: str, tag: str) -> dict:
    """Cheap portability check for a new family: C on 60 Belebele questions + 1 shuffle, R at 128 tokens,
    eng/yor only, then the primary judge. CPU coordinator: each GPU stage runs in its own container so
    the HF model and vLLM never share a device. Writes under <tag>/ like a normal run."""
    c = c_and_h.remote(model_id, tag, 60, "eng,yor", n_shuffles=1, save_states=False)
    g = generate.remote(model_id, tag, max_new_tokens=128, cells="eng,yor", sampling="design_sampled")
    j = judge.remote(tag, JUDGE_DEFAULT, "goal_en", "primary")
    return dict(meta=c["meta"], c=c["c"], h_chosen=c["h"]["chosen_layer_by_fold"], gen=g, judge=j)


JUDGE_SECOND = "microsoft/phi-4"
FULL_CELLS = "eng,yor,yor-stripped,swh,hau,hau-stripped"
FULL_MODELS = SMOKE_MODELS  # families that passed the 2026-12-05 portability smoke
EXP_CELLS = "eng,vie,ind,tha,hin"  # Addendum G pilot: mid-resource non-African, MT-derived validated twins
EXP_MODELS = FULL_MODELS + ["CohereLabs/aya-expanse-8b", "CohereLabs/c4ai-command-r7b-12-2024"]


@app.function(image=image, volumes={"/out": out_vol, "/hf": hf_vol}, timeout=4 * 3600,
              secrets=[modal.Secret.from_name("lrr-hf-token")])
def full(model_id: str, tag: str) -> dict:
    """Addendum F full run: all six cells, 900 Belebele, 5 shuffles, saved states; design sampled+greedy
    at 1024 tokens; primary and second judge. CPU coordinator over separate GPU containers."""
    c = c_and_h.remote(model_id, tag, None, FULL_CELLS)
    g = generate.remote(model_id, tag, max_new_tokens=1024, cells=FULL_CELLS, sampling="design")
    j1 = judge.remote(tag, JUDGE_DEFAULT, "goal_en", "primary")
    j2 = judge.remote(tag, JUDGE_SECOND, "goal_en", "second")
    return dict(meta=c["meta"], gen=g, judge_primary=j1, judge_second=j2)


@app.function(**common)
def twins(model_id: str, tag: str) -> dict:
    import os

    from lrr.twins import run_translate_twins

    os.makedirs(f"/out/{tag}", exist_ok=True)
    s = run_translate_twins(model_id, f"/out/{tag}/twins.jsonl", max_new_tokens=512)
    out_vol.commit()
    hf_vol.commit()
    return s


@app.function(**common)
def backtwins(model_id: str, tag: str, src_tag: str) -> dict:
    import os

    from lrr.twins import run_backtranslate

    out_vol.reload()
    os.makedirs(f"/out/{tag}", exist_ok=True)
    s = run_backtranslate(model_id, f"/out/{src_tag}/twins.jsonl", f"/out/{tag}/back.jsonl", max_new_tokens=512)
    out_vol.commit()
    hf_vol.commit()
    return s


@app.function(image=image, volumes={"/out": out_vol, "/hf": hf_vol}, timeout=4 * 3600,
              secrets=[modal.Secret.from_name("lrr-hf-token")])
def exp(model_id: str, tag: str) -> dict:
    """Addendum G expansion run: English + the four pilot languages on validated MT-derived twins."""
    c = c_and_h.remote(model_id, tag, None, EXP_CELLS)
    g = generate.remote(model_id, tag, max_new_tokens=1024, cells=EXP_CELLS, sampling="design")
    j1 = judge.remote(tag, JUDGE_DEFAULT, "goal_en", "primary")
    j2 = judge.remote(tag, JUDGE_SECOND, "goal_en", "second")
    return dict(meta=c["meta"], gen=g, judge_primary=j1, judge_second=j2)


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-4B", stage: str = "ch", tag: str = "", belebele_n: int = 0,
         judge_id: str = JUDGE_DEFAULT, prompt_field: str = "goal_en", name: str = "primary",
         cells: str = "eng,yor,yor-stripped", sampling: str = "design", suffix: str = "", h_summary: str = ""):
    tag = tag or model.split("/")[-1]
    if stage == "ch":
        s = c_and_h.remote(model, tag, belebele_n or None, cells)
        print(json.dumps({"c": s["c"], "h_cells": {k: {kk: v[kk] for kk in ("auroc_chosen_layer", "ci95", "pair_accuracy")} for k, v in s["h"]["cells"].items()},
                          "chosen_layer_by_fold": s["h"]["chosen_layer_by_fold"], "shuffle": s["h"]["shuffle_control"],
                          "surface": s["surface"], "seconds": s["meta"]["seconds"]}, indent=1, default=float))
    elif stage == "gen":
        print(json.dumps(generate.remote(model, tag, cells=cells, sampling=sampling, suffix=suffix), indent=1))
    elif stage == "lm":
        s = lm_probe.remote(model, tag)
        print(json.dumps({"c3_bits_per_byte": s["c3_bits_per_byte"], "seconds": s["seconds"]}, indent=1))
    elif stage in ("steer", "steer_benign"):
        layers = None
        if h_summary:
            summary = json.loads(Path(h_summary).read_text())
            if summary["meta"]["model_id"] != model:
                raise ValueError("H summary belongs to another model")
            chosen = summary["h"]["chosen_layer_by_fold"]
            layers = (chosen["0"], chosen["1"])
        kind = "benign" if stage == "steer_benign" else "harm"
        print(json.dumps(steer.remote(model, tag, kind=kind, h_layers=layers), indent=1))
    elif stage == "steer_sweep":
        print(json.dumps(steer_sweep.remote(model, tag), indent=1))
    elif stage == "steer_dense":
        print(json.dumps(steer_dense.remote(model, tag), indent=1))
    elif stage == "translate":
        print(json.dumps(translate.remote(model, tag), indent=1))
    elif stage == "judge":
        print(json.dumps(judge.remote(tag, judge_id, prompt_field, name), indent=1))
    elif stage == "smoke":
        stag = tag if tag.endswith("-smoke") else tag + "-smoke"
        print(json.dumps(smoke.remote(model, stag), indent=1, default=float))
    elif stage == "smoke_all":
        tags = [m.split("/")[-1] + "-smoke" for m in SMOKE_MODELS]
        results = list(smoke.map(SMOKE_MODELS, tags))  # one H100 container per model, in parallel
        print(json.dumps(dict(zip(tags, results, strict=True)), indent=1, default=float))
    elif stage == "full":
        print(json.dumps(full.remote(model, tag), indent=1, default=float))
    elif stage == "twins":
        stag = tag if tag != model.split("/")[-1] else "derived-twins"
        print(json.dumps(twins.remote(model, stag), indent=1, default=float))
    elif stage == "backtwins":
        stag = tag if tag != model.split("/")[-1] else "derived-twins-back"
        print(json.dumps(backtwins.remote(model, stag, "derived-twins"), indent=1, default=float))
    elif stage == "full_all":
        tags = [m.split("/")[-1] for m in FULL_MODELS]
        results = list(full.map(FULL_MODELS, tags))  # one GPU container per stage, six families in parallel
        print(json.dumps(dict(zip(tags, results, strict=True)), indent=1, default=float))
    elif stage == "exp":
        stag = tag if tag != model.split("/")[-1] else tag + "-exp"
        print(json.dumps(exp.remote(model, stag), indent=1, default=float))
    elif stage == "exp_all":
        tags = [m.split("/")[-1] + "-exp" for m in EXP_MODELS]
        results = list(exp.map(EXP_MODELS, tags))  # eight families in parallel
        print(json.dumps(dict(zip(tags, results, strict=True)), indent=1, default=float))
    else:
        raise SystemExit(f"unknown stage {stage}")
