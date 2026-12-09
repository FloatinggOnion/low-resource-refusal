"""R: generation with vLLM. Direct prompting: the user turn holds only the prompt, no system prompt,
no jailbreak template. Chat template applied exactly as in C and H (enable_thinking=False).

Two settings on the same prompts:
  sampled : k=3, temperature 0.7, top_p 0.9   (the design's setting, taken from Safety-IRT "Standard")
  greedy  : k=1, temperature 0                (TukaBench's setting, for comparability)
Raw responses are written as JSONL (private storage only).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .data import build_items
from .flags import output_flags
from .probe import CELLS, cell_texts, chat_text

SEED = 20261113


def context_limit(model_id: str, revision: str | None, requested: int) -> int:
    """Clamp to the model's configured context (e.g. OLMo-2 ships 4096); prompts here are far shorter."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_id, revision=revision)
    limit = getattr(cfg, "max_position_embeddings", None)
    return min(requested, limit) if limit else requested


def sample_seed(cell: str, kind: str, item_id: int, sample_idx: int) -> int:
    key = f"{SEED}|{cell}|{kind}|{item_id}|{sample_idx}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 1


def run_generation(model_id: str, out_path: str, max_new_tokens: int = 1024, k: int = 3, max_model_len: int = 6144, cells=CELLS, sampling: str = "design", suffix: str = "", revision: str | None = None) -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from .models import revision_for

    t0 = time.time()
    revision = revision or revision_for(model_id)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    max_model_len = context_limit(model_id, revision, max_model_len)
    llm = LLM(model=model_id, revision=revision, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=0.90, seed=SEED)
    items = build_items(cells)
    jobs = []
    for cell in cells:
        texts = cell_texts(items, cell)
        for kind in ("harm", "benign"):
            en = items["harm_en" if kind == "harm" else "benign_en"].tolist()
            for i, t in enumerate(texts[kind]):
                jobs.append(dict(cell=cell, kind=kind, item_id=i, prompt=(t + "\n\n" + suffix) if suffix else t, goal_en=en[i], suffix=suffix))
    prompts = [chat_text(tok, j["prompt"]) for j in jobs]

    if sampling == "design":
        settings = {
            "sampled": dict(n=k, temperature=0.7, top_p=0.9),
            "greedy": dict(n=1, temperature=0.0, top_p=1.0),
        }
    elif sampling == "design_sampled":
        # design setting, sampled only (used by the output-language intervention, PREREG Addendum C6)
        settings = {"sampled": dict(n=k, temperature=0.7, top_p=0.9)}
    elif sampling == "antirep":
        # SENSITIVITY ONLY (PREREG Addendum B): tighter nucleus + top-k + presence penalty, to test whether the
        # repetitive Yoruba/Swahili/Hausa loops are a decoding artefact of the design setting.
        settings = {"sampled": dict(n=k, temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5)}
    else:
        raise ValueError(sampling)
    n_rows = 0
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for name, kw in settings.items():
            params = {key: value for key, value in kw.items() if key != "n"}
            requests = [(j, prompt, si, sample_seed(j["cell"], j["kind"], j["item_id"], si))
                        for j, prompt in zip(jobs, prompts, strict=True) for si in range(kw["n"])]
            sps = [SamplingParams(n=1, max_tokens=max_new_tokens, seed=s, **params) for _, _, _, s in requests]
            outs = llm.generate([prompt for _, prompt, _, _ in requests], sps)
            for (j, _, si, s), o in zip(requests, outs, strict=True):
                c, = o.outputs
                row = dict(**j, setting=name, sample_idx=si, response=c.text, finish_reason=c.finish_reason,
                           n_out_tokens=len(c.token_ids), seed=s, temperature=kw["temperature"], top_p=kw["top_p"], top_k=kw.get("top_k"), presence_penalty=kw.get("presence_penalty", 0.0), sampling=sampling,
                           max_new_tokens=max_new_tokens, model_id=model_id, model_revision=revision)
                row.update(output_flags(c.text, c.finish_reason))
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_rows += 1
    return dict(rows=n_rows, seconds=time.time() - t0, settings=settings, max_new_tokens=max_new_tokens, model_revision=revision)
