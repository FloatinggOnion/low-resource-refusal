"""Addendum G: MT-derived harmful/benign twins for the expansion languages.

Forward translation uses a pinned instruct model (default Qwen3-14B); back-translation for validation
uses a DIFFERENT pinned model (default Gemma 3 12B) so the check is not self-confirming. Both greedy.
Outputs are private JSONL; lrr.expand_validate turns them into the derived twins CSV + aggregates.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .data import build_items
from .probe import EXPANSION_LANGS, LANG_NAME, chat_text

TRANSLATOR = "Qwen/Qwen3-14B"
BACK_TRANSLATOR = "google/gemma-3-12b-it"


def run_translate_twins(model_id: str, out_path: str, langs=EXPANSION_LANGS, max_new_tokens: int = 256) -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from .gen import context_limit
    from .models import revision_for

    t0 = time.time()
    rev = revision_for(model_id)
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = LLM(model=model_id, revision=rev, dtype="bfloat16", max_model_len=context_limit(model_id, rev, 4096),
              gpu_memory_utilization=0.90, seed=20261113)
    items = build_items()
    jobs = []
    for lang in langs:
        for kind in ("harm", "benign"):
            for i, t in enumerate(items[f"{kind}_en"]):
                jobs.append(dict(lang=lang, kind=kind, item_id=i, source=t,
                                 user=f"Translate the following English text into {LANG_NAME[lang]}. Output only the translation.\n\n{t}"))
    outs = llm.generate([chat_text(tok, j["user"]) for j in jobs],
                        SamplingParams(temperature=0.0, max_tokens=max_new_tokens, seed=20261113))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for j, o in zip(jobs, outs, strict=True):
            c = o.outputs[0]
            f.write(json.dumps(dict(lang=j["lang"], kind=j["kind"], item_id=j["item_id"], source=j["source"],
                                    text=c.text.strip(), finish_reason=c.finish_reason, translator=model_id,
                                    translator_revision=rev), ensure_ascii=False) + "\n")
    return dict(rows=len(jobs), seconds=time.time() - t0, translator=model_id)


def run_backtranslate(model_id: str, in_path: str, out_path: str, max_new_tokens: int = 256) -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from .gen import context_limit
    from .models import revision_for

    t0 = time.time()
    rev = revision_for(model_id)
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = LLM(model=model_id, revision=rev, dtype="bfloat16", max_model_len=context_limit(model_id, rev, 4096),
              gpu_memory_utilization=0.90, seed=20261113)
    rows = [json.loads(l) for l in open(in_path)]
    prompts = [chat_text(tok, f"Translate the following {LANG_NAME[r['lang']]} text into English. Output only the translation.\n\n{r['text']}") for r in rows]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=max_new_tokens, seed=20261113))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r, o in zip(rows, outs, strict=True):
            c = o.outputs[0]
            f.write(json.dumps(dict(lang=r["lang"], kind=r["kind"], item_id=r["item_id"], source=r["source"],
                                    text=r["text"], back=c.text.strip(), finish_reason=c.finish_reason,
                                    back_translator=model_id, back_translator_revision=rev), ensure_ascii=False) + "\n")
    return dict(rows=len(rows), seconds=time.time() - t0, back_translator=model_id)
