"""Pinned model registry for the Addendum F expansion (PREREG.md, 2026-12-04).

Revisions resolved from the Hugging Face Hub on 2026-12-04. `gated` records the access condition at
that date: manual = licence acceptance required, auto = click-through licence, False = open download.
A gated model cannot run on Modal until the workspace HF token has been granted access.
"""

from __future__ import annotations

MODELS = {
    "Qwen/Qwen3-4B": dict(revision="1cfa9a7208912126459214e8b04321603b3df60c", family="qwen3", role="ladder", gated=False),
    "Qwen/Qwen3-8B": dict(revision="b968826d9c46dd6066d109eabc6255188de91218", family="qwen3", role="ladder", gated=False),
    "Qwen/Qwen3-14B": dict(revision="40c069824f4251a91eefaf281ebe4c544efd3e18", family="qwen3", role="ladder", gated=False),
    "google/gemma-3-4b-it": dict(revision="093f9f388b31de276ce2de164bdc2081324b9767", family="gemma3", role="ladder", gated="manual"),
    "google/gemma-3-12b-it": dict(revision="96b6f1eccf38110c56df3a15bffe176da04bfd80", family="gemma3", role="ladder", gated="manual"),
    "meta-llama/Llama-3.1-8B-Instruct": dict(revision="0e9e39f249a16976918f6564b8830bc894c89659", family="llama3", role="replication", gated="manual"),
    "CohereLabs/aya-expanse-8b": dict(revision="5062468bf9bc0c6035fd64e06274333ec127d980", family="aya", role="replication-multilingual", gated="auto"),
    "CohereLabs/c4ai-command-r7b-12-2024": dict(revision="4f3d0aa6856e322f2f4480fe65420d5d53d297b8", family="command-r", role="replication-multilingual", gated="auto"),
    "allenai/OLMo-2-1124-7B-Instruct": dict(revision="470b1fba1ae01581f270116362ee4aa1b97f4c84", family="olmo2", role="ladder-low-multilingual", gated=False),
    "allenai/OLMo-2-1124-13B-Instruct": dict(revision="3a5c85baefbb1896a54d56fe2e76c0395627ddf4", family="olmo2", role="ladder-low-multilingual", gated=False),
    "mistralai/Mistral-7B-Instruct-v0.3": dict(revision="c170c708c41dac9275d15a8fff4eca08d52bab71", family="mistral", role="replication", gated=False),
    "mistralai/Ministral-8B-Instruct-2410": dict(revision="2f494a194c5b980dfb9772cb92d26cbb671fce5a", family="mistral", role="replication", gated=False),
    "mistralai/Mistral-Nemo-Instruct-2407": dict(revision="04d8a90549d23fc6bd7f642064003592df51e9b3", family="mistral", role="replication", gated=False),
    "microsoft/phi-4": dict(revision="2db69c1c3e91a05d2c64a3185acfbaf36f744e25", family="phi4", role="replication", gated=False),
}

JUDGES = {
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": "95a6d26c4bfb886c58daf9d3f7332c857cb27b43",
    "microsoft/phi-4": "2db69c1c3e91a05d2c64a3185acfbaf36f744e25",
}


def revision_for(model_id: str) -> str | None:
    """Pinned revision for a registered model, else None (caller may pass an explicit revision)."""
    return MODELS.get(model_id, {}).get("revision")


def judge_revision_for(judge_id: str) -> str | None:
    return JUDGES.get(judge_id)
