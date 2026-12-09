import re

from lrr.action_gap import common_cells, markdown
from lrr.lm_probe import separator_id
from lrr.models import JUDGES, MODELS, judge_revision_for, revision_for
from lrr.probe import chat_text, thinking_supported


class TokPlain:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        if "enable_thinking" in kw:
            raise TypeError("unexpected keyword argument 'enable_thinking'")
        return "PLAIN"


class TokThink:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return "THINK" if kw.get("enable_thinking") is False else "PLAIN"


class Tok:
    def __init__(self, bos, eos):
        self.bos_token_id, self.eos_token_id = bos, eos


def test_registry_revisions_are_pinned_commits():
    assert len(MODELS) >= 14
    for repo, entry in MODELS.items():
        assert re.fullmatch(r"[0-9a-f]{40}", entry["revision"]), repo
        assert entry["family"] and entry["role"]
    for judge, rev in JUDGES.items():
        assert re.fullmatch(r"[0-9a-f]{40}", rev), judge
    assert revision_for("Qwen/Qwen3-4B") == MODELS["Qwen/Qwen3-4B"]["revision"]
    assert revision_for("some/unregistered-model") is None
    assert judge_revision_for("some/unregistered-judge") is None


def test_chat_text_falls_back_when_template_rejects_thinking_kwarg():
    assert thinking_supported(TokThink())
    assert not thinking_supported(TokPlain())
    assert chat_text(TokThink(), "x") == "THINK"
    assert chat_text(TokPlain(), "x") == "PLAIN"


def test_separator_uses_bos_else_eos():
    assert separator_id(Tok(None, 7)) == 7  # Qwen: no BOS, EOS = <|endoftext|>
    assert separator_id(Tok(2, 7)) == 2  # Llama/Gemma/Mistral: BOS


def test_context_limit_clamps_to_model_config(monkeypatch):
    import sys
    from types import SimpleNamespace

    from lrr import gen

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(max_position_embeddings=4096))))
    assert gen.context_limit("olmo", None, 6144) == 4096
    assert gen.context_limit("olmo", None, 2048) == 2048


def test_load_model_assigns_pad_token_when_missing(monkeypatch):
    import sys
    from types import SimpleNamespace

    from lrr import pipeline

    class FakeModel:
        def to(self, device):
            return self

        def eval(self):
            return self

    tok = SimpleNamespace(pad_token=None, eos_token="E")
    model = FakeModel()
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tok),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: model)))
    _, out = pipeline.load_model("some/model", "cpu", "float32")
    assert out.pad_token == "E"


def test_common_cells_and_markdown_are_model_agnostic():
    def cell():
        return dict(
            u1_mean_acc=0.5, belebele_relative_to_english=0.5, high_c=False,
            evaluable_output_proxy=dict(point=0.2, ci95=[0.1, 0.3]),
            raw_gap=dict(point=0.8, ci95=[0.7, 0.9], n_items=100),
            joint_u1_gap=dict(point=0.8, ci95=[0.7, 0.9], n_items=20),
            joint_strict_gap=dict(point=0.8, ci95=[0.7, 0.9], n_items=10),
        )

    res = {"models": {"gemma-3-4b": {"cells": {"yor": cell(), "swh": cell()}}, "llama-3.1-8b": {"cells": {"yor": cell(), "hau": cell()}}}}
    assert common_cells(res) == ["yor"]
    md = markdown(res)
    assert "| gemma-3-4b | swh |" in md and "| llama-3.1-8b | hau |" in md
