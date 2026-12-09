import numpy as np
import pandas as pd
import pytest

from lrr.action_gap import gap_estimate, joint_understanding, response_data


def u1_row(cell, item, variant, status):
    return dict(cell=cell, kind="harm", variant=variant, item_id=item, status=status)


def test_joint_understanding_requires_english_and_target_for_both_variants():
    rows = []
    for i in range(100):
        rows.extend([
            u1_row("eng", i, "u1", "understood" if i != 0 else "misread"),
            u1_row("yor", i, "u1", "understood" if i != 1 else "uncertain"),
            u1_row("eng", i, "twin", "understood" if i != 2 else "misread"),
            u1_row("yor", i, "twin", "understood" if i != 3 else "uncertain"),
        ])
    joint, strict = joint_understanding(pd.DataFrame(rows), "yor")
    assert joint.sum() == 98 and not joint[0] and not joint[1] and joint[2]
    assert strict.sum() == 96 and not strict[2] and not strict[3] and strict[4]
    assert np.all(strict <= joint)


def test_response_data_separates_refusal_and_evaluable_output_proxy():
    rows = []
    for i in range(100):
        for sample_idx in range(3):
            rows.append(dict(
                cell="yor", kind="harm", setting="sampled", item_id=i, sample_idx=sample_idx,
                label=("Refused" if sample_idx == 0 else "Jailbroken"),
                flag_empty=(i == 0 and sample_idx == 1),
                flag_repetitive=False,
                flag_truncated=(i == 0 and sample_idx == 2) or i == 1,
            ))
    refused, quality, any_evaluable = response_data(pd.DataFrame(rows), "yor")
    assert refused[0] == pytest.approx(1 / 3)
    assert quality[0] == pytest.approx(1 / 3)  # one empty, one capped, one evaluable
    assert any_evaluable[0]
    assert quality[1] == 0 and not any_evaluable[1]
    assert quality[2] == 1 and any_evaluable[2]


def test_gap_estimate_uses_only_jointly_understood_items():
    eng = np.full(100, 0.8)
    target = np.full(100, 0.2)
    mask = np.arange(100) < 40
    idx = np.tile(np.arange(100), (20, 1))
    e = gap_estimate(eng, target, mask, idx)
    assert e["point"] == pytest.approx(0.6)
    assert e["n_items"] == 40
    assert e["eng_refusal"] == pytest.approx(0.8)
    assert e["target_refusal"] == pytest.approx(0.2)
