# SPDX-License-Identifier: Apache-2.0
"""Offline H3 LoRA merge: delta math, rounding-loss refusal, byte-for-byte passthrough (CPU)."""
import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from sglang.multimodal_gen.tools.merge_minimax_h3_lora import main, rounding_loss


def _checkpoint(tmp_path, *, w_scale):
    base = tmp_path / "base"
    base.mkdir()
    torch.manual_seed(0)
    w = (torch.randn(8, 6) * w_scale).to(torch.bfloat16)
    other = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    save_file({"blocks.0.mlp.fc1.weight": w, "norm.weight": other}, str(base / "model-00001-of-00001.safetensors"))
    (base / "config.json").write_text("{}")
    return base, w, other


def _adapter(tmp_path, *, scale):
    a = (torch.randn(2, 6) * scale).to(torch.bfloat16)
    b = (torch.randn(8, 2) * scale).to(torch.bfloat16)
    path = tmp_path / "lora.safetensors"
    save_file({"blocks.0.mlp.fc1.lora_A.weight": a, "blocks.0.mlp.fc1.lora_B.weight": b}, str(path))
    return path, a, b


def test_merges_b_times_a_and_copies_the_rest(tmp_path):
    base, w, other = _checkpoint(tmp_path, w_scale=1.0)
    lora, a, b = _adapter(tmp_path, scale=1.0)
    out = tmp_path / "out"
    assert main([str(base), str(lora), str(out), "--scale", "0.5"]) == 0
    merged = load_file(str(out / "transformer/model-00001-of-00001.safetensors"))
    expected = (w.float() + 0.5 * (b.float() @ a.float())).to(torch.bfloat16)
    torch.testing.assert_close(merged["blocks.0.mlp.fc1.weight"], expected)
    torch.testing.assert_close(merged["norm.weight"], other)
    assert (out / "transformer/config.json").exists()
    report = json.loads((out / "merge_report.json").read_text())
    assert report["merged_tensors"] == 1 and report["rounding_loss"] < 0.5


def test_refuses_an_update_below_the_base_precision(tmp_path):
    base, w, _ = _checkpoint(tmp_path, w_scale=1.0)
    lora, a, b = _adapter(tmp_path, scale=1e-3)  # 1e-6 relative: well under bf16's 2^-8
    lost, total = rounding_loss(w, b.float() @ a.float())
    assert (lost / total) ** 0.5 > 0.9
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="rounding"):
        main([str(base), str(lora), str(out)])
    assert not (out / "transformer").exists()
    # the limit is a knob: 1.0 disables the refusal
    assert main([str(base), str(lora), str(out), "--max-rounding-loss", "1.0"]) == 0
