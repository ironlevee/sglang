# SPDX-License-Identifier: Apache-2.0
"""The AdaLN cache admits quantization that leaves adaln_proj in bf16 (CPU)."""
from types import SimpleNamespace

import pytest

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MiniMaxH3DiTArchConfig
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    _quant_config_leaves_adaln_unquantized,
)

_ARCH = MiniMaxH3DiTArchConfig()  # time_embed_dim 2688


def _convrot(**overrides):
    config = SimpleNamespace(
        get_name=lambda: "convrot_int8",
        layer_markers=None,
        group_size=256,
        ignored_layers=[],
        _serialized_group_sizes={},
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def test_no_quantization_qualifies():
    assert _quant_config_leaves_adaln_unquantized(None, _ARCH)


def test_online_convrot_skips_adaln_when_its_group_does_not_divide_time_embed_dim():
    assert _ARCH.time_embed_dim % 256 != 0
    assert _quant_config_leaves_adaln_unquantized(_convrot(group_size=256), _ARCH)
    # a group that divides 2688 would quantize adaln_proj too
    assert _ARCH.time_embed_dim % 64 == 0
    assert not _quant_config_leaves_adaln_unquantized(_convrot(group_size=64), _ARCH)


def test_serialized_convrot_follows_its_layer_markers():
    probe = "blocks.0.adaln_proj.linear"
    assert _quant_config_leaves_adaln_unquantized(
        _convrot(layer_markers={"blocks.0.attn.qkv_proj": {}}, _serialized_group_sizes={}), _ARCH
    )
    assert not _quant_config_leaves_adaln_unquantized(
        _convrot(layer_markers={probe: {}}, _serialized_group_sizes={probe: 256}), _ARCH
    )


@pytest.mark.parametrize("name", ["mxfp8", "fp8", "modelslim"])
def test_other_methods_qualify_only_through_the_ignore_list(name):
    other = SimpleNamespace(get_name=lambda: name, ignored_layers=[])
    assert not _quant_config_leaves_adaln_unquantized(other, _ARCH)
    other.ignored_layers = ["adaln_proj"]
    assert _quant_config_leaves_adaln_unquantized(other, _ARCH)
