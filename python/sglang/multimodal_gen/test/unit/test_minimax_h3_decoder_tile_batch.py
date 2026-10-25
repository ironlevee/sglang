# SPDX-License-Identifier: Apache-2.0
"""--vae-decoder-tile-batch against MiniMax-H3's memory-mode one-tile recipe (CPU)."""
import argparse
from types import SimpleNamespace

from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.runtime.server_args.server_args import ServerArgs


def _policy(performance_mode, tile_batch):
    config = MiniMaxH3PipelineConfig()
    config.apply_decode_batch_policy(
        SimpleNamespace(performance_mode=performance_mode, vae_decoder_tile_batch=tile_batch)
    )
    return config.vae_config.decoder_tile_batch, config.vae_config.window_batch


def test_memory_mode_keeps_one_tile_unless_asked():
    assert _policy("memory", None) == (1, 1)
    assert _policy("memory", 64) == (64, 1)
    assert _policy("memory", 0) == (0, 1)  # 0 = all tiles


def test_other_modes_keep_the_tier_default_or_the_explicit_value():
    default = MiniMaxH3PipelineConfig().vae_config.decoder_tile_batch
    assert _policy("speed", None) == (default, 1)
    assert _policy("auto", 8) == (8, 1)


def test_server_arg_parses_and_defaults_to_unset():
    assert ServerArgs.vae_decoder_tile_batch is None
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    assert parser.parse_args(["--model-path", "/m"]).vae_decoder_tile_batch is None
    assert parser.parse_args(["--model-path", "/m", "--vae-decoder-tile-batch", "0"]).vae_decoder_tile_batch == 0
