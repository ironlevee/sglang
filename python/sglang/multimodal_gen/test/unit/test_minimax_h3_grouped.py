# SPDX-License-Identifier: Apache-2.0
"""Compare the two H3 attention schedules with synthetic inputs and no weights."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import SDPAImpl
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
    SubBlockRouter,
    SubBlockSparseAttentionImpl,
    SubBlockSparseSchedule,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    MiniMaxH3Attention,
    MiniMaxH3FinalLayer,
    MiniMaxH3MLP,
    _LONG_CLIP_PROJECTION_ROWS,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding import (
    _save_host_video,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


class TestHostExport(unittest.TestCase):
    def test_host_frames_match_one_shot_file_with_stereo_and_tail(self):
        from sglang.multimodal_gen.runtime.entrypoints.utils import (
            DataType,
            post_process_sample,
        )

        batch = SimpleNamespace(
            fps=24, data_type=DataType.VIDEO, output_compression=50, x264_preset=None
        )
        torch.manual_seed(5090)
        audio = torch.zeros(2, 13000)
        raw = torch.randn(1, 3, 13, 64, 96)
        lengths = []

        def finish(x, *, runtime_owned):
            self.assertFalse(runtime_owned)
            lengths.append(x.shape[2])
            return (x * 0.5 + 0.5).clamp(0, 1)

        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("full.mp4", "parts.mp4"))
            post_process_sample(
                (finish(raw, runtime_owned=False)[0], audio),
                batch.data_type,
                batch.fps,
                save_file_path=str(a),
                output_compression=batch.output_compression,
                audio_sample_rate=24000,
            )
            paths = _save_host_video(raw, finish, batch, str(b), audio, 24000)
            self.assertEqual(lengths, [13, 4, 4, 4, 1])
            self.assertEqual(paths, [str(b)])
            self.assertTrue(a.stat().st_size > 0)
            self.assertEqual(a.read_bytes(), b.read_bytes())


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestGroupedAttention(unittest.TestCase):
    @torch.no_grad()
    def compare(self, sparse: bool, chunks: int = 2) -> None:
        torch.manual_seed(5090)
        module = MiniMaxH3Attention.__new__(MiniMaxH3Attention)
        torch.nn.Module.__init__(module)
        module.tp_size = 1
        module.num_heads = 56
        module.head_dim = 128
        module.local_inner_dim = module.head_dim * module.num_heads
        module.prefix = "blocks.0.attn"
        module.bcg_breakpoint = False
        module.hybrid = None
        module._use_fused_qknorm_rope = True
        module._attention_backend_enum = AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN
        impl = SubBlockSparseAttentionImpl.__new__(SubBlockSparseAttentionImpl)
        impl.schedule = SubBlockSparseSchedule(
            sparsity=0.75,
            skip_first_steps=2,
            skip_first_layers=0,
            n_k=4,
            n_q=4,
            min_seq_len=512,
            compute_mode="sage_fp8",
            dense_backend="torch_sdpa",
        )
        impl.layer_enabled = sparse
        impl.causal = False
        impl._step_enabled = lambda: sparse
        impl.softmax_scale = 128**-0.5
        impl.dense_impl = SDPAImpl(module.num_heads, 128, False, impl.softmax_scale)
        impl.router = SubBlockRouter(
            n_k=4, n_q=4, block_size_k=64, budget_granularity=1
        )
        module._attention_impl = impl
        opts = {"device": "cuda", "dtype": torch.bfloat16}
        module.q_norm = torch.nn.RMSNorm(128, eps=1e-6, **opts)
        module.k_norm = torch.nn.RMSNorm(128, eps=1e-6, **opts)
        rows = []
        projections = []

        def expand(t):
            rows.append(len(t))
            return torch.cat([t, t * 0.8, t + 0.125], dim=-1), None

        def project(t):
            projections.append(len(t))
            return torch.roll(t, 133, dims=1), None

        module.qkv_proj = expand
        module.out_proj = project
        n = chunks * _LONG_CLIP_PROJECTION_ROWS
        x = torch.randn(n + 17, module.local_inner_dim, **opts)
        bounds = (0, n, n + 17)
        freq = torch.randn(n + 17, 48, **opts)
        args = dict(
            rope_cache=(
                torch.cat([freq.cos(), freq.sin()], dim=-1),
                torch.arange(n + 17, device="cuda"),
            ),
            cu_seqlens=torch.tensor(bounds, device="cuda", dtype=torch.int32),
            cu_seqlens_host=bounds,
            max_seqlen=n,
            subblock_sparse_query_block_mask=(
                torch.arange(n // 64, device="cuda") % 3 != 0
            ),
        )
        with patch.dict(os.environ, MINIMAX_H3_LONG_CLIP="1"):
            with patch.dict(os.environ, MINIMAX_H3_GROUPED_ATTENTION="0"):
                expected = module(x, **args)
            with patch.dict(os.environ, MINIMAX_H3_GROUPED_ATTENTION="1"):
                scratch = x.clone()
                actual = module(scratch, reuse_normalized_input=True, **args)
                self.assertEqual(actual.data_ptr() == scratch.data_ptr(), chunks > 1)
        expected_rows = [_LONG_CLIP_PROJECTION_ROWS] * chunks + [17]
        self.assertEqual(rows, [n + 17] + (expected_rows if chunks > 1 else [n + 17]))
        self.assertEqual(rows, projections)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_short_input_keeps_original_launch_shape(self):
        self.compare(False, chunks=1)

    @torch.no_grad()
    @patch.dict(os.environ, MINIMAX_H3_LONG_CLIP="1", MINIMAX_H3_GROUPED_ATTENTION="1")
    def test_scratch_is_opt_in_and_partial_mlp_batch_is_preserved(self):
        mlp = MiniMaxH3MLP.__new__(MiniMaxH3MLP)
        torch.nn.Module.__init__(mlp)
        mlp.fc1 = lambda t: (torch.cat([t, t + 1], dim=1), None)
        mlp.fc2 = lambda h: (h * 2, None)
        mlp.reuse_fc1_activation = False
        x = torch.randn(2 * _LONG_CLIP_PROJECTION_ROWS + 17, 32, device="cuda")
        scratch = x.clone()
        expected = mlp(x)
        self.assertTrue(torch.equal(x, scratch))
        actual = mlp(scratch, reuse_normalized_input=True)
        self.assertEqual(actual.data_ptr(), scratch.data_ptr())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.no_grad()
    @patch.dict(os.environ, MINIMAX_H3_LONG_CLIP="1")
    def test_project_indexed_modalities_with_tail(self):
        head = MiniMaxH3FinalLayer.__new__(MiniMaxH3FinalLayer)
        torch.nn.Module.__init__(head)
        opts = {"device": "cuda", "dtype": torch.bfloat16}
        head.norm = torch.nn.RMSNorm(32, eps=1e-6, **opts)
        head._project = lambda h: (h[:, :8] * 2, h[:, 8:] + 1)
        x = torch.randn(2 * _LONG_CLIP_PROJECTION_ROWS + 17, 32, **opts)
        args = dict(
            adaln_params=tuple(torch.randn(3, 32, **opts) for _ in range(2)),
            adaln_input=None,
            inverse_indices=torch.arange(len(x), device="cuda") % 3,
        )
        with patch.dict(os.environ, MINIMAX_H3_GROUPED_ATTENTION="0"):
            expected = head(x, **args)
        with patch.dict(os.environ, MINIMAX_H3_GROUPED_ATTENTION="1"):
            actual = head(x, **args)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_dense_packed_segments(self):
        self.compare(False)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
        "SM120",
    )
    def test_sparse_mask_and_dense_tail(self):
        self.compare(True)


if __name__ == "__main__":
    unittest.main()
