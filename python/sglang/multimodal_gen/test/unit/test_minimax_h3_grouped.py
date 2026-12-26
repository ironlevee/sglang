# SPDX-License-Identifier: Apache-2.0
"""Compare the two H3 attention schedules with synthetic inputs and no weights."""

import os
import unittest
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
    _LONG_CLIP_PROJECTION_ROWS,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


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
        impl.router = SubBlockRouter(n_k=4, n_q=4, block_size_k=64, budget_granularity=1)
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
                actual = module(x, **args)
        expected_rows = [_LONG_CLIP_PROJECTION_ROWS] * chunks + [17]
        self.assertEqual(rows, [n + 17] + (expected_rows if chunks > 1 else [n + 17]))
        self.assertEqual(rows, projections)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_short_input_keeps_original_launch_shape(self):
        self.compare(False, chunks=1)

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
