# SPDX-License-Identifier: Apache-2.0
"""Single GPU, synthetic H3 tensors. No model weights or media files."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
    SubBlockSparseAttentionImpl,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    MiniMaxH3MLP,
    _LONG_CLIP_MLP_ROWS,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import (
    AutoencoderKLLegacy,
)


class TestLongClip(unittest.TestCase):
    @patch.dict(os.environ, MINIMAX_H3_LONG_CLIP="1")
    def test_sparse_batches_keep_all_tokens_and_head_order(self):
        seen = []

        def attention(q, k, v, **kwargs):
            seen.append(tuple(q.shape))
            return q + k + v

        stub = SimpleNamespace(
            schedule=SimpleNamespace(compute_mode="sage_fp8"),
            _sparse_attention_heads=attention,
        )
        x = torch.arange(33 * 19 * 128).view(1, 33, 19, 128)
        packed = torch.zeros(1, 35, 19, 128, dtype=x.dtype)
        dest = packed[:, 1:-1]
        out = SubBlockSparseAttentionImpl._sparse_attention(
            stub, x, x, x, destination=dest
        )
        self.assertIs(out, dest)
        self.assertFalse(packed[:, (0, -1)].any())
        self.assertEqual(seen, [(1, 33, h, 128) for h in (8, 8, 3)])
        self.assertTrue(torch.equal(out, 3 * x))

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_gate_chunks_preserve_partial_final_batch(self):
        rows = []
        x = torch.randn(_LONG_CLIP_MLP_ROWS + 17, 16, device="cuda")

        def expand(t):
            rows.append(len(t))
            return torch.cat((t, t + 1), dim=1), None

        mlp = SimpleNamespace(
            fc1=expand, fc2=lambda h: (h * 2, None), reuse_fc1_activation=False
        )
        with patch.dict(os.environ, MINIMAX_H3_LONG_CLIP="0"):
            reference = MiniMaxH3MLP.forward(mlp, x)
        with patch.dict(os.environ, MINIMAX_H3_LONG_CLIP="1"):
            actual = MiniMaxH3MLP.forward(mlp, x)
        self.assertEqual(rows, [len(x), _LONG_CLIP_MLP_ROWS, 17])
        torch.testing.assert_close(actual, reference)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_streamed_overlap_and_fallback_match_original(self):
        vae = AutoencoderKLLegacy.__new__(AutoencoderKLLegacy)
        torch.nn.Module.__init__(vae)
        vae.vae_ratio = 16
        vae.vae_ratio_t = 4
        vae.use_3d_conv = True
        vae.transform = vae.transform_rev = vae.transform_rev_inplace = None
        vae.setup_forward(clip_length=17, token_drop=3)
        vae._adaptive_decode = lambda z: z.repeat_interleave(4, dim=2)
        vae.eval()
        parts = []

        def consume(frames):
            self.assertTrue(frames.is_cuda)
            parts.append(frames.cpu())
            frames.zero_()

        z = torch.randn(1, 3, 31, 2, 2, device="cuda")
        with patch.dict(os.environ, MINIMAX_H3_LONG_CLIP="0"):
            expected = vae.decode_base(z).cpu()
        with patch.dict(os.environ, MINIMAX_H3_LONG_CLIP="1"):
            fallback = vae.decode_base(z, on_frames=consume)
            self.assertTrue(torch.equal(vae.decode_base(z), expected))
        self.assertGreater(len(parts), 1)
        self.assertTrue(torch.equal(torch.cat(parts, dim=2), expected))
        self.assertTrue(torch.equal(fallback, expected))


if __name__ == "__main__":
    unittest.main()
