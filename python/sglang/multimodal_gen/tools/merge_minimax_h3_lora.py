#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Merge a native-layout LoRA into a MiniMax-H3 transformer checkpoint, offline.

    python3 -m sglang.multimodal_gen.tools.merge_minimax_h3_lora \
        <base transformer dir> <lora.safetensors> <out dir> [--scale 1.0] [--alpha A]

The adapter must use the checkpoint's own module names (``blocks.N.attn.qkv_proj``,
``blocks.N.mlp.fc1``, ``blocks.N.adaln_proj.linear``, ``token_refiner.blocks.N...``,
``final_layer.adaln_proj.linear``) with ``.lora_A.weight`` / ``.lora_B.weight`` pairs,
as the released Turbo adapters do. Each target becomes ``W + scale * (B @ A)`` in fp32
and is written back in the base dtype; every other tensor is copied byte for byte, so
the output is a drop-in ``--transformer-weights-path`` (or ``transformer/`` replacement)
that online quantization (``--quantization convrot_int8``) and the AdaLN cache tools
(``--minimax-h3-adaln-online``, ``build_minimax_h3_adaln_cache``) can consume without a
runtime LoRA.

``scale`` defaults to 1.0; ``--alpha`` applies the PEFT convention ``alpha / rank`` on
top of it. Adapters whose metadata states ``W_eff = W + lora_B @ lora_A`` use the
default.

A merge is only as good as the base dtype can hold. The tool measures the share of
the update (by norm) that rounding into the base dtype discards, the same figure the
runtime's auto merge mode uses, and refuses above ``--max-rounding-loss`` (default
0.5, the runtime's threshold). The released Turbo adapters are far below bf16
resolution: merging larryvrh's v4 into FL2VA bf16 loses 78-91% of the update per
module (fp16 would lose 29-55%), so they must stay dynamic; an appearance or voice
LoRA trained at ordinary learning rates usually merges cleanly.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

# Same threshold as the runtime's auto merge mode (AUTO_MERGE_MAX_ROUNDING_LOSS).
MAX_ROUNDING_LOSS = 0.5


def rounding_loss(base: torch.Tensor, delta: torch.Tensor) -> tuple[float, float]:
    """(lost, total) squared norms: how much of ``delta`` vanishes when ``base + delta``
    is stored in ``base.dtype``. Share lost = sqrt(sum lost / sum total) over modules."""
    base32 = base.float()
    kept = (base32 + delta).to(base.dtype).float() - base32
    return (kept - delta).pow(2).sum().item(), delta.pow(2).sum().item()


_EXTRA_FILES = (
    "config.json",
    "model.safetensors.index.json",
    "diffusion_pytorch_model.safetensors.index.json",
)


class LoraDeltas:
    """Lazy ``{<module>.weight: scale * (B @ A)}``: one fp32 delta is materialized at a time.

    H3's adapters cover 259 modules whose dense deltas total well over 100 GB in
    fp32 (each adaln_proj delta alone is 96768 x 2688), so they are never held
    together; only the low-rank factors are.
    """

    def __init__(self, lora_path: str, *, scale: float, alpha: float | None) -> None:
        with safe_open(lora_path, "pt") as f:
            self.metadata = f.metadata() or {}
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        pairs: dict[str, dict[str, torch.Tensor]] = {}
        for key, value in tensors.items():
            for suffix in (".lora_A.weight", ".lora_B.weight"):
                if key.endswith(suffix):
                    pairs.setdefault(key[: -len(suffix)], {})[suffix[1:7]] = value
                    break
            else:
                raise SystemExit(f"unexpected non-LoRA tensor in adapter: {key}")
        self.factors: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
        ranks = set()
        for module, ab in pairs.items():
            if set(ab) != {"lora_A", "lora_B"}:
                raise SystemExit(f"{module} has only one half of the LoRA pair")
            a, b = ab["lora_A"], ab["lora_B"]
            if a.shape[0] != b.shape[1]:
                raise SystemExit(f"{module}: rank mismatch A{tuple(a.shape)} B{tuple(b.shape)}")
            ranks.add(int(a.shape[0]))
            factor = scale * (alpha / a.shape[0] if alpha is not None else 1.0)
            self.factors[module + ".weight"] = (a, b, factor)
        print(f"LoRA: {len(self.factors)} modules, ranks {sorted(ranks)}, scale {scale}, "
              f"alpha {alpha}, metadata {self.metadata}")

    def __contains__(self, key: str) -> bool:
        return key in self.factors

    def __iter__(self):
        return iter(self.factors)

    def __len__(self) -> int:
        return len(self.factors)

    def delta(self, key: str) -> torch.Tensor:
        a, b, factor = self.factors[key]
        return (b.float() @ a.float()) * factor


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base_dir", type=Path)
    ap.add_argument("lora_path")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplier on B @ A (default 1.0)")
    ap.add_argument("--alpha", type=float, default=None, help="PEFT alpha; applies alpha / rank")
    ap.add_argument("--verify", action="store_true", help="print each merged weight's relative change")
    ap.add_argument(
        "--max-rounding-loss",
        type=float,
        default=MAX_ROUNDING_LOSS,
        help="refuse when rounding into the base dtype discards more than this share "
        "of the update by norm (default %(default)s; 1.0 disables the check)",
    )
    args = ap.parse_args(argv)

    deltas = LoraDeltas(args.lora_path, scale=args.scale, alpha=args.alpha)
    transformer_out = args.out_dir / "transformer"
    transformer_out.mkdir(parents=True, exist_ok=True)
    applied, report = 0, {}
    lost_total = [0.0, 0.0]
    shards = sorted(args.base_dir.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no safetensors shards under {args.base_dir}")
    for shard in shards:
        t0 = time.time()
        tensors = load_file(str(shard))
        touched = 0
        for key, base in tensors.items():
            if key not in deltas:
                continue
            delta = deltas.delta(key)
            if tuple(delta.shape) != tuple(base.shape):
                raise SystemExit(f"{key}: delta {tuple(delta.shape)} != base {tuple(base.shape)}")
            merged = base.float() + delta
            rel = ((merged - base.float()).norm() / base.float().norm()).item()
            lost, total = rounding_loss(base, delta)
            lost_total[0] += lost
            lost_total[1] += total
            report[key] = {"relative_change": rel, "rounding_loss": (lost / total) ** 0.5 if total else 0.0}
            if args.verify:
                print(f"  {key}: relative change {rel:.4f}, rounding loss {report[key]['rounding_loss']:.1%}")
            tensors[key] = merged.to(base.dtype)
            applied += 1
            touched += 1
        save_file(tensors, str(transformer_out / shard.name), metadata={"format": "pt"})
        print(f"{shard.name}: {touched} merged, {time.time() - t0:.1f}s", flush=True)
    missing = sorted(set(deltas) - set(report))
    loss = (lost_total[0] / lost_total[1]) ** 0.5 if lost_total[1] else 0.0
    print(f"merged {applied}/{len(deltas)} tensors; rounding loss {loss:.1%} of the update")
    if missing:
        raise SystemExit(f"{len(missing)} deltas found no target (e.g. {missing[:3]}); do not use this output")
    if loss > args.max_rounding_loss:
        shutil.rmtree(transformer_out, ignore_errors=True)
        raise SystemExit(
            f"rounding into the base dtype discards {loss:.0%} of the LoRA update "
            f"(limit {args.max_rounding_loss:.0%}); the adapter is below the checkpoint's "
            "precision and must be applied dynamically at runtime. Output removed."
        )
    for extra in _EXTRA_FILES:
        src = args.base_dir / extra
        if src.exists():
            shutil.copy(src, transformer_out / extra)
    (args.out_dir / "merge_report.json").write_text(json.dumps(
        {"base_dir": str(args.base_dir), "lora_path": args.lora_path, "scale": args.scale, "alpha": args.alpha,
         "merged_tensors": applied, "rounding_loss": loss, "modules": report}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
