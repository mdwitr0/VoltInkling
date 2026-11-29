#!/usr/bin/env python3
"""Apply Ampere (sm_86) enablement and performance patches to vllm/models/inkling2."""
import glob
import os
import re

VLLM_ROOT = "/usr/local/lib/python3.14/dist-packages/vllm"
BASE = os.path.join(VLLM_ROOT, "models", "inkling2")


def replace_once(path: str, target: str, replacement: str, required: bool = True) -> None:
    text = open(path).read()
    if target not in text:
        if required:
            raise AssertionError(f"Expected target not found in {path}: {target[:80]!r}")
        return
    open(path, "w").write(text.replace(target, replacement, 1))


def main() -> None:
    # 1. Allow Ampere sm_80/sm_86 in Inkling2QuantConfig
    replace_once(os.path.join(BASE, "quant_config.py"), "return 90", "return 80")

    # 2. Route conv_mix on sm<90 to Triton short_conv + attn_res (same fallback as SM12x)
    replace_once(
        os.path.join(BASE, "nvidia", "ops", "conv_mix.py"),
        "if current_platform.is_device_capability_family(120):",
        "if current_platform.is_device_capability_family(120) or not current_platform.has_device_capability(90):",
    )

    # 3. Use FA2 (version=2) for vision encoder on sm<90
    replace_once(
        os.path.join(BASE, "nvidia", "vision.py"),
        "version = 2 if current_platform.is_device_capability_family(120) else 3",
        "version = 2 if (current_platform.is_device_capability_family(120) or not current_platform.has_device_capability(90)) else 3",
        required=False,
    )

    # 4. Use native sm_86 CUDA fast_moe_align in moe_sm90.py
    replace_once(
        os.path.join(BASE, "nvidia", "ops", "moe_sm90.py"),
        "from vllm.model_executor.layers.fused_moe.moe_align_block_size import (\n    moe_align_block_size,\n)",
        "from .triton_moe_align import triton_moe_align_block_size as moe_align_block_size",
    )

    # 5. Disable sm_80-only fused C++ vocab_parallel_embedding
    vpe = os.path.join(VLLM_ROOT, "model_executor", "layers", "vocab_parallel_embedding.py")
    replace_once(vpe, "if self.use_fused_embedding:", "if False and self.use_fused_embedding:")
    replace_once(vpe, "if not self.use_fused_embedding:", "if True:")

    # 6. DSpark: Triton KV writer + fused TP-aware greedy Markov argmax (PR #70678)
    dsp = os.path.join(BASE, "nvidia", "dspark.py")
    replace_once(
        dsp,
        "        impl = cast(FlashAttentionImpl, self.attn.impl)\n        impl.do_kv_cache_update(self.attn, k, v, self.attn.kv_cache, slot_mapping)",
        "        from .ops.triton_kv_write import triton_write_kv\n        triton_write_kv(k, v, self.attn.kv_cache, slot_mapping)",
    )
    m_target = """    def markov_argmax(
        self, base_logits: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        \"\"\"`markov_logits(...).argmax(-1)`, NaN as -inf.\"\"\"
        return greedy_argmax(self.markov_logits(base_logits, bias))"""
    m_repl = m_target + """

    def markov_step_argmax(
        self,
        state: torch.Tensor,
        prev_tokens: torch.Tensor,
        context: torch.Tensor,
        base_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"Fused greedy Markov step + local argmax + 16-byte TP merge (no 400KB AllGather).\"\"\"
        from .ops.fused_markov import fused_markov_local_argmax, merge_tp_argmax

        head = self.model.markov_head
        assert head.fold_weight is not None and head.fold_bias is not None
        inputs = torch.cat([state, head.markov_w1(prev_tokens)], dim=-1)
        weight = head.rnn_proj.weight[:, : 2 * head.markov_rank]
        raw = torch.addmm(context, inputs, weight.T, out_dtype=torch.float32)
        state, latent = markov_gate(raw, state)

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tp_group().rank_in_group if tp_size > 1 else 0
        shard_offset = tp_rank * base_logits.shape[1]
        packed = fused_markov_local_argmax(
            base_logits,
            head.fold_bias,
            head.fold_weight,
            latent,
            self.config.vocab_size,
            shard_offset,
        )
        gathered = tensor_model_parallel_all_gather(packed, dim=0) if tp_size > 1 else packed
        return state, merge_tp_argmax(gathered, tp_size).to(prev_tokens.dtype)"""
    replace_once(dsp, m_target, m_repl)

    # 7. Hook markov_step_argmax into speculator.py for greedy drafting
    replace_once(
        os.path.join(BASE, "speculator.py"),
        """        for i in range(n_spec):
            state, bias = self.model.markov_step(state, prev, context[i])
            if self.draft_logits is None:
                prev = self.model.markov_argmax(base_logits[:, i], bias)
            else:
                logits = self.model.markov_logits(base_logits[:, i], bias)
                prev = self._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            self.draft_tokens[:num_reqs, i] = prev""",
        """        for i in range(n_spec):
            if self.draft_logits is None and hasattr(self.model, "markov_step_argmax"):
                state, prev = self.model.markov_step_argmax(
                    state, prev, context[i], base_logits[:, i]
                )
            else:
                state, bias = self.model.markov_step(state, prev, context[i])
                if self.draft_logits is None:
                    prev = self.model.markov_argmax(base_logits[:, i], bias)
                else:
                    logits = self.model.markov_logits(base_logits[:, i], bias)
                    prev = self._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            self.draft_tokens[:num_reqs, i] = prev""",
    )

    # 8. Enable low-M Triton BF16 GEMV on sm_86 for K>=2048, N<=16384 (up to 1.43x vs cuBLAS)
    replace_once(
        os.path.join(BASE, "nvidia", "ops", "gemv.py"),
        "        and current_platform.is_device_capability_family(120)",
        "        and (current_platform.is_device_capability_family(120) or (current_platform.is_device_capability(86) and weight.shape[1] >= 2048 and weight.shape[0] <= 16384))",
    )

    # 9. Strip Hopper-only PDL (gdc_wait / gdc_launch_dependents / launch_pdl=True)
    ops_dir = os.path.join(BASE, "nvidia", "ops")
    patched = 0
    for path in sorted(glob.glob(os.path.join(ops_dir, "*.py"))):
        orig = open(path).read()
        new = re.sub(r"tl\.extra\.cuda\.gdc_wait\(\)", "pass  # sm86: no PDL", orig)
        new = re.sub(r"tl\.extra\.cuda\.gdc_launch_dependents\(\)", "pass  # sm86: no PDL", new)
        new = new.replace("launch_pdl=True", "launch_pdl=False")
        if new != orig:
            open(path, "w").write(new)
            patched += 1

    print(f"VoltInkling sm_86 patches applied (PDL stripped in {patched} ops files).")


if __name__ == "__main__":
    main()
