# SPDX-License-Identifier: Apache-2.0
"""Refresh Bailing V3 vLLM MLA projections after direct AWEX writes."""

import torch


@torch.no_grad()
def refresh_bailing_v3_mla(model) -> int:
    """Rebuild BF16/FP16 MLA projections in place before rollout resumes."""
    config = getattr(model, "config", None)
    if type(model).__name__ not in {
        "BailingMoeV3ForCausalLM",
        "BailingMoeV3VLForConditionalGeneration",
    } and getattr(config, "model_type", "") not in {
        "bailing_moe_v3",
        "bailing_moe_v3_vl",
    }:
        return 0
    refreshed = 0
    for name, layer in model.named_modules():
        if not name.endswith("mla_attn.mla_attn"):
            continue
        if getattr(layer, "quant_config", None) is not None:
            raise NotImplementedError(
                "Bailing AWEX MLA refresh requires unquantized weights"
            )
        if any(
            getattr(layer, key, None) is not None
            for key in ("W_UV_dcp", "W_UK_T_dcp_qrep")
        ):
            raise NotImplementedError(
                "Bailing AWEX MLA refresh does not support DCP replicas"
            )
        if not all(hasattr(layer, key) for key in ("W_UV", "W_UK_T", "kv_b_proj")):
            raise RuntimeError(f"Bailing MLA runtime projections missing at {name}")
        from vllm.model_executor.layers.attention.mla_attention import split_kv_b_proj

        key, value = split_kv_b_proj(
            layer.kv_b_proj,
            layer.W_UV.dtype,
            layer.kv_lora_rank,
            layer.num_heads,
            layer.qk_nope_head_dim,
            layer.v_head_dim,
        )
        projections = {
            "W_UV": value.transpose(0, 1),
            "W_UK_T": key.permute(1, 2, 0),
        }
        owners = [(name, layer)]
        impl = getattr(layer, "impl", None)
        if impl is not None and type(impl).__name__ == "AscendMLAImpl":
            # Ascend owns independent contiguous/NZ copies used by forward.
            # Refreshing only the outer vLLM layer leaves dummy weights there.
            if getattr(impl, "enable_mlapo", False) or getattr(
                impl, "fa_quant_layer", False
            ):
                raise NotImplementedError(
                    "Bailing AWEX MLA refresh does not support fused/quantized Ascend projections"
                )
            owners.append((f"{name}.impl", impl))

        copies = []
        for owner_name, owner in owners:
            for attr, source in projections.items():
                target = getattr(owner, attr, None)
                if not isinstance(target, torch.Tensor):
                    raise RuntimeError(
                        f"Bailing MLA runtime projection missing: {owner_name}.{attr}"
                    )
                if target.shape != source.shape or target.dtype != source.dtype:
                    raise RuntimeError(
                        f"Bailing MLA refresh layout mismatch: {owner_name}.{attr}"
                    )
                copies.append((target, source))

        # Preserve all graph-visible addresses, including Ascend NZ storage.
        # Clone handles outer tensors that alias the raw kv_b_proj storage.
        for target, source in copies:
            target.copy_(source.clone())
        if len(owners) > 1 and getattr(impl, "_prolog_v3_weights", None) is not None:
            # This is another private backend cache, outside named_parameters.
            # Its refresh helper retains the captured dictionary/tensor storage.
            impl._refresh_prolog_v3_weights()
        refreshed += 1
    return refreshed
