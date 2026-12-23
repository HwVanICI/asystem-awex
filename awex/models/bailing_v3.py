# Licensed to the Awex developers under one
# or more contributor license agreements. See the NOTICE file.
# SPDX-License-Identifier: Apache-2.0

"""AWEX weight conversion for BailingMoeV3 (KDA + gated MLA).

Bailing V3 is not a regular QKV model. KDA layers expose a TP-interleaved
``in_proj`` containing five projections and a TP-interleaved ``conv1d``
containing three projections. This module keeps that layout handling local to
V3; existing Bailing V2/V2.5 registrations are unchanged.
"""

from typing import List, Tuple

import torch
from transformers import PretrainedConfig

from awex.converter.mcore_converter import (
    LinearMLAMcoreConverterMixin,
    get_full_tensor,
)
from awex.converter.sglang_converter import (
    LinearMLASGlangConverterMixin,
    SGlangToHFWeightConverter,
)
from awex.converter.vllm_converter import VLLMToHFWeightConverter
from awex.models.bailing_v3_vl import (
    BailingV3VLMcoreMixin,
    BailingV3VLShardingMixin,
    BailingV3VLVLLMMixin,
)
from awex.models.ling import (
    BailingMoeShardingStrategy,
    _build_mcore_converter_bailing_moe,
)
from awex.sharding.param_sharding import LinearMLAShardingMixin


class BailingV3ShardingStrategy(LinearMLAShardingMixin, BailingMoeShardingStrategy):
    """V3 uses the existing MLA/MoE sharding plus KDA's column projections."""

    def get_shared_expert_sharding_strategy(self, parameter_name, **kwargs):
        # vLLM Bailing shared experts use ordinary TP column/row linear
        # layers, replicated across DP. Only routed experts use the EP group.
        if self.engine_name == "vllm":
            return self.get_mlp_sharding_strategy(parameter_name, **kwargs)
        return super().get_shared_expert_sharding_strategy(parameter_name, **kwargs)


def _head_dim(hf_config: PretrainedConfig, tf_config) -> int:
    return int(
        getattr(hf_config, "kv_channels", None)
        or getattr(hf_config, "head_dim", None)
        or getattr(tf_config, "kv_channels", None)
        or (tf_config.hidden_size // tf_config.num_attention_heads)
    )


def _split_rank_interleaved(
    tensor: torch.Tensor, sections: List[int], tp: int
) -> List[torch.Tensor]:
    """Recover full components from MCore's rank-major fused column weight."""
    if tp <= 1:
        if tensor.shape[0] != sum(sections):
            raise ValueError(
                f"Bailing V3 fused weight size mismatch: got {tensor.shape[0]}, "
                f"expected {sum(sections)}"
            )
        return [x.contiguous() for x in torch.split(tensor, sections, dim=0)]
    if any(size % tp for size in sections):
        raise ValueError(
            f"Bailing V3 KDA sections {sections} are not divisible by TP={tp}"
        )
    per_rank = [size // tp for size in sections]
    rank_width = sum(per_rank)
    expected = rank_width * tp
    if tensor.shape[0] != expected:
        raise ValueError(
            f"Bailing V3 fused weight size mismatch: got {tensor.shape[0]}, expected {expected}"
        )
    parts = [[] for _ in sections]
    for rank_block in torch.split(tensor, rank_width, dim=0):
        for i, part in enumerate(torch.split(rank_block, per_rank, dim=0)):
            parts[i].append(part)
    return [torch.cat(values, dim=0).contiguous() for values in parts]


class McoreToHFWeightConverterBailingMoeV3(
    LinearMLAMcoreConverterMixin, _build_mcore_converter_bailing_moe()
):
    """Convert MCore Bailing V3 weights to AWEX's canonical HF names."""

    def _convert_gate(self, name, parameter):
        # Bailing V3 vLLM explicitly stores its router in FP32, regardless
        # of the model's default dtype or AWEX's generic router_dtype hint.
        # Convert the original tensor directly: a BF16 round trip would lose
        # precision when the training router itself is FP32.
        if self.infer_conf.get("engine_name") == "vllm":
            if not name.endswith(("mlp.router.weight", "mlp.gate.weight")):
                raise ValueError(f"Unsupported Bailing router parameter: {name}")
            return "mlp.gate.weight", parameter.to(torch.float32)
        return super()._convert_gate(name, parameter)

    def _convert_expert_bias_param(self, name, parameter, layer_number):
        if self.infer_conf.get("engine_name") == "vllm":
            if not name.endswith("expert_bias"):
                raise ValueError(f"Unsupported Bailing expert bias: {name}")
            return "mlp.gate.expert_bias", parameter.to(torch.float32)
        return super()._convert_expert_bias_param(name, parameter, layer_number)

    def _is_linear_layer(self, layer_number: int) -> bool:
        # Bailing's bridge determines KDA/MLA from the HF language config.
        # Megatron's TransformerConfig need not carry layer_group_size.
        group_size = int(getattr(self.hf_config, "layer_group_size", 1) or 1)
        num_layers = int(self.hf_config.num_hidden_layers)
        if not 0 <= layer_number < num_layers:
            raise ValueError(
                f"Bailing layer index {layer_number} outside [0, {num_layers})"
            )
        if group_size <= 1:
            return False
        full_group_layers = (num_layers // group_size) * group_size
        return layer_number < full_group_layers and (layer_number + 1) % group_size != 0

    def _reshard_component(self, component: torch.Tensor) -> torch.Tensor:
        train_tp = max(int(self.rank_info.attn_tp_size), 1)
        rank = int(self.rank_info.attn_tp_rank)
        if component.shape[0] % train_tp:
            raise ValueError(
                f"Bailing V3 component shape {tuple(component.shape)} cannot be sharded "
                f"over attention TP={train_tp}"
            )
        return component.chunk(train_tp, dim=0)[rank].contiguous()

    def _convert_kda_attention_param(
        self, name: str, parameter: torch.Tensor, layer_number: str
    ) -> List[Tuple[str, torch.Tensor]]:
        head_dim = _head_dim(self.hf_config, self.tf_config)
        num_heads = int(self.hf_config.num_attention_heads)
        qk_dim = num_heads * head_dim
        if "self_attention.in_proj.weight" in name:
            full = get_full_tensor(parameter, dim=0)
            comps = _split_rank_interleaved(
                full,
                [qk_dim, qk_dim, qk_dim, qk_dim, qk_dim],
                max(int(self.rank_info.attn_tp_size), 1),
            )
            targets = ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"]
            return [
                (f"attention.{target}.weight", self._reshard_component(value))
                for target, value in zip(targets, comps)
            ]
        if "self_attention.conv1d.weight" in name:
            full = get_full_tensor(parameter, dim=0)
            comps = _split_rank_interleaved(
                full, [qk_dim, qk_dim, qk_dim], max(int(self.rank_info.attn_tp_size), 1)
            )
            targets = ["q_conv1d", "k_conv1d", "v_conv1d"]
            converted = []
            for target, value in zip(targets, comps):
                value = self._reshard_component(value)
                if self.infer_conf.get("engine_name") == "vllm":
                    # vLLM's KDA constructor explicitly uses FP32 storage.
                    value = value.to(torch.float32)
                converted.append((f"attention.{target}.weight", value))
            return converted
        mappings = {
            "self_attention.beta_proj.weight": "attention.b_proj.weight",
            "self_attention.dt_bias": "attention.dt_bias",
            "self_attention.A_log": "attention.A_log",
            "self_attention.out_proj.weight": "attention.o_proj.weight",
            "self_attention.out_norm.weight": "attention.o_norm.weight",
            "self_attention.linear_proj.weight": "attention.dense.weight",
            "self_attention.linear_proj.bias": "attention.dense.bias",
            "self_attention.q_layernorm.weight": "attention.query_layernorm.weight",
            "self_attention.k_layernorm.weight": "attention.key_layernorm.weight",
            "self_attention.input_layernorm.weight": "input_layernorm.weight",
        }
        for source, target in mappings.items():
            if source in name:
                if name.endswith(("dt_bias", "A_log")):
                    parameter = self._reshard_component(
                        get_full_tensor(parameter, dim=0)
                    ).float()
                return [(target, parameter)]
        raise NotImplementedError(f"Unsupported Bailing V3 KDA parameter: {name}")

    def _convert_mla_attention_param(self, name, parameter, layer_number):
        targets = (
            {
                "self_attention.linear_kv_down_proj.weight": (
                    "attention.kv_a_proj_with_mqa.weight",
                    int(self.hf_config.kv_lora_rank)
                    + int(self.hf_config.qk_rope_head_dim),
                ),
            }
            if name.endswith("self_attention.linear_kv_down_proj.weight")
            else {}
        )
        if name.endswith("self_attention.linear_q_down_proj.weight"):
            targets[name] = (
                "attention.q_a_proj.weight",
                int(self.hf_config.q_lora_rank),
            )
        for suffix, (target, rows) in targets.items():
            if not name.endswith(suffix):
                continue
            expected = (rows, int(self.hf_config.hidden_size))
            shape = tuple(parameter.shape)
            tp = int(self.rank_info.tp_size)
            replicated = shape == expected
            sharded = rows % tp == 0 and shape == (rows // tp, expected[1])
            if not replicated and not sharded:
                raise ValueError(
                    f"Bailing MLA {name} shape {shape} is neither replicated "
                    f"{expected} nor a row shard for TP={tp}"
                )
            if replicated:
                # The Bailing bridge uses duplicated MLA down projections.
                # Gathering full replicas would concatenate identical rows TP times.
                if self.rank_info.tp_rank != 0:
                    return []
                if self.fuse_qkv_a_proj:
                    return self._try_fuse_qkv_a_proj(target, parameter, layer_number)
                return [(target, parameter)]
        return super()._convert_mla_attention_param(name, parameter, layer_number)

    def _convert_attention_param(
        self, name: str, parameter: torch.Tensor, layer_number: str
    ):
        if self._is_linear_layer(int(layer_number)):
            return self._convert_kda_attention_param(name, parameter, layer_number)
        if "self_attention.linear_gate.weight" in name:
            return [("attention.g_proj.weight", parameter)]
        return self._convert_mla_attention_param(name, parameter, layer_number)


class SGlangToHFWeightConverterBailingMoeV3(
    LinearMLASGlangConverterMixin, SGlangToHFWeightConverter
):
    """Normalize SGLang V3 parameter names to the same HF namespace."""

    def _convert_attention_param(self, name, parameter, layer_number):
        name = name.replace("self_attn.", "attention.")
        direct = {
            "attention.q_proj.weight": "attention.q_proj.weight",
            "attention.k_proj.weight": "attention.k_proj.weight",
            "attention.v_proj.weight": "attention.v_proj.weight",
            "attention.f_proj.weight": "attention.f_proj.weight",
            "attention.g_proj.weight": "attention.g_proj.weight",
            "attention.q_conv1d.weight": "attention.q_conv1d.weight",
            "attention.k_conv1d.weight": "attention.k_conv1d.weight",
            "attention.v_conv1d.weight": "attention.v_conv1d.weight",
            "attention.b_proj.weight": "attention.b_proj.weight",
            "attention.dt_bias": "attention.dt_bias",
            "attention.A_log": "attention.A_log",
            "attention.dense.weight": "attention.dense.weight",
            "attention.o_proj.weight": "attention.dense.weight",
            "attention.o_norm.weight": "attention.o_norm.weight",
        }
        if name in direct:
            return [(direct[name], parameter)]
        return super()._convert_attention_param(name, parameter, layer_number)


class VLLMToHFWeightConverterBailingMoeV3(VLLMToHFWeightConverter):
    """Convert vLLM Bailing V3 KDA names to AWEX canonical HF names."""

    def _normalize_name(self, name):
        # Normalize before the generic converter: its substring replacement of
        # self_attn.qkv corrupts qkvb_proj, and o_proj is KDA's output, not MLA.
        if name == "model.word_embeddings.weight":
            return "model.embed_tokens.weight"
        return name.replace(".self_attn.", ".attention.").replace(
            ".mlp.experts.routed_experts.", ".mlp.experts."
        )

    def _is_kda_layer(self, layer_number):
        group = int(getattr(self.model_config, "layer_group_size", 1) or 1)
        layers = int(self.model_config.num_hidden_layers)
        index = int(layer_number)
        if not 0 <= index < layers:
            raise ValueError(f"Bailing layer index {index} outside [0, {layers})")
        return (
            group > 1 and index < layers // group * group and (index + 1) % group != 0
        )

    def _split_kda_projection(self, name, parameter):
        # MergedColumnParallelLinear stores local [Q, K, V, B] consecutively.
        # B has one row per head; Q/K/V have head_dim rows per head.
        heads = int(self.model_config.num_attention_heads)
        tp = int(self.tp_size)
        if tp < 1 or heads % tp:
            raise ValueError(f"Bailing KDA heads={heads} incompatible with TP={tp}")
        local_heads = heads // tp
        width = local_heads * int(self.model_config.head_dim)
        sections = [width, width, width]
        targets = ["q_proj", "k_proj", "v_proj"]
        if name == "attention.qkvb_proj.weight":
            sections.append(local_heads)
            targets.append("b_proj")
        expected = (sum(sections), int(self.model_config.hidden_size))
        if tuple(parameter.shape) != expected:
            raise ValueError(
                f"Bailing KDA {name} shape {tuple(parameter.shape)} != {expected} (TP={tp})"
            )
        # Views are essential: AWEX writes must reach the actual inference weight.
        return [
            (f"attention.{target}.weight", view)
            for target, view in zip(targets, parameter.split(sections, dim=0))
        ]

    def _convert_layer_norm_param(self, name, parameter, layer_number):
        base_name = name.replace("self_attn.", "attention.")
        norm_targets = {
            "attention.o_norm.weight": "attention.o_norm.weight",
            "attention.q_a_layernorm.weight": "attention.q_a_layernorm.weight",
            "attention.kv_a_layernorm.weight": "attention.kv_a_layernorm.weight",
            "attention.q_layernorm.weight": "attention.query_layernorm.weight",
            "attention.k_layernorm.weight": "attention.key_layernorm.weight",
            "attention.query_layernorm.weight": "attention.query_layernorm.weight",
            "attention.key_layernorm.weight": "attention.key_layernorm.weight",
        }
        target = norm_targets.get(base_name)
        if target is not None:
            return [(target, parameter)]
        return super()._convert_layer_norm_param(name, parameter, layer_number)

    def _convert_attention_param(self, name, parameter, layer_number):
        # vLLM materializes these MLA tensors from kv_b_proj in
        # process_weights_after_loading(). They are derived runtime weights,
        # not independent checkpoint parameters and must not be registered as
        # AWEX transfer targets. The raw kv_b_proj remains the source of truth.
        if name.endswith((".W_UV_dcp", ".W_UK_T_dcp_qrep")):
            raise NotImplementedError("Bailing AWEX does not support MLA DCP replicas")
        if name.endswith((".W_UV", ".W_UK_T")):
            return []
        base_name = name.replace("self_attn.", "attention.")
        # Bailing's vLLM wrapper adds an inner MLA module, so normalize the
        # wrapper prefix before handling the real checkpoint projections.
        base_name = base_name.replace("mla_attn.mla_attn.", "")
        is_kda = self._is_kda_layer(layer_number)
        if base_name in ("attention.qkvb_proj.weight", "attention.qkv_proj.weight"):
            if not is_kda:
                raise ValueError(
                    f"KDA packed projection on MLA layer {layer_number}: {name}"
                )
            return self._split_kda_projection(base_name, parameter)
        if base_name == "attention.A_log" and is_kda:
            heads = int(self.model_config.num_attention_heads)
            tp = int(self.tp_size)
            if tp < 1 or heads % tp:
                raise ValueError(f"Bailing KDA heads={heads} incompatible with TP={tp}")
            local_heads = heads // tp
            if tuple(parameter.shape) not in ((local_heads,), (1, 1, local_heads, 1)):
                raise ValueError(
                    f"Unexpected Bailing A_log layout {tuple(parameter.shape)} "
                    f"for {local_heads} local heads"
                )
            # Remove broadcast dimensions without allocating new storage.
            # AWEX shards the resulting canonical head vector on dimension 0.
            return [(base_name, parameter.view(local_heads))]
        if base_name == "attention.o_proj.weight":
            return [
                (
                    "attention.o_proj.weight" if is_kda else "attention.dense.weight",
                    parameter,
                )
            ]
        direct = {
            "attention.q_proj.weight": "attention.q_proj.weight",
            "attention.k_proj.weight": "attention.k_proj.weight",
            "attention.v_proj.weight": "attention.v_proj.weight",
            "attention.f_proj.weight": "attention.f_proj.weight",
            "attention.g_proj.weight": "attention.g_proj.weight",
            "attention.q_conv1d.weight": "attention.q_conv1d.weight",
            "attention.k_conv1d.weight": "attention.k_conv1d.weight",
            "attention.v_conv1d.weight": "attention.v_conv1d.weight",
            "attention.b_proj.weight": "attention.b_proj.weight",
            "attention.dt_bias": "attention.dt_bias",
            "attention.A_log": "attention.A_log",
            "attention.dense.weight": "attention.dense.weight",
            "attention.o_proj.weight": "attention.dense.weight",
            "attention.o_norm.weight": "attention.o_norm.weight",
            "attention.q_layernorm.weight": "attention.query_layernorm.weight",
            "attention.k_layernorm.weight": "attention.key_layernorm.weight",
            "attention.kv_a_proj_with_mqa.weight": "attention.kv_a_proj_with_mqa.weight",
            "attention.kv_b_proj.weight": "attention.kv_b_proj.weight",
            "attention.q_b_proj.weight": "attention.q_b_proj.weight",
            "attention.q_a_proj.weight": "attention.q_a_proj.weight",
            "attention.fused_qkv_a_proj_with_mqa.weight": "attention.fused_qkv_a_proj_with_mqa.weight",
        }
        target = direct.get(base_name)
        if target is not None:
            return [(target, parameter)]
        return super()._convert_attention_param(name, parameter, layer_number)


class BailingV3VLShardingStrategy(BailingV3VLShardingMixin, BailingV3ShardingStrategy):
    pass


class McoreToHFWeightConverterBailingMoeV3VL(
    BailingV3VLMcoreMixin, McoreToHFWeightConverterBailingMoeV3
):
    pass


class VLLMToHFWeightConverterBailingMoeV3VL(
    BailingV3VLVLLMMixin, VLLMToHFWeightConverterBailingMoeV3
):
    pass


CONFIG = [
    {
        "model_name": "BailingMoeV3ForCausalLM",
        "sharding_strategy": BailingV3ShardingStrategy,
        "mcore_converter": McoreToHFWeightConverterBailingMoeV3,
        "sglang_converter": SGlangToHFWeightConverterBailingMoeV3,
        "vllm_converter": VLLMToHFWeightConverterBailingMoeV3,
    },
    {
        "model_name": "BailingMoeV3VLForConditionalGeneration",
        "sharding_strategy": BailingV3VLShardingStrategy,
        "mcore_converter": McoreToHFWeightConverterBailingMoeV3VL,
        "sglang_converter": SGlangToHFWeightConverterBailingMoeV3,
        "vllm_converter": VLLMToHFWeightConverterBailingMoeV3VL,
    },
]
