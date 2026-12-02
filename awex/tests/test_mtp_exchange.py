# Licensed to the Awex developers under one
# or more contributor license agreements. See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership. The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied. See the License for the
# specific language governing permissions and limitations
# under the License.

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from awex.meta.train_meta_resolver import (
    McoreParamMetaResolver,
    _build_pp_stage_layer_id_map,
    _canonicalize_pp_layer_names_in_global_meta,
)
from awex.models.ascend.qwen3_5 import (
    McoreToHFWeightConverterQwen3VL,
    Qwen3VLShardingStrategy,
    VLLMToHFWeightConverterQwen3VL,
    convert_frozen_mtp_weights,
)
from awex.sharding.param_sharding import ShardingType
from awex.vllm_plugin import MTPModelView
from awex.writer import weights_writer


@pytest.fixture
def trained_converter():
    converter = McoreToHFWeightConverterQwen3VL.__new__(McoreToHFWeightConverterQwen3VL)
    converter.hf_config = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        num_experts=4,
        moe_intermediate_size=2,
        layer_types=["linear_attention"] * 60,
    )
    converter.rank_info = SimpleNamespace(
        pp_rank=4, pp_size=5, attn_tp_rank=0, attn_tp_size=2, ep_rank=1, ep_size=2
    )
    converter._pp_stage_layer_id_map = {(4, 0): {0: 48}}
    converter.infer_conf = {"has_mtp": True}
    converter._direct_moe = True
    converter._transpose_moe_fc1_for_npu = False
    converter.router_dtype = torch.bfloat16
    converter.infer_atten_tp_size = 2
    return converter


@pytest.mark.parametrize(
    "source,target",
    [
        ("eh_proj.weight", "fc.weight"),
        ("enorm.weight", "pre_fc_norm_embedding.weight"),
        ("hnorm.weight", "pre_fc_norm_hidden.weight"),
        ("final_layernorm.weight", "norm.weight"),
    ],
)
def test_trained_mtp_top_level_mapping_and_sharding(trained_converter, source, target):
    parameter = torch.ones(4, 16) if target == "fc.weight" else torch.ones(8)
    converted = dict(
        trained_converter.convert_param(
            f"module.language_model.mtp.layers.0.{source}", parameter
        )
    )
    assert converted.keys() == {f"mtp.{target}"}
    assert converted[f"mtp.{target}"] is parameter
    strategy = Qwen3VLShardingStrategy.__new__(Qwen3VLShardingStrategy)
    strategy.rank_info = SimpleNamespace(tp_size=2)
    expected = (
        (ShardingType.TP_SHARDING, 0, 2)
        if target == "fc.weight"
        else (ShardingType.NO_SHARDING, 0, 1)
    )
    assert strategy.get_sharding_strategy(f"mtp.{target}") == expected


@pytest.mark.parametrize("infer_tp", [2, 4])
def test_trained_mtp_qkv_is_full_attention_and_not_pp_remapped(
    monkeypatch, trained_converter, infer_tp
):
    from awex.converter import mcore_converter

    q = torch.arange(64.0).reshape(8, 8)
    z = q + 100
    k = torch.arange(32.0).reshape(4, 8) + 200
    v = k + 100
    full = torch.cat(
        [
            torch.cat(
                (
                    q[i * 4 : i * 4 + 4],
                    z[i * 4 : i * 4 + 4],
                    k[i * 2 : i * 2 + 2],
                    v[i * 2 : i * 2 + 2],
                )
            )
            for i in range(2)
        ]
    )
    monkeypatch.setattr(mcore_converter, "get_full_tensor", lambda *a, **k: full)
    trained_converter.infer_atten_tp_size = infer_tp
    output = []
    for rank, local in enumerate(full.chunk(2)):
        trained_converter.rank_info.attn_tp_rank = rank
        converted = dict(
            trained_converter.convert_param(
                "mtp.layers.0.mtp_model_layer.self_attention.linear_qkv.weight", local
            )
        )
        output.append(converted["mtp.layers.0.attention.query_key_value_proj.weight"])
    query = torch.stack((q.reshape(4, 2, 8), z.reshape(4, 2, 8)), dim=1).reshape(16, 8)
    expected = torch.cat(
        [
            torch.cat(
                (
                    query.chunk(infer_tp)[rank],
                    k.chunk(2)[rank * 2 // infer_tp],
                    v.chunk(2)[rank * 2 // infer_tp],
                )
            )
            for rank in range(infer_tp)
        ]
    )
    torch.testing.assert_close(torch.cat(output), expected, rtol=0, atol=0)


@pytest.mark.parametrize("native_moe", [False, True])
def test_trained_mtp_writer_uses_live_expert_weights(
    monkeypatch, trained_converter, native_moe
):
    model = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    parameter = model.weight
    source_name = "mtp.layers.0.mtp_model_layer.mlp.experts.linear_fc1.weight0"
    monkeypatch.setattr(
        weights_writer,
        "get_mcore_model_parameters",
        lambda model: {source_name: model.weight},
    )
    writer = weights_writer.WeightsExchangeShardingWriter.__new__(
        weights_writer.WeightsExchangeShardingWriter
    )
    writer.model = [model]
    writer.train_engine = SimpleNamespace(frozen_hf_parameters={})
    writer.hf_config = SimpleNamespace(tie_word_embeddings=False)
    writer.transfer_rank = 0
    writer.enable_mem_debug = False
    writer.weight_converter = trained_converter
    trained_converter._direct_moe = native_moe
    for version in (2.0, 5.0):
        with torch.no_grad():
            parameter.fill_(version)
        converted = writer.convert_parameters()
        prefix = "mtp.layers.0.mlp.experts.2."
        if native_moe:
            expected = {prefix + "gate_up_proj_transposed.weight": parameter.t()}
        else:
            expected = dict(
                zip(
                    (prefix + "gate_proj.weight", prefix + "up_proj.weight"),
                    parameter.chunk(2),
                )
            )
        assert converted.keys() == expected.keys()
        for name in expected:
            torch.testing.assert_close(converted[name], expected[name], rtol=0, atol=0)


def test_trained_mtp_metadata_does_not_extend_backbone_pp_layers():
    metadata = [
        {
            "rank_info": SimpleNamespace(pp_rank=0, pp_size=2),
            "params_meta": [{"name": "model.layers.0.weight"}],
        },
        {
            "rank_info": SimpleNamespace(pp_rank=1, pp_size=2),
            "params_meta": [{"name": "mtp.layers.0.mlp.gate.weight"}],
        },
    ]
    layout = _build_pp_stage_layer_id_map(metadata)
    assert layout == {(0, 0): {0: 0}}
    _canonicalize_pp_layer_names_in_global_meta(metadata, layout)
    assert metadata[1]["params_meta"][0]["name"] == "mtp.layers.0.mlp.gate.weight"


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("native_moe", [False, True])
def test_frozen_mtp_packs_qkv_and_native_experts(tp, native_moe):
    prefix = "mtp.layers.0."
    weights = {
        prefix + "self_attn.q_proj.weight": torch.arange(128.0).reshape(16, 8),
        prefix + "self_attn.k_proj.weight": torch.arange(32.0).reshape(4, 8) + 200,
        prefix + "self_attn.v_proj.weight": torch.arange(32.0).reshape(4, 8) + 400,
        prefix + "mlp.experts.0.gate_proj.weight": torch.arange(8.0).reshape(2, 4),
        prefix + "mlp.experts.0.up_proj.weight": torch.arange(8.0).reshape(2, 4) + 20,
        prefix + "mlp.experts.0.down_proj.weight": torch.arange(8.0).reshape(4, 2) + 40,
        "mtp.fc.weight": torch.arange(128.0).reshape(8, 16),
    }
    config = SimpleNamespace(text_config=SimpleNamespace(num_key_value_heads=2))
    result = convert_frozen_mtp_weights(
        weights,
        config,
        {
            "infer_atten_tp_size": tp,
            "direct_moe_transfer": native_moe,
        },
    )
    fused = result[f"tp{tp}/{prefix}attention.query_key_value_proj.weight"].chunk(tp)
    for rank, local in enumerate(fused):
        q = weights[prefix + "self_attn.q_proj.weight"].chunk(tp)[rank]
        count = min(tp, 2)
        kv_rank = rank if tp <= 2 else rank // 2
        k = weights[prefix + "self_attn.k_proj.weight"].chunk(count)[kv_rank]
        v = weights[prefix + "self_attn.v_proj.weight"].chunk(count)[kv_rank]
        torch.testing.assert_close(local, torch.cat((q, k, v)), rtol=0, atol=0)
    if native_moe:
        gate_up = torch.cat(
            (
                weights[prefix + "mlp.experts.0.gate_proj.weight"],
                weights[prefix + "mlp.experts.0.up_proj.weight"],
            )
        )
        torch.testing.assert_close(
            result[prefix + "mlp.experts.0.gate_up_proj_transposed.weight"],
            gate_up.t(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            result[prefix + "mlp.experts.0.down_proj_transposed.weight"],
            weights[prefix + "mlp.experts.0.down_proj.weight"].t(),
            rtol=0,
            atol=0,
        )
        assert prefix + "mlp.experts.0.up_proj.weight" not in result
    else:
        torch.testing.assert_close(
            result[prefix + "mlp.experts.0.gate_proj.weight"],
            weights[prefix + "mlp.experts.0.gate_proj.weight"],
            rtol=0,
            atol=0,
        )
    assert result["mtp.fc.weight"] is weights["mtp.fc.weight"]


def test_mtp_view_rewrites_private_weights_and_lm_head_in_place():
    target = nn.Module()
    target.config = SimpleNamespace()
    target.embed_tokens = nn.Embedding(4, 3)
    target.lm_head = nn.Linear(3, 4, bias=False)
    draft = nn.Module()
    draft.model = nn.Module()
    draft.model.embed_tokens = target.embed_tokens
    draft.model.fc = nn.Linear(6, 3, bias=False)
    draft.lm_head = nn.Linear(3, 4, bias=False)
    view = MTPModelView(target, draft)
    parameters = dict(view.named_parameters())
    assert set(parameters) == {"embed_tokens.weight", "lm_head.weight", "mtp.fc.weight"}
    pointers = [p.data_ptr() for p in (draft.model.fc.weight, draft.lm_head.weight)]
    for version in (2.0, 5.0):
        with torch.no_grad():
            parameters["mtp.fc.weight"].fill_(version)
            target.lm_head.weight.fill_(version)
            view.refresh_lm_head()
        torch.testing.assert_close(
            draft.model.fc.weight, torch.full((3, 6), version), rtol=0, atol=0
        )
        torch.testing.assert_close(
            draft.lm_head.weight, target.lm_head.weight, rtol=0, atol=0
        )
        assert pointers == [
            p.data_ptr() for p in (draft.model.fc.weight, draft.lm_head.weight)
        ]


@pytest.mark.parametrize("native_moe", [False, True])
def test_mtp_reader_expert_views_match_frozen_source(native_moe):
    text = SimpleNamespace(
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=8,
        moe_intermediate_size=2,
        num_experts=4,
    )
    config = SimpleNamespace(text_config=text)
    converter = VLLMToHFWeightConverterQwen3VL(
        config,
        SimpleNamespace(tp_size=2, ep_size=2, comm_backend="hccl"),
        SimpleNamespace(tp_rank=0, ep_rank=0, ep_tp_size=1),
    )
    converter._direct_moe = native_moe
    w13 = torch.arange(64).reshape(2, 8, 4).to(torch.bfloat16)
    w2 = torch.arange(32).reshape(2, 2, 8).to(torch.bfloat16)
    hf = {}
    for expert in range(2):
        prefix = f"mtp.layers.0.mlp.experts.{expert}."
        hf[prefix + "gate_proj.weight"] = w13[expert, :, :2].t()
        hf[prefix + "up_proj.weight"] = w13[expert, :, 2:].t()
        hf[prefix + "down_proj.weight"] = w2[expert].t()
    shared = "mtp.layers.0.mlp.shared_expert."
    hf[shared + "gate_proj.weight"] = w13[0, :, :2].t()
    hf[shared + "up_proj.weight"] = w13[0, :, 2:].t()
    hf[shared + "down_proj.weight"] = w2[0].t()
    source = convert_frozen_mtp_weights(
        hf, config, {"infer_atten_tp_size": 2, "direct_moe_transfer": native_moe}
    )
    received = dict(converter.convert_param("mtp.layers.0.mlp.experts.w13_weight", w13))
    received.update(converter.convert_param("mtp.layers.0.mlp.experts.w2_weight", w2))
    received.update(converter.convert_param(shared + "gate_up_proj.weight", w13[0].t()))
    received.update(converter.convert_param(shared + "down_proj.weight", w2[0].t()))
    assert source.keys() == received.keys()
    for name in source:
        torch.testing.assert_close(source[name], received[name], rtol=0, atol=0)


def test_frozen_hf_metadata_bypasses_training_pp_and_tp():
    metadata = [
        {
            "rank_info": SimpleNamespace(pp_rank=rank, pp_size=2),
            "params_meta": [
                {"name": "model.layers.0.weight", "vp_stage": 0},
                {"name": "mtp.layers.0.weight", "is_hf_weight": True},
            ],
        }
        for rank in range(2)
    ]
    layout = _build_pp_stage_layer_id_map(metadata)
    assert layout == {(0, 0): {0: 0}, (1, 0): {0: 1}}
    _canonicalize_pp_layer_names_in_global_meta(metadata, layout)
    assert metadata[1]["params_meta"][0]["name"] == "model.layers.1.weight"
    assert metadata[1]["params_meta"][1]["name"] == "mtp.layers.0.weight"
    resolver = McoreParamMetaResolver.__new__(McoreParamMetaResolver)
    assert resolver._get_sharding_info(
        "mtp.fc.weight", None, {"is_hf_weight": True}
    ) == (ShardingType.NO_SHARDING, 0, 1)


def test_writer_converts_only_required_frozen_parameters(monkeypatch):
    frozen = {"mtp.fc.weight": torch.arange(8.0).reshape(2, 4)}
    writer = weights_writer.WeightsExchangeShardingWriter.__new__(
        weights_writer.WeightsExchangeShardingWriter
    )
    writer.model = []
    writer.train_engine = SimpleNamespace(frozen_hf_parameters=frozen)
    writer.hf_config = SimpleNamespace(tie_word_embeddings=False)
    writer.transfer_rank = 0
    writer.enable_mem_debug = False
    monkeypatch.setattr(weights_writer.device_util, "get_torch_device", lambda: "cpu")
    converted = writer.convert_parameters(required_names={"mtp.fc.weight"})
    assert converted.keys() == frozen.keys()
    torch.testing.assert_close(
        converted["mtp.fc.weight"], frozen["mtp.fc.weight"], rtol=0, atol=0
    )
    assert writer.convert_parameters(required_names={"other.weight"}) == {}
