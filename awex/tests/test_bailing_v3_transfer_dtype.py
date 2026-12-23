# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch

import awex.models.bailing_v3 as bailing
from awex.models.registry import get_train_weights_converter
from awex.sharding.param_sharding import ShardingType


def training(monkeypatch, vl, tp=1, rank=0, engine="vllm"):
    import awex.util.mindspeed

    monkeypatch.setattr(
        awex.util.mindspeed, "ensure_mindspeed_patched", lambda *args: None
    )
    text = NS(
        num_hidden_layers=12,
        layer_group_size=6,
        hidden_size=16,
        num_attention_heads=32,
        num_key_value_heads=32,
        head_dim=4,
    )
    config = NS(text_config=text) if vl else text
    ranks = NS(
        tp_size=tp,
        tp_rank=rank,
        attn_tp_size=tp,
        attn_tp_rank=rank,
        pp_size=1,
        pp_rank=0,
    )
    return get_train_weights_converter(
        "mcore",
        "BailingMoeV3VLForConditionalGeneration" if vl else "BailingMoeV3ForCausalLM",
        config,
        ranks,
        {
            "engine_name": engine,
            "infer_atten_tp_size": 8,
            "router_dtype": "bf16",
            "device_backend": "npu",
        },
        tf_config=NS(hidden_size=16, num_attention_heads=32),
    )


def inference(vl, tp):
    text = NS(
        num_hidden_layers=12,
        layer_group_size=6,
        hidden_size=16,
        num_attention_heads=32,
        num_key_value_heads=32,
        head_dim=4,
    )
    cls = (
        bailing.VLLMToHFWeightConverterBailingMoeV3VL
        if vl
        else bailing.VLLMToHFWeightConverterBailingMoeV3
    )
    return cls(
        NS(text_config=text) if vl else text,
        NS(tp_size=tp, ep_size=1, device_backend="npu"),
        NS(tp_size=tp, tp_rank=0, ep_rank=0),
    )


@pytest.mark.parametrize("vl", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "source,target",
    [
        ("mlp.router.weight", "mlp.gate.weight"),
        ("mlp.router.expert_bias", "mlp.gate.expert_bias"),
    ],
)
def test_router_cast_has_no_bf16_round_trip(monkeypatch, vl, dtype, source, target):
    c = training(monkeypatch, vl)
    # These FP32 values deliberately cannot be represented exactly in BF16.
    original = torch.tensor([1.0001, 1.003, -0.2001], dtype=dtype)
    snapshot = original.clone()
    prefix = "language_model." if vl else ""
    name, result = c.convert_param(prefix + "decoder.layers.2." + source, original)[0]
    assert name == "model.layers.2." + target
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, snapshot.float(), rtol=0, atol=0)
    assert original.dtype == dtype
    torch.testing.assert_close(original, snapshot, rtol=0, atol=0)


@pytest.mark.parametrize("vl", [False, True])
@pytest.mark.parametrize("train_tp", [1, 2, 4])
@pytest.mark.parametrize("infer_tp", [1, 2, 8])
def test_conv_tp_resharding_and_fp32_destination(monkeypatch, vl, train_tp, infer_tp):
    components = [
        torch.arange(128 * 4).reshape(128, 1, 4).to(torch.bfloat16) + i * 512
        for i in range(3)
    ]
    packed_ranks = [
        torch.cat([x.chunk(train_tp, 0)[r] for x in components])
        for r in range(train_tp)
    ]
    gathered = torch.cat(packed_ranks)
    # Simulate the TP all-gather payload, retaining real rank-interleaved order.
    monkeypatch.setattr(bailing, "get_full_tensor", lambda value, dim=0: gathered)
    prefix = "language_model." if vl else ""
    source_parts = {}
    for rank, raw in enumerate(packed_ranks):
        before = raw.clone()
        c = training(monkeypatch, vl, train_tp, rank)
        for name, value in c.convert_param(
            prefix + "decoder.layers.0.self_attention.conv1d.weight", raw
        ):
            assert value.dtype == torch.float32
            source_parts.setdefault(name, []).append(value)
        torch.testing.assert_close(raw, before, rtol=0, atol=0)
        assert raw.dtype == torch.bfloat16
    c = inference(vl, infer_tp)
    for index, (name, parts) in enumerate(source_parts.items()):
        full = torch.cat(parts)
        torch.testing.assert_close(full, components[index].float(), rtol=0, atol=0)
        for rank in range(infer_tp):
            raw = torch.empty(128 // infer_tp, 1, 4, dtype=torch.float32)
            target, view = c.convert_param(
                prefix + name.replace(".attention.", ".self_attn."), raw
            )[0]
            assert target == name and view.dtype == full.dtype
            view.copy_(full.chunk(infer_tp, 0)[rank])
            torch.testing.assert_close(
                raw, components[index].float().chunk(infer_tp, 0)[rank], rtol=0, atol=0
            )


@pytest.mark.parametrize("vl", [False, True])
@pytest.mark.parametrize("tp", [1, 2, 8])
def test_a_log_view_and_global_sharding(vl, tp):
    c = inference(vl, tp)
    prefix = "language_model." if vl else ""
    strategy = bailing.BailingV3ShardingStrategy(
        engine_name="vllm",
        enable_dp_attention=False,
        enable_dp_lm_head=False,
        moe_dense_tp_size=tp,
        tp_size=tp,
        ep_size=1,
        ep_tp_size=1,
        rank_info=NS(tp_size=tp),
    )
    full = torch.arange(32).float()
    for rank in range(tp):
        raw = torch.zeros(1, 1, 32 // tp, 1)
        name, view = c.convert_param(prefix + "model.layers.0.self_attn.A_log", raw)[0]
        assert view.shape == (32 // tp,)
        kind, axis, count = strategy.get_sharding_strategy(name)
        assert axis == 0 and count == tp
        assert kind == (
            ShardingType.TP_SHARDING if tp > 1 else ShardingType.NO_SHARDING
        )
        assert view.shape[axis] * count == 32
        assert view.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
        view.copy_(full.chunk(tp)[rank])
        torch.testing.assert_close(raw.flatten(), full.chunk(tp)[rank])
    with pytest.raises(ValueError, match="Unexpected Bailing A_log layout"):
        c.convert_param(
            prefix + "model.layers.0.self_attn.A_log", torch.zeros(2, 32 // tp)
        )


def test_other_backend_keeps_router_policy(monkeypatch):
    c = training(monkeypatch, False, engine="sglang")
    result = c.convert_param("decoder.layers.2.mlp.router.weight", torch.ones(2))[0][1]
    assert result.dtype == torch.bfloat16
