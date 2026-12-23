# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch

import awex.converter.mcore_converter as generic
import awex.models.bailing_v3 as bailing
from awex.sharding.param_sharding import ShardingType
from awex.tests.test_bailing_v3_transfer_dtype import inference, training


def configure(c, q_lora=None):
    c.hf_config.kv_lora_rank = 4
    c.hf_config.qk_rope_head_dim = 2
    c.hf_config.q_lora_rank = q_lora
    c.fuse_qkv_a_proj = q_lora is not None
    return c


@pytest.mark.parametrize("vl", [False, True])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_replicated_down_projection_never_gathers(monkeypatch, vl, tp):
    def unexpected(*args, **kwargs):
        pytest.fail("Replicated MLA weight must not be gathered")

    monkeypatch.setattr(generic, "get_full_tensor", unexpected)
    weight = torch.arange(96).reshape(6, 16).to(torch.bfloat16)
    prefix = "language_model." if vl else ""
    outputs = []
    for rank in range(tp):
        c = configure(training(monkeypatch, vl, tp, rank))
        outputs.extend(
            c.convert_param(
                prefix + "decoder.layers.5.self_attention.linear_kv_down_proj.weight",
                weight,
            )
        )
    assert len(outputs) == 1
    name, value = outputs[0]
    assert name == "model.layers.5.attention.kv_a_proj_with_mqa.weight"
    torch.testing.assert_close(value, weight, rtol=0, atol=0)
    assert value.data_ptr() == weight.data_ptr()
    # Inference TP=8 holds this particular projection replicated, not split.
    infer = inference(vl, 8)
    dest = torch.zeros_like(weight)
    target, view = infer.convert_param(
        prefix + name.replace(".attention.", ".self_attn."), dest
    )[0]
    assert target == name
    view.copy_(value)
    torch.testing.assert_close(dest, weight, rtol=0, atol=0)
    for engine, size in [("mcore", tp), ("vllm", 8)]:
        strategy = bailing.BailingV3ShardingStrategy(
            engine_name=engine,
            enable_dp_attention=False,
            enable_dp_lm_head=False,
            moe_dense_tp_size=size,
            tp_size=size,
            ep_size=1,
            ep_tp_size=1,
            rank_info=NS(tp_size=size, tp_rank=0),
        )
        kind, _, count = strategy.get_sharding_strategy(
            name, param_meta={"shape": value.shape}
        )
        assert kind == ShardingType.NO_SHARDING and count == 1


@pytest.mark.parametrize("vl", [False, True])
@pytest.mark.parametrize("order", [("q", "kv"), ("kv", "q")])
def test_replicated_q_kv_fusion_preserves_order(monkeypatch, vl, order):
    monkeypatch.setattr(
        generic, "get_full_tensor", lambda *a, **k: pytest.fail("unexpected gather")
    )
    c = configure(training(monkeypatch, vl, 2, 0), q_lora=4)
    weights = {"q": torch.full((4, 16), 1.0), "kv": torch.full((6, 16), 2.0)}
    result = []
    for key in order:
        result.extend(
            c._convert_mla_attention_param(
                f"self_attention.linear_{key}_down_proj.weight", weights[key], "5"
            )
        )
    assert len(result) == 1
    assert result[0][0] == "attention.fused_qkv_a_proj_with_mqa.weight"
    torch.testing.assert_close(result[0][1], torch.cat([weights["q"], weights["kv"]]))


@pytest.mark.parametrize("vl", [False, True])
def test_actual_row_shards_still_gather(monkeypatch, vl):
    c = configure(training(monkeypatch, vl, 2, 0))
    full = torch.arange(96).reshape(6, 16).float()
    calls = []

    def gather(value, dim=0):
        calls.append(value.shape)
        return full

    monkeypatch.setattr(generic, "get_full_tensor", gather)
    result = c._convert_mla_attention_param(
        "self_attention.linear_kv_down_proj.weight", full[:3], "5"
    )
    assert calls == [torch.Size([3, 16])]
    torch.testing.assert_close(result[0][1], full)


def test_invalid_projection_shape_fails_before_collective(monkeypatch):
    c = configure(training(monkeypatch, True, 2, 0))
    monkeypatch.setattr(
        generic, "get_full_tensor", lambda *a, **k: pytest.fail("unexpected gather")
    )
    with pytest.raises(ValueError, match="neither replicated"):
        c._convert_mla_attention_param(
            "self_attention.linear_kv_down_proj.weight", torch.zeros(12, 16), "5"
        )
