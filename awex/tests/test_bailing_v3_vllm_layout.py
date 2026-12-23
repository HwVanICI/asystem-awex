# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch

from awex.models.bailing_v3 import (
    VLLMToHFWeightConverterBailingMoeV3,
    VLLMToHFWeightConverterBailingMoeV3VL,
)


def converter(tp, vl=False, ep=1, rank=0):
    config = NS(
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=4,
        hidden_size=16,
        num_hidden_layers=12,
        layer_group_size=6,
        num_experts=8,
    )
    cls = VLLMToHFWeightConverterBailingMoeV3
    if vl:
        config = NS(text_config=config)
        cls = VLLMToHFWeightConverterBailingMoeV3VL
    return cls(
        config,
        NS(tp_size=tp, ep_size=ep, device_backend="npu"),
        NS(tp_rank=rank, ep_rank=rank, tp_size=tp),
    )


@pytest.mark.parametrize("tp", [1, 2, 8])
@pytest.mark.parametrize("vl", [False, True])
@pytest.mark.parametrize("packed_beta", [False, True])
def test_kda_local_qkv_beta_views(tp, vl, packed_beta):
    full = [
        torch.arange(n * 16).reshape(n, 16).float() + i * 10000
        for i, n in enumerate([32, 32, 32, 8])
    ]
    for rank in range(tp):
        c = converter(tp, vl, rank=rank)
        targets = ["q_proj", "k_proj", "v_proj"] + (["b_proj"] if packed_beta else [])
        expected = [x.chunk(tp, 0)[rank] for x in full[: len(targets)]]
        local = torch.zeros(sum(x.shape[0] for x in expected), 16)
        prefix = "language_model." if vl else ""
        name = "qkvb_proj" if packed_beta else "qkv_proj"
        result = dict(
            c.convert_param(prefix + f"model.layers.0.self_attn.{name}.weight", local)
        )
        assert list(result) == [f"model.layers.0.attention.{t}.weight" for t in targets]
        for view, wanted in zip(result.values(), expected):
            assert (
                view.untyped_storage().data_ptr() == local.untyped_storage().data_ptr()
            )
            view.copy_(wanted)
        torch.testing.assert_close(local, torch.cat(expected))


@pytest.mark.parametrize("vl", [False, True])
@pytest.mark.parametrize("layer", range(12))
def test_output_projection_preserves_kda_mla_distinction(vl, layer):
    c = converter(2, vl)
    prefix = "language_model." if vl else ""
    weight = torch.ones(16, 16)
    name, view = c.convert_param(
        prefix + f"model.layers.{layer}.self_attn.o_proj.weight", weight
    )[0]
    target = "dense" if layer in (5, 11) else "o_proj"
    assert name == f"model.layers.{layer}.attention.{target}.weight"
    assert view is weight
    assert c.convert_param(prefix + "model.word_embeddings.weight", weight)[0] == (
        "model.embed_tokens.weight",
        weight,
    )


@pytest.mark.parametrize("vl", [False, True])
@pytest.mark.parametrize("ep", [1, 2, 4])
@pytest.mark.parametrize("kind", ["w13_weight", "w2_weight"])
def test_npu_expert_wrapper_keeps_ep_offsets_and_live_transposed_views(vl, ep, kind):
    for rank in range(ep):
        c = converter(2, vl, ep, rank)
        count = 8 // ep
        shape = (count, 16, 12) if kind == "w13_weight" else (count, 6, 16)
        raw = torch.arange(torch.tensor(shape).prod()).reshape(shape).float()
        prefix = "language_model." if vl else ""
        result = dict(
            c.convert_param(
                prefix + f"model.layers.2.mlp.experts.routed_experts.{kind}", raw
            )
        )
        assert len(result) == count * (2 if kind == "w13_weight" else 1)
        for local_id in range(count):
            expert = rank * count + local_id
            transposed = raw[local_id].transpose(0, 1)
            expected = (
                dict(zip(["gate_proj", "up_proj"], transposed.chunk(2, 0)))
                if kind == "w13_weight"
                else {"down_proj": transposed}
            )
            for proj, wanted in expected.items():
                name = f"model.layers.2.mlp.experts.{expert}.{proj}.weight"
                view = result[name]
                torch.testing.assert_close(view, wanted)
                assert (
                    view.untyped_storage().data_ptr()
                    == raw.untyped_storage().data_ptr()
                )
                view.fill_(-7)
                assert torch.all(wanted == -7)


def test_reject_invalid_packed_shape_or_mla_layer():
    c = converter(8)
    with pytest.raises(ValueError, match="shape"):
        c.convert_param(
            "model.layers.0.self_attn.qkvb_proj.weight", torch.empty(16, 16)
        )
    with pytest.raises(ValueError, match="MLA layer"):
        c.convert_param(
            "model.layers.5.self_attn.qkvb_proj.weight", torch.empty(13, 16)
        )
