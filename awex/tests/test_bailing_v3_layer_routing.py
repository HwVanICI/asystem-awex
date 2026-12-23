from types import SimpleNamespace as NS

import pytest
import torch

import awex.models.bailing_v3 as bailing
from awex.models.registry import get_train_weights_converter


def converter(monkeypatch, vl=True, pp_rank=0, layers=12, group=6):
    import awex.util.mindspeed

    monkeypatch.setattr(
        awex.util.mindspeed, "ensure_mindspeed_patched", lambda *args: None
    )
    # CPU conversion test: no process group or communication is exercised.
    monkeypatch.setattr(bailing, "get_full_tensor", lambda value, dim=0: value)
    text = NS(
        num_hidden_layers=layers,
        layer_group_size=group,
        hidden_size=8,
        num_attention_heads=4,
        kv_channels=2,
    )
    cfg = NS(text_config=text) if vl else text
    rank = NS(
        tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0, pp_size=2, pp_rank=pp_rank
    )
    return get_train_weights_converter(
        "mcore",
        "BailingMoeV3VLForConditionalGeneration" if vl else "BailingMoeV3ForCausalLM",
        cfg,
        rank,
        {
            "infer_atten_tp_size": 8,
            "device_backend": "npu",
            "train_pp_stage_layer_id_map": {
                (0, 0): {i: i for i in range(6)},
                (1, 0): {i: i + 6 for i in range(6)},
            },
        },
        # Deliberately absent: layer_group_size (as in the production bridge).
        tf_config=NS(hidden_size=8, num_attention_heads=4),
    )


@pytest.mark.parametrize("vl", [False, True])
@pytest.mark.parametrize("pp_rank", [0, 1])
@pytest.mark.parametrize("local_layer", range(6))
def test_kda_mla_routing_through_registry_and_pipeline(
    monkeypatch, vl, pp_rank, local_layer
):
    conv = converter(monkeypatch, vl, pp_rank)
    prefix = "language_model." if vl else ""
    prefix += f"decoder.layers.{local_layer}.self_attention."
    global_layer = pp_rank * 6 + local_layer
    if local_layer != 5:
        cases = {
            "dt_bias": ((8,), "dt_bias"),
            "A_log": ((8,), "A_log"),
            "beta_proj.weight": ((4, 8), "b_proj.weight"),
            "out_proj.weight": ((8, 8), "o_proj.weight"),
            "out_norm.weight": ((2,), "o_norm.weight"),
        }
        for source, (shape, target) in cases.items():
            value = torch.ones(shape)
            result = conv.convert_param(prefix + source, value)
            assert result[0][0] == f"model.layers.{global_layer}.attention.{target}"
            torch.testing.assert_close(result[0][1], value, rtol=0, atol=0)
        for source, size, targets in (
            ("in_proj.weight", 40, ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj")),
            ("conv1d.weight", 24, ("q_conv1d", "k_conv1d", "v_conv1d")),
        ):
            value = torch.arange(size * 8).reshape(size, 8).float()
            result = conv.convert_param(prefix + source, value)
            assert [name for name, _ in result] == [
                f"model.layers.{global_layer}.attention.{target}.weight"
                for target in targets
            ]
            torch.testing.assert_close(
                torch.cat([v for _, v in result]), value, rtol=0, atol=0
            )
    else:
        for source, target in (
            ("linear_gate.weight", "g_proj.weight"),
            ("linear_kv_up_proj.weight", "kv_b_proj.weight"),
            ("linear_proj.weight", "dense.weight"),
        ):
            value = torch.ones(8, 8)
            result = conv.convert_param(prefix + source, value)
            assert result[0][0] == f"model.layers.{global_layer}.attention.{target}"


@pytest.mark.parametrize("layers,group", [(12, 6), (8, 6), (48, 6), (12, 1)])
def test_classification_matches_bridge_rule(monkeypatch, layers, group):
    conv = converter(monkeypatch, layers=layers, group=group)
    expected = [
        group > 1 and i < (layers // group) * group and (i + 1) % group != 0
        for i in range(layers)
    ]
    assert [conv._is_linear_layer(i) for i in range(layers)] == expected
    # An unrelated/stale Megatron value must not override the HF layout.
    conv.tf_config.layer_group_size = 1
    assert [conv._is_linear_layer(i) for i in range(layers)] == expected
