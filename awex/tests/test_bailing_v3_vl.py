# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch

from awex.models.bailing_v3_vl import (
    BailingV3VLMcoreMixin,
    BailingV3VLShardingMixin,
    BailingV3VLVLLMMixin,
    convert_vision,
    vision_layout,
)
from awex.sharding.param_sharding import ShardingStrategy, ShardingType


def config():
    return NS(
        vision_config=NS(
            hidden_size=16,
            intermediate_size=32,
            num_heads=8,
            spatial_merge_size=2,
            in_channels=3,
            temporal_patch_size=2,
            patch_size=2,
            num_position_embeddings=16,
            depth=2,
        ),
        text_config=NS(hidden_size=32),
    )


class Strategy(BailingV3VLShardingMixin, ShardingStrategy):
    pass


def strategy(engine, tp, config_):
    return Strategy(
        engine_name=engine,
        enable_dp_attention=False,
        enable_dp_lm_head=False,
        moe_dense_tp_size=tp,
        tp_size=tp,
        ep_size=1,
        ep_tp_size=1,
        rank_info=NS(tp_size=tp),
        hf_config=config_,
    )


NAMES = (
    [
        "model.visual.patch_embed.proj.weight",
        "model.visual.patch_embed.proj.bias",
        "model.visual.pos_embed.weight",
        "model.visual.merger.norm.weight",
        "model.visual.merger.norm.bias",
    ]
    + [
        f"model.visual.blocks.0.{suffix}.{kind}"
        for suffix in (
            "norm1",
            "norm2",
            "attn.qkv",
            "attn.proj",
            "mlp.linear_fc1",
            "mlp.linear_fc2",
        )
        for kind in ("weight", "bias")
    ]
    + [f"linear_proj.{i}.{kind}" for i in (0, 2) for kind in ("weight", "bias")]
)


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("encoder_dp", [False, True])
@pytest.mark.parametrize("name", NAMES)
def test_transfer_views_and_sharding(name, tp, encoder_dp):
    cfg = config()
    shape, dim = vision_layout(name, cfg)
    full = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(
        shape
    )
    source = dict(convert_vision(name, full, cfg, 2, training=True))
    replicated = dim is None or (encoder_dp and name.startswith("model.visual."))
    for rank in range(tp):
        if replicated:
            local = torch.empty_like(full)
        elif ".attn.qkv." in name:
            local = torch.empty_like(
                torch.cat([x.chunk(tp, 0)[rank] for x in full.chunk(3, 0)])
            )
        else:
            local = torch.empty_like(full.chunk(tp, dim)[rank])
        dest = dict(convert_vision(name, local, cfg, tp))
        assert source.keys() == dest.keys()
        for canonical, view in dest.items():
            kind, axis, shards = strategy("vllm", tp, cfg).get_sharding_strategy(
                canonical, param_meta={"shape": view.shape}
            )
            assert (
                strategy("mcore", 2, cfg).get_sharding_strategy(canonical)[0]
                == ShardingType.NO_SHARDING
            )
            if replicated or tp == 1:
                assert kind == ShardingType.NO_SHARDING
                expected = source[canonical]
            else:
                assert kind == ShardingType.TP_SHARDING
                assert shards == tp
                expected = source[canonical].chunk(tp, axis)[rank]
            view.copy_(expected)
            assert (
                view.untyped_storage().data_ptr() == local.untyped_storage().data_ptr()
            )
        if replicated:
            expected_local = full
        elif ".attn.qkv." in name:
            expected_local = torch.cat([x.chunk(tp, 0)[rank] for x in full.chunk(3, 0)])
        else:
            expected_local = full.chunk(tp, dim)[rank]
        torch.testing.assert_close(local, expected_local)


class Parent:
    def __init__(self, config, *args):
        self.received_config = config

    def convert_param(self, name, parameter, **kwargs):
        return name, parameter, kwargs


class Train(BailingV3VLMcoreMixin, Parent):
    pass


class Infer(BailingV3VLVLLMMixin, Parent):
    pass


def test_nested_language_routes_through_existing_converter():
    cfg = config()
    train = Train(cfg, NS(tp_size=2), {}, object())
    infer = Infer(cfg, NS(), NS(tp_size=8))
    tensor = torch.ones(1)
    assert train.received_config is cfg.text_config
    assert infer.received_config is cfg.text_config
    assert train.convert_param(
        "module.module.language_model.decoder.layers.0.input_layernorm.weight",
        tensor,
        vp_stage=1,
    ) == ("decoder.layers.0.input_layernorm.weight", tensor, {"vp_stage": 1})
    assert (
        infer.convert_param("language_model.model.layers.0.mlp.gate.weight", tensor)[0]
        == "model.layers.0.mlp.gate.weight"
    )


@pytest.mark.parametrize(
    "name", ["model.visual.blocks.99.norm1.weight", "model.visual.unknown.weight"]
)
def test_reject_unknown_vision_names(name):
    with pytest.raises(ValueError, match="Unsupported"):
        convert_vision(name, torch.ones(16), config(), 8)


def test_reject_bad_shape_and_training_shard():
    for training in (False, True):
        with pytest.raises(ValueError, match="layout mismatch"):
            convert_vision(
                "linear_proj.0.weight",
                torch.ones(3, 64),
                config(),
                8,
                training=training,
            )
    with pytest.raises(ValueError, match="layout mismatch"):
        convert_vision(
            "linear_proj.0.weight", torch.ones(4, 64), config(), 8, training=True
        )


def test_other_parameters_keep_parent_sharding():
    s = strategy("vllm", 8, config())
    assert s.get_sharding_strategy("model.layers.0.input_layernorm.weight") == (
        ShardingType.NO_SHARDING,
        0,
        1,
    )


def test_serialized_language_config_routes_to_both_converters():
    from transformers import PretrainedConfig

    from awex.util.common import from_binary, simple_hf_config, to_binary

    class BailingMoeV3VLConfig(PretrainedConfig):
        model_type = "bailing_moe_v3_vl"

    cfg = BailingMoeV3VLConfig(
        text_config={
            "num_hidden_layers": 42,
            "hidden_size": 2560,
            "num_attention_heads": 32,
            "num_experts": 512,
            "layer_group_size": 6,
            "kv_lora_rank": 512,
        },
        vision_config={"depth": 27},
    )
    cfg = from_binary(to_binary(simple_hf_config(cfg)))
    train = Train(cfg, NS(tp_size=2), {}, object())
    infer = Infer(cfg, NS(), NS(tp_size=8))
    for converter in (train, infer):
        assert converter.vl_config is cfg
        for key, value in cfg.text_config.items():
            assert getattr(converter.received_config, key) == value
    assert isinstance(cfg.text_config, dict)
