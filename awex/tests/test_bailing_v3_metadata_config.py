# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from awex.meta.meta_resolver import ParamMetaResolver
from awex.models.bailing_v3_vl import language_config_for_metadata


class Resolver(ParamMetaResolver):
    def get_model_arch_name(self):
        return self.hf_config.architectures[0]

    def get_parameters_meta(self):
        return []

    def _get_params_raw_meta(self):
        return []

    def _get_sharding_info(self, *args):
        raise NotImplementedError


@pytest.mark.parametrize("layers", [12, 42])
@pytest.mark.parametrize("legacy_top_level", [False, True])
def test_bailing_vl_uses_text_layers_and_preserves_outer_config(
    layers, legacy_top_level
):
    cfg = NS(
        model_type="bailing_moe_v3_vl",
        architectures=["BailingMoeV3VLForConditionalGeneration"],
        text_config=NS(
            num_hidden_layers=layers, hidden_size=2560, num_attention_heads=32
        ),
        vision_config=NS(depth=27),
    )
    if legacy_top_level:
        cfg.num_hidden_layers = 999
    before = vars(cfg).copy()
    resolver = Resolver(cfg)
    assert resolver.num_hidden_layers == layers
    assert resolver.hf_config is cfg
    assert resolver.get_model_arch_name() == cfg.architectures[0]
    assert language_config_for_metadata(cfg) is cfg.text_config
    assert vars(cfg) == before


@pytest.mark.parametrize("model_type", ["qwen3_vl", "qwen3", "bailing_moe_v3"])
def test_other_models_keep_existing_top_level_behavior(model_type):
    cfg = NS(
        model_type=model_type,
        num_hidden_layers=24,
        text_config=NS(num_hidden_layers=42),
    )
    assert language_config_for_metadata(cfg) is cfg
    assert Resolver(cfg).num_hidden_layers == 24


def test_class_name_guard():
    cfg = type("BailingMoeV3VLConfig", (), {})()
    cfg.text_config = NS(num_hidden_layers=42)
    assert Resolver(cfg).num_hidden_layers == 42


@pytest.mark.parametrize("outer_dict", [False, True])
def test_serialized_bailing_text_config(outer_dict):
    from transformers import PretrainedConfig

    payload = {
        "model_type": "bailing_moe_v3_vl",
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 42,
            "hidden_size": 2560,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "intermediate_size": 6144,
            "num_experts": 512,
            "head_dim": 128,
            "kv_lora_rank": 512,
            "q_lora_rank": None,
            "qk_rope_head_dim": 64,
            "layer_group_size": 6,
        },
        "vision_config": {"depth": 27},
    }
    cfg = payload if outer_dict else PretrainedConfig.from_dict(payload)
    text = language_config_for_metadata(cfg)
    for field, value in payload["text_config"].items():
        assert getattr(text, field) == value
    assert Resolver(cfg).num_hidden_layers == 42
    assert isinstance(cfg["text_config"] if outer_dict else cfg.text_config, dict)


def test_awex_transport_and_training_resolver(monkeypatch):
    from transformers import PretrainedConfig

    import awex.meta.train_meta_resolver as train_module
    import awex.sharding.mcore_sharding as sharding
    from awex.meta.train_meta_resolver import McoreParamMetaResolver
    from awex.util.common import from_binary, simple_hf_config, to_binary

    class BailingMoeV3VLConfig(PretrainedConfig):
        model_type = "bailing_moe_v3_vl"

    cfg = BailingMoeV3VLConfig(
        architectures=["BailingMoeV3VLForConditionalGeneration"],
        text_config={"num_hidden_layers": 42, "hidden_size": 2560},
        vision_config={"depth": 27},
    )
    transported = from_binary(to_binary({"hf_config": simple_hf_config(cfg)}))
    assert isinstance(transported["hf_config"].text_config, dict)
    assert language_config_for_metadata(transported["hf_config"]).hidden_size == 2560
    monkeypatch.setattr(train_module, "_maybe_get_tf_config", lambda models: NS())
    monkeypatch.setattr(sharding, "get_mcore_rank_info", lambda: NS(global_rank=0))
    monkeypatch.setattr(sharding, "get_mcore_sharding_strategy", lambda *args: NS())
    monkeypatch.setattr(
        McoreParamMetaResolver, "_collect_model_param_raw_info", lambda self, *args: []
    )
    monkeypatch.setattr(McoreParamMetaResolver, "_build_params_meta", lambda self: [])
    resolver = McoreParamMetaResolver(
        NS(model=NS(), enable_debug_mode=False),
        cfg,
        transported,
    )
    assert resolver.num_hidden_layers == 42
    assert resolver.hf_config is cfg
    assert resolver.infer_hf_config is transported["hf_config"]
