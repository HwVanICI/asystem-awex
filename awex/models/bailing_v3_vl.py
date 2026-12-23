# SPDX-License-Identifier: Apache-2.0
"""Bailing V3 VL transfer views; canonical names are internal to AWEX."""

import re

from awex.sharding.param_sharding import ShardingType


def _field(config, key):
    return config[key] if isinstance(config, dict) else getattr(config, key)


def language_config_for_metadata(config):
    """Use nested language metadata only for Bailing V3 VL; retain other configs."""
    model_type = (
        config.get("model_type")
        if isinstance(config, dict)
        else getattr(config, "model_type", None)
    )
    if (
        model_type == "bailing_moe_v3_vl"
        or type(config).__name__ == "BailingMoeV3VLConfig"
    ):
        return _language_config(config)
    return config


def _language_config(config):
    """Read Bailing VL language config in loaded or AWEX-serialized form."""
    text = _field(config, "text_config")
    if isinstance(text, dict):
        # simple_hf_config wraps only the outer mapping in AttrDict.
        from transformers import PretrainedConfig

        return PretrainedConfig.from_dict(text)
    return text


def vision_layout(name, config):
    """Return full HF shape and vLLM TP dimension (None means replicated)."""
    vision = _field(config, "vision_config")
    text = _field(config, "text_config")
    hidden = int(_field(vision, "hidden_size"))
    intermediate = int(_field(vision, "intermediate_size"))
    language_hidden = int(_field(text, "hidden_size"))
    merged = hidden * int(_field(vision, "spatial_merge_size")) ** 2
    fixed = {
        "model.visual.patch_embed.proj.weight": (
            (
                hidden,
                int(_field(vision, "in_channels")),
                int(_field(vision, "temporal_patch_size")),
                int(_field(vision, "patch_size")),
                int(_field(vision, "patch_size")),
            ),
            None,
        ),
        "model.visual.patch_embed.proj.bias": ((hidden,), None),
        "model.visual.pos_embed.weight": (
            (int(_field(vision, "num_position_embeddings")), hidden),
            None,
        ),
        "model.visual.merger.norm.weight": ((hidden,), None),
        "model.visual.merger.norm.bias": ((hidden,), None),
        "linear_proj.0.weight": ((language_hidden, merged), 0),
        "linear_proj.0.bias": ((language_hidden,), 0),
        "linear_proj.2.weight": ((language_hidden, language_hidden), 1),
        "linear_proj.2.bias": ((language_hidden,), None),
    }
    if name in fixed:
        return fixed[name]
    match = re.fullmatch(r"model\.visual\.blocks\.(\d+)\.(.+)", name)
    if match is None or int(match[1]) >= int(_field(vision, "depth")):
        raise ValueError(f"Unsupported Bailing V3 vision parameter: {name}")
    suffix = match[2]
    layouts = {
        "norm1.weight": ((hidden,), None),
        "norm1.bias": ((hidden,), None),
        "norm2.weight": ((hidden,), None),
        "norm2.bias": ((hidden,), None),
        "attn.qkv.weight": ((3 * hidden, hidden), 0),
        "attn.qkv.bias": ((3 * hidden,), 0),
        "attn.proj.weight": ((hidden, hidden), 1),
        "attn.proj.bias": ((hidden,), None),
        "mlp.linear_fc1.weight": ((intermediate, hidden), 0),
        "mlp.linear_fc1.bias": ((intermediate,), 0),
        "mlp.linear_fc2.weight": ((hidden, intermediate), 1),
        "mlp.linear_fc2.bias": ((hidden,), None),
    }
    for part in ("q", "k", "v"):
        layouts[f"attn.{part}_proj.weight"] = ((hidden, hidden), 0)
        layouts[f"attn.{part}_proj.bias"] = ((hidden,), 0)
    if suffix not in layouts:
        raise ValueError(f"Unsupported Bailing V3 vision parameter: {name}")
    return layouts[suffix]


def _check_shape(name, shape, config, tp_size, training=False):
    full_shape, dim = vision_layout(name, config)
    shape = tuple(shape)
    if shape == full_shape:
        return None
    if not training and dim is not None and tp_size > 1:
        # Packed QKV must have an integral number of heads per TP rank.
        if ".attn.qkv." in name or any(
            f".attn.{part}_proj." in name for part in ("q", "k", "v")
        ):
            heads = int(_field(_field(config, "vision_config"), "num_heads"))
            if heads % tp_size:
                raise ValueError(f"Vision heads={heads} not divisible by TP={tp_size}")
        if full_shape[dim] % tp_size == 0:
            local_shape = list(full_shape)
            local_shape[dim] //= tp_size
            if shape == tuple(local_shape):
                return dim
    raise ValueError(
        f"Bailing V3 VL layout mismatch: {name} shape={shape}, "
        f"full_shape={full_shape}, TP={tp_size}, training={training}"
    )


def convert_vision(name, parameter, config, tp_size, training=False):
    _check_shape(name, parameter.shape, config, tp_size, training)
    if ".attn.qkv." in name:
        # Both implementations store Q, K, V consecutively, but vLLM stores
        # only local heads. Return views so reader writes update live weights.
        if parameter.shape[0] % 3:
            raise ValueError(f"Invalid packed vision QKV shape: {name}")
        return [
            (name.replace(".attn.qkv.", f".attn.{part}_proj."), view)
            for part, view in zip(("q", "k", "v"), parameter.chunk(3, dim=0))
        ]
    return [(name, parameter)]


class BailingV3VLMcoreMixin:
    def __init__(self, hf_config, rank_info, infer_conf, tf_config):
        self.vl_config = hf_config
        super().__init__(_language_config(hf_config), rank_info, infer_conf, tf_config)

    def convert_param(self, name, parameter, vp_stage=None):
        while name.startswith("module."):
            name = name.removeprefix("module.")
        if name.startswith("language_model."):
            return super().convert_param(
                name.removeprefix("language_model."), parameter, vp_stage=vp_stage
            )
        if name.startswith("vision_model."):
            name = "model.visual." + name.removeprefix("vision_model.")
        if name.startswith(("model.visual.", "linear_proj.")):
            return convert_vision(
                name, parameter, self.vl_config, self.rank_info.tp_size, training=True
            )
        raise ValueError(f"Unsupported Bailing V3 VL training parameter: {name}")


class BailingV3VLVLLMMixin:
    def __init__(self, hf_config, infer_engine_config, rank_info):
        self.vl_config = hf_config
        super().__init__(_language_config(hf_config), infer_engine_config, rank_info)

    def convert_param(self, name, parameter):
        if name.startswith("language_model."):
            return super().convert_param(
                name.removeprefix("language_model."), parameter
            )
        if name.startswith("visual."):
            name = "model.visual." + name.removeprefix("visual.")
        for source, target in (
            ("linear_proj.linear_fc1.", "linear_proj.0."),
            ("linear_proj.linear_fc2.", "linear_proj.2."),
        ):
            if name.startswith(source):
                name = target + name.removeprefix(source)
        if name.startswith(("model.visual.", "linear_proj.")):
            return convert_vision(
                name, parameter, self.vl_config, self.rank_info.tp_size
            )
        raise ValueError(f"Unsupported Bailing V3 VL inference parameter: {name}")


class BailingV3VLShardingMixin:
    def __init__(self, *args, hf_config=None, **kwargs):
        self.vl_config = hf_config
        super().__init__(*args, **kwargs)

    def get_sharding_strategy(self, parameter_name, **kwargs):
        if not parameter_name.startswith(("model.visual.", "linear_proj.")):
            return super().get_sharding_strategy(parameter_name, **kwargs)
        if self.engine_name == "mcore":
            # Native HF vision tower + projector are replicated on stage 0.
            return ShardingType.NO_SHARDING, 0, 1
        if self.engine_name != "vllm":
            raise NotImplementedError("Bailing V3 VL vision transfer requires vLLM")
        if self.vl_config is None or "param_meta" not in kwargs:
            raise ValueError(
                "Bailing V3 VL sharding requires config and tensor metadata"
            )
        rank = kwargs.get("rank_info", self.rank_info)
        dim = _check_shape(
            parameter_name, kwargs["param_meta"]["shape"], self.vl_config, rank.tp_size
        )
        # Compare with full config shapes, so a replicated (encoder DP) tower
        # is handled independently of the TP-sharded projector.
        if dim is None:
            return ShardingType.NO_SHARDING, 0, 1
        return ShardingType.TP_SHARDING, dim, rank.tp_size
