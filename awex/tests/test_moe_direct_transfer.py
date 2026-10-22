# Licensed to the Awex developers under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

from types import SimpleNamespace

import pytest
import torch

from awex.config import InferenceConfig
from awex.converter.mcore_converter import McoreToHFWeightConverter
from awex.converter.sglang_converter import SGlangToHFWeightConverter
from awex.converter.vllm_converter import VLLMToHFWeightConverter
from awex.converter.weights_converter import direct_moe_transfer_enabled
from awex.models.ascend.glm_moe_dsa import (
    GLMMoeDSAVLLMConverter,
    _build_mcore_converter,
)
from awex.models.ascend.qwen3_5 import (
    McoreToHFWeightConverterQwen3VL,
    VLLMToHFWeightConverterQwen3VL,
)
from awex.models.ascend.qwen3_vl import (
    VLLMToHFWeightConverterQwen3VL as Qwen3VLConverter,
)


def _converters(
    family="generic",
    num_experts=4,
    expert_tp=1,
    quantization=None,
    infer_tp=1,
    infer_ep=2,
    hidden_size=4,
    intermediate_size=3,
):
    config = SimpleNamespace(
        hidden_size=hidden_size,
        moe_intermediate_size=intermediate_size,
        num_attention_heads=2,
        num_key_value_heads=2,
        quantization_config=quantization,
    )
    config.n_routed_experts = num_experts
    if family != "glm":
        config.num_experts = num_experts
    sender_class = McoreToHFWeightConverter
    receiver_class = VLLMToHFWeightConverter
    sender_config = receiver_config = config
    if family == "qwen":
        sender_class = McoreToHFWeightConverterQwen3VL
        receiver_class = VLLMToHFWeightConverterQwen3VL
        sender_config = receiver_config = SimpleNamespace(
            text_config=config, vision_config=None
        )
    elif family == "glm":
        sender_class = _build_mcore_converter()
        receiver_class = GLMMoeDSAVLLMConverter
    rank = SimpleNamespace(
        ep_size=4, ep_rank=2, ep_tp_size=expert_tp, tp_size=1, tp_rank=0
    )
    infer_config = InferenceConfig(
        tp_size=infer_tp, ep_size=infer_ep, comm_backend="hccl"
    )
    sender = sender_class(
        sender_config,
        rank,
        {
            "device_backend": "npu",
            "engine_name": "vllm",
            "infer_atten_tp_size": infer_tp,
            "infer_engine_config": infer_config,
        },
        SimpleNamespace(),
    )
    receiver = receiver_class(
        receiver_config,
        infer_config,
        SimpleNamespace(tp_rank=0, ep_rank=infer_ep - 1, ep_tp_size=expert_tp),
    )
    return sender, receiver


@pytest.mark.parametrize("family", ["generic", "qwen", "glm"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "linear,native,shape",
    [
        ("linear_fc1", "w13_weight", (6, 4)),
        ("linear_fc2", "w2_weight", (4, 3)),
        ("linear_fc1", "w13_weight", (6, 6)),
        ("linear_fc2", "w2_weight", (4, 4)),
    ],
)
def test_moe_ep_resharding_aliases_runtime_weights(
    family, dtype, linear, native, shape
):
    """Native expert views deliver EP4 experts into EP2's original storage."""
    hidden_size = shape[1] if linear == "linear_fc1" else shape[0]
    intermediate_size = shape[0] // 2 if linear == "linear_fc1" else shape[1]
    sender, receiver = _converters(
        family, hidden_size=hidden_size, intermediate_size=intermediate_size
    )
    source = torch.arange(4 * shape[0] * shape[1], dtype=torch.float32).to(dtype)
    source = source.reshape(4, *shape)
    runtime = torch.zeros(2, shape[1], shape[0], dtype=dtype)
    targets = dict(
        receiver._convert_expert_moe_param(f"mlp.experts.{native}", runtime, "0")
    )

    for local_expert, global_expert in enumerate((2, 3)):
        sender.rank_info.ep_rank = global_expert
        payloads = sender._convert_mlp_param(
            f"mlp.experts.{linear}.weight0", source[global_expert], "0"
        )
        for name, payload in payloads:
            target = targets[name]
            assert payload.is_contiguous()
            assert target.is_contiguous()
            assert target.data_ptr() == runtime[local_expert].data_ptr()
            target.copy_(payload)

    torch.testing.assert_close(runtime, source[2:].transpose(1, 2), rtol=0, atol=0)


@pytest.mark.parametrize("use_batch", [None, "0", "1"])
def test_direct_moe_ignores_batch_transport_selection(monkeypatch, use_batch):
    """Supported expert layouts are native with either transport or its default."""
    if use_batch is None:
        monkeypatch.delenv("AWEX_USE_BATCH_SEND_RECV", raising=False)
    else:
        monkeypatch.setenv("AWEX_USE_BATCH_SEND_RECV", use_batch)
    sender, receiver = _converters()
    assert sender._direct_moe and receiver._direct_moe


def test_direct_moe_does_not_change_dense_shared_experts_or_sglang():
    """Only the vLLM routed-expert wire layout changes."""
    dense_sender, dense_receiver = _converters(num_experts=0)
    assert not dense_sender._direct_moe and not dense_receiver._direct_moe
    sender, receiver = _converters()
    assert (
        len(
            sender._convert_linear(
                "mlp.shared_experts.linear_fc1.weight", torch.zeros(6, 4)
            )
        )
        == 2
    )
    assert (
        len(
            receiver._convert_expert_moe_param(
                "mlp.shared_experts.gate_up_proj.weight", torch.zeros(6, 4), "0"
            )
        )
        == 2
    )
    sglang = SGlangToHFWeightConverter(
        receiver.model_config, receiver.infer_engine_config, receiver.rank_info
    )
    assert not sglang._direct_moe
    converted = sglang._convert_expert_moe_param(
        "mlp.experts.w13_weight", torch.zeros(2, 4, 6), "0"
    )
    assert len(converted) == 4 and all(
        "transposed" not in name for name, _ in converted
    )


def test_qwen3_vl_routed_experts_use_native_storage():
    _, receiver = _converters()
    converter = Qwen3VLConverter(
        SimpleNamespace(text_config=receiver.model_config),
        receiver.infer_engine_config,
        receiver.rank_info,
    )
    runtime = torch.zeros(2, 4, 6, dtype=torch.bfloat16)
    converted = converter.convert_param(
        "language_model.model.layers.0.mlp.experts.routed_experts.w13_weight",
        runtime,
    )
    assert [name for name, _ in converted] == [
        f"model.language_model.layers.0.mlp.experts.{i}.gate_up_proj_transposed.weight"
        for i in (2, 3)
    ]
    for i, (_, tensor) in enumerate(converted):
        assert tensor.shape == (4, 6)
        assert tensor.data_ptr() == runtime[i].data_ptr()


def test_direct_moe_is_backend_gated_and_rejects_expert_tp():
    """Unsupported backends stay unchanged; expert TP must fail explicitly."""
    rank = SimpleNamespace(ep_tp_size=2)
    config = SimpleNamespace(num_experts=4)
    assert not direct_moe_transfer_enabled(config, "cuda", "vllm", rank)
    assert not direct_moe_transfer_enabled(config, "npu", "sglang", rank)
    with pytest.raises(ValueError, match="expert TP=1"):
        _converters(expert_tp=2)


@pytest.mark.parametrize("family", ["generic", "qwen", "glm"])
def test_direct_moe_tp1_uses_the_same_native_expert_layout(family):
    """EP=1 dispatch must also reach the direct converter, not HF splitting."""
    _, receiver = _converters(family, infer_ep=1)
    runtime = torch.zeros(4, 4, 6, dtype=torch.bfloat16)
    prefix = "model.language_model" if family == "qwen" else "model"
    converted = receiver.convert_param(
        f"{prefix}.layers.0.mlp.experts.w13_weight", runtime
    )
    assert [name for name, _ in converted] == [
        f"{prefix}.layers.0.mlp.experts.{i}.gate_up_proj_transposed.weight"
        for i in range(4)
    ]
    assert all(
        t.data_ptr() == runtime[i].data_ptr() for i, (_, t) in enumerate(converted)
    )


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((2, 5, 6), torch.bfloat16),
        ((2, 4, 6), torch.float32),
        ((4, 6), torch.bfloat16),
        ((1, 4, 6), torch.bfloat16),
    ],
)
def test_direct_moe_rejects_padding_or_unsupported_dtype(shape, dtype):
    _, receiver = _converters()
    with pytest.raises(ValueError, match="unpadded contiguous FP16/BF16"):
        receiver._convert_expert_moe_param(
            "mlp.experts.w13_weight", torch.zeros(shape, dtype=dtype), "0"
        )


def test_direct_moe_rejects_noncanonical_sender_and_quantization():
    sender, _ = _converters()
    with pytest.raises(ValueError, match="canonical unsharded"):
        sender._convert_linear(
            "mlp.experts.linear_fc1.weight0", torch.zeros(4, 6, dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="unquantized"):
        _converters(quantization={"quant_method": "fp8"})


@pytest.mark.parametrize("family", ["generic", "qwen", "glm"])
def test_non_ep_tp2_uses_legacy_layout_on_both_sides(family):
    """Actual inference TP/EP must override misleading expert-TP metadata."""
    sender, receiver = _converters(
        family, infer_tp=2, infer_ep=1, hidden_size=6, intermediate_size=4
    )
    assert not sender._direct_moe and not receiver._direct_moe
    source = torch.arange(48, dtype=torch.float32).to(torch.bfloat16).reshape(8, 6)
    payloads = sender._convert_mlp_param("mlp.experts.linear_fc1.weight0", source, "0")
    assert len(payloads) == 2
    assert all("transposed" not in name for name, _ in payloads)
    runtime = torch.arange(96, dtype=torch.float32).to(torch.bfloat16).reshape(4, 6, 4)
    prefix = "model.language_model" if family == "qwen" else "model"
    received = receiver.convert_param(
        f"{prefix}.layers.0.mlp.experts.w13_weight", runtime
    )
    assert len(received) == 8
    assert all(t.shape == (2, 6) and not t.is_contiguous() for _, t in received)
    assert all("transposed" not in name for name, _ in received)


@pytest.mark.parametrize("tp,ep,enabled", [(2, 1, False), (2, 4, True)])
def test_direct_mode_accepts_serialized_inference_config(tp, ep, enabled):
    assert (
        direct_moe_transfer_enabled(
            SimpleNamespace(num_experts=4),
            "npu",
            "vllm",
            SimpleNamespace(ep_tp_size=1),
            {"tp_size": tp, "ep_size": ep},
        )
        is enabled
    )


def test_direct_mode_requires_shared_parallel_config():
    rank = SimpleNamespace(ep_tp_size=1)
    config = SimpleNamespace(num_experts=4)
    with pytest.raises(ValueError, match="inference TP/EP config"):
        direct_moe_transfer_enabled(config, "npu", "vllm", rank)
