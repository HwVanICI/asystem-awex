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

import torch

from awex import logging

logger = logging.getLogger(__name__)


def direct_moe_transfer_enabled(
    model_config, device_backend, engine_name, rank_info, infer_engine_config=None
) -> bool:
    """Select native Ascend expert views independently of the P2P transport."""
    if (
        device_backend != "npu"
        or engine_name != "vllm"
        or not (
            getattr(model_config, "num_experts", None)
            or getattr(model_config, "n_routed_experts", 0)
        )
    ):
        return False
    if isinstance(infer_engine_config, dict):
        tp_size = infer_engine_config.get("tp_size")
        ep_size = infer_engine_config.get("ep_size")
    else:
        tp_size = getattr(infer_engine_config, "tp_size", None)
        ep_size = getattr(infer_engine_config, "ep_size", None)
    if tp_size is None or ep_size is None:
        raise ValueError("Direct NPU MoE transfer requires inference TP/EP config")
    # vLLM's non-EP experts are TP-sharded even when rank metadata reports
    # expert TP=1. Both converters see this same inference configuration.
    if ep_size == 1 and tp_size > 1:
        return False
    if rank_info.ep_tp_size != 1:
        raise ValueError("Direct NPU MoE transfer requires expert TP=1")
    if getattr(model_config, "quantization_config", None):
        raise ValueError("Direct NPU MoE transfer requires unquantized weights")
    return True


def convert_native_moe_param(
    name: str,
    parameter: torch.Tensor,
    model_config,
    ep_rank: int,
    ep_size: int,
):
    """Expose native Ascend expert views after its post-load transpose.

    This is a backend layout contract, not orientation detection by shape:
    square w13 matrices still contain transposed weights.
    """
    if "shared_experts" in name:
        return None
    hidden = model_config.hidden_size
    intermediate = model_config.moe_intermediate_size
    if name.endswith(".w13_weight"):
        target, shape = "gate_up_proj_transposed.weight", (hidden, 2 * intermediate)
    elif name.endswith(".w2_weight"):
        target, shape = "down_proj_transposed.weight", (intermediate, hidden)
    else:
        return None
    num_experts = (
        getattr(model_config, "num_experts", None) or model_config.n_routed_experts
    )
    shape = (num_experts // ep_size, *shape)
    if (
        num_experts % ep_size != 0
        or parameter.shape != shape
        or not parameter.is_contiguous()
        or parameter.dtype not in (torch.bfloat16, torch.float16)
    ):
        raise ValueError(
            f"Direct NPU MoE transfer requires unpadded contiguous FP16/BF16 experts: "
            f"{name}, expected {shape}, "
            f"got {tuple(parameter.shape)}, {parameter.dtype}"
        )
    if parameter.device.type == "npu":
        import torch_npu

        npu_format = torch_npu.get_npu_format(parameter)
        if npu_format not in (0, 2):
            raise ValueError(
                f"Direct NPU MoE transfer requires ND weights (NZ disabled): {name}, format={npu_format}"
            )
    prefix = name.rsplit(".", 1)[0]
    return [
        (f"{prefix}.{ep_rank * parameter.shape[0] + i}.{target}", tensor)
        for i, tensor in enumerate(parameter.unbind(0))
    ]


def normalize_scale_inv_name(name: str) -> tuple[str, bool]:
    suffix = "_scale_inv"
    if name.endswith(suffix):
        return name[: -len(suffix)], True
    return name, False


def append_scale_inv(name: str, has_scale_inv: bool) -> str:
    if has_scale_inv:
        return f"{name}_scale_inv"
    return name


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def per_block_cast_to_fp8(x: torch.Tensor, scale_ue8m0: bool):
    assert x.dim() == 2
    m, n = x.shape
    x_padded = torch.zeros(
        (ceil_div(m, 128) * 128, ceil_div(n, 128) * 128),
        dtype=x.dtype,
        device=x.device,
    )
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, 128, x_padded.size(1) // 128, 128)
    x_scale = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4) / 448.0
    if scale_ue8m0:
        x_scale = (
            x_scale.maximum(torch.tensor(1e-10, device=x.device)).log2().ceil().exp2()
        )
    x_scaled = (x_view / x_scale).to(torch.float8_e4m3fn)
    return (
        x_scaled.view_as(x_padded)[:m, :n].contiguous(),
        x_scale.view(x_view.size(0), x_view.size(2)),
    )
