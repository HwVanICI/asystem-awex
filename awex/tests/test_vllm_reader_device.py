# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch

from awex.reader.nccl_reader import NCCLWorkerWeightsReader
from awex.util import device as device_util


def reader(scheduler, engine="vllm"):
    result = object.__new__(NCCLWorkerWeightsReader)
    result.scheduler = scheduler
    result.engine_name = engine
    result.transfer_rank = 0
    result.comm_backend = "hccl"
    return result


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
@pytest.mark.parametrize("tp,dp", [(8, 1), (4, 2), (2, 4)])
def test_vllm_dp_workers_keep_unique_assigned_devices(device_type, tp, dp):
    selected = []
    for d in range(dp):
        for t in range(tp):
            assigned = d * tp + t
            worker = NS(
                device=torch.device(f"{device_type}:{assigned}"),
                gpu_id=t,
                local_rank=t,
            )
            selected.append(reader(worker)._get_device_id())
    assert selected == list(range(tp * dp))


def test_device_zero_not_replaced_by_local_rank():
    worker = NS(device=torch.device("cuda:0"), gpu_id=7, local_rank=7)
    assert reader(worker)._get_device_id() == 0


def test_per_process_visibility_uses_device_ordinal_not_global_rank():
    worker = NS(device=torch.device("cuda:0"), gpu_id=7, local_rank=7)
    assert reader(worker)._get_device_id() == 0


def test_model_runner_device_fallback():
    worker = NS(local_rank=0, model_runner=NS(device=torch.device("cuda:4")))
    assert reader(worker)._get_device_id() == 4


def test_older_vllm_worker_keeps_current_device(monkeypatch):
    monkeypatch.setattr(device_util, "current_device", lambda: 6)
    assert reader(NS(gpu_id=2, local_rank=2))._get_device_id() == 6


@pytest.mark.parametrize(
    "attrs,expected",
    [
        ({"gpu_id": 0, "local_rank": 3}, 0),
        ({"gpu_id": 2, "local_rank": 3}, 2),
        ({"local_rank": 3}, 3),
        ({}, 5),
    ],
)
def test_other_engine_device_selection(monkeypatch, attrs, expected):
    monkeypatch.setenv("LOCAL_RANK", "5")
    assert reader(NS(**attrs), "sglang")._get_device_id() == expected


def test_set_device_and_barrier_use_vllm_assigned_npu(monkeypatch):
    state = {"device": 4}
    monkeypatch.setattr(device_util, "get_device_type", lambda: "npu")
    monkeypatch.setattr(device_util, "device_count", lambda: 8)
    monkeypatch.setattr(device_util, "current_device", lambda: state["device"])
    monkeypatch.setattr(device_util, "set_device", lambda i: state.update(device=i))
    # Exercise selection and ready-tensor setup without allocating on an NPU.
    monkeypatch.setattr(device_util, "get_torch_device", lambda: torch.device("cpu"))
    r = reader(NS(device=torch.device("npu:4"), gpu_id=0, local_rank=0))
    r._set_device()
    assert state["device"] == r.barrier_device == 4
    assert r.backend == "hccl"
    assert r.ready_tensor.item() == 1
