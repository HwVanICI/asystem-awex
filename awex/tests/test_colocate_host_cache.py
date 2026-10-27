from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from awex.reader import nccl_reader
from awex.reader.nccl_reader import NCCLWorkerWeightsReader


@pytest.mark.parametrize("device_type", ["npu", "cuda"])
def test_colocate_update_releases_idle_npu_host_cache(monkeypatch, device_type):
    """Clear idle CaMem backup cache only after IPC weights have been consumed."""
    reader = object.__new__(NCCLWorkerWeightsReader)
    reader.enable_colocate_mode = True
    reader.collect_training_weights = Mock()
    reader.transfer_rank = reader.rank_coordinate = 0
    reader.infer_world_size = 1
    reader.train_to_infer_device_mapping = {0: 0}
    reader.infer_to_train_device_mapping = {0: 0}
    reader.send_transfer_plan = reader.transfer_plan = SimpleNamespace(operations={})
    reader.send_ranks_sample = []
    reader.weights_update_group = object()
    reader.already_initialized = True
    reader.destroy_pg_after_update = False
    reader.deserialized_weights = {}
    reader.parameters = {}
    reader._history_update_weights_time = {}
    reader.colocate_transport = SimpleNamespace(update_weights_in_colocate_mode=Mock())
    events = []
    reader.meta_server_client = SimpleNamespace(
        put_object=Mock(),
        get_object_then_delete=lambda _: events.append("ipc_finished"),
    )
    host_cache = Mock(side_effect=lambda: events.append("host_cache_cleared"))
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            empty_cache=Mock(), memory=SimpleNamespace(host_empty_cache=host_cache)
        ),
        raising=False,
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    monkeypatch.setattr(nccl_reader.device_util, "get_device_type", lambda: device_type)
    monkeypatch.setattr(nccl_reader.device_util, "current_device", lambda: 0)
    monkeypatch.setattr(nccl_reader.dist, "barrier", Mock())
    monkeypatch.setattr(nccl_reader, "get_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr(nccl_reader, "print_current_gpu_status", Mock())
    monkeypatch.setattr(nccl_reader, "compute_statistics", Mock())

    reader._update_weights_in_colocate_mode(step_id=0)

    assert reader.deserialized_weights is None
    if device_type == "npu":
        assert events == ["ipc_finished", "host_cache_cleared"]
    else:
        assert events == ["ipc_finished"]
