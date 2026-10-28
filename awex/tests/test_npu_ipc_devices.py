# Licensed to the Awex developers under one
# or more contributor license agreements. See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership. The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied. See the License for the
# specific language governing permissions and limitations
# under the License.

import pytest
import torch

from awex.util import device as device_util
from awex.util.tensor_util import ipc_serialize, npu_ipc_deserialize


def _fake_rebuild_npu_tensor(*args):
    return args


class _NpuHandle:
    def __init__(self, args):
        self.args = args

    def __reduce__(self):
        return _fake_rebuild_npu_tensor, self.args


@pytest.mark.parametrize("sender_device,receiver_device", [(0, 0), (0, 8), (8, 0)])
def test_npu_ipc_rebuild_uses_receiver_logical_device(
    monkeypatch, sender_device, receiver_device
):
    reductions = pytest.importorskip("torch_npu.multiprocessing.reductions")
    monkeypatch.setattr(_fake_rebuild_npu_tensor, "__module__", reductions.__name__)
    monkeypatch.setattr(_fake_rebuild_npu_tensor, "__qualname__", "rebuild_npu_tensor")
    monkeypatch.setattr(reductions, "rebuild_npu_tensor", _fake_rebuild_npu_tensor)
    monkeypatch.setattr(device_util, "current_device", lambda: receiver_device)
    args = (
        "Tensor",
        (2, 3),
        (3, 1),
        0,
        "Storage",
        torch.bfloat16,
        sender_device,
        b"handle",
        12,
        0,
        False,
        b"counter",
        0,
        b"event",
        False,
    )
    metadata, names = [{"shape": (2, 3)}], ["weight"]
    data = ipc_serialize(([_NpuHandle(args)], metadata, names))

    groups, actual_metadata, actual_names = npu_ipc_deserialize(data)

    assert groups[0] == (*args[:6], receiver_device, *args[7:])
    assert actual_metadata == metadata
    assert actual_names == names


def test_npu_ipc_deserialize_preserves_cpu_payload():
    tensor = torch.arange(4)
    data = ipc_serialize(([tensor], [{"size": 4}], ["weight"]))

    groups, metadata, names = npu_ipc_deserialize(data)

    torch.testing.assert_close(groups[0], tensor, rtol=0, atol=0)
    assert metadata == [{"size": 4}]
    assert names == ["weight"]
