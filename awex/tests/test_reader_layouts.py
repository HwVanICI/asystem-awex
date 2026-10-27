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


import pytest
import torch

from awex.meta.reader_layouts import (
    LayoutWeightConverter,
    layout_name,
    merge_reader_layouts,
    namespace_metadata,
)
from awex.meta.weight_meta import (
    ParameterMeta,
    ParameterReplicaMeta,
    ParameterShardMeta,
)
from awex.sharding.param_sharding import ShardingType
from awex.transfer.nccl_stream_batch import NcclColocateStreamBatchTransport
from awex.transfer.transfer_plan import TransferPlanBuilder, slice_tensor

from .test_qwen3_5_gate_attn_converter import (
    _cfg,
    _make_hf_qkv,
    _make_mcore_weight,
    _run_converter,
    _vllm_expected,
)


def _metadata(name, tensor, tp, world):
    replicas = []
    for replica in range(world // tp):
        shards = []
        for rank, chunk in enumerate(tensor.chunk(tp)):
            shards.append(
                ParameterShardMeta(
                    tp_rank=rank,
                    attn_tp_rank=rank,
                    pp_rank=0,
                    ep_rank=0,
                    ep_tp_rank=0,
                    global_rank=replica * tp + rank,
                    world_size=world,
                    engine_rank=0,
                    name=name,
                    shape=tuple(chunk.shape),
                    numel=chunk.numel(),
                    dtype=chunk.dtype,
                    global_offset=(rank * chunk.shape[0], 0),
                    sharding_type=ShardingType.TP_SHARDING,
                    num_shards=tp,
                    sharding_dim=0,
                )
            )
        replicas.append(ParameterReplicaMeta(shards=shards))
    return [
        ParameterMeta(
            name=name,
            global_shape=tuple(tensor.shape),
            global_numel=tensor.numel(),
            dtype=tensor.dtype,
            replicas=replicas,
            shards=[s for r in replicas for s in r.shards],
        )
    ]


def test_mixed_tp_layouts_deliver_actual_qkv_values(monkeypatch):
    """TP4/TP2 fused arrays differ, including KV replication above two heads."""
    q, k, v = _make_hf_qkv(8, 2, 4, 4)
    name = "model.layers.0.self_attn.qkv_proj.weight"
    mcore = _make_mcore_weight(q, k, v, 8, 2, 4)
    cfg = _cfg(8, 2, 4, 4)
    expected = {tp: _vllm_expected(q, k, v, 8, 2, 4, tp) for tp in (4, 2)}
    converted = {tp: _run_converter(mcore, cfg, 4, tp, monkeypatch) for tp in (4, 2)}
    entries = [
        ({"infer_atten_tp_size": tp}, _metadata(name, expected[tp], tp, 4))
        for tp in (4, 2)
    ]
    readers, layouts = merge_reader_layouts(entries, [4, 4])
    training = [
        p
        for tp in (4, 2)
        for p in namespace_metadata(_metadata(name, converted[tp], 4, 8), tp)
    ]
    sources = {
        (rank, layout_name(tp, name)): converted[tp].chunk(4)[rank % 4]
        for rank in range(8)
        for tp in (4, 2)
    }
    destinations = {}
    for rank in range(8):
        tp = 4 if rank < 4 else 2
        destinations[rank, layout_name(tp, name)] = torch.full_like(
            expected[tp].chunk(tp)[rank % tp], float("nan")
        )
    builder = TransferPlanBuilder(8, 8)
    for operation in builder.build_weights_mapping_operations(readers, training):
        source = sources[operation.send_rank - 8, operation.send_shard_meta.name]
        destination = destinations[operation.recv_rank, operation.recv_shard_meta.name]
        slice_tensor(destination, operation, False).copy_(
            slice_tensor(source, operation, True)
        )
    for (rank, _), tensor in destinations.items():
        tp = 4 if rank < 4 else 2
        torch.testing.assert_close(
            tensor, expected[tp].chunk(tp)[rank % tp], rtol=0, atol=0
        )
    assert [layout["infer_atten_tp_size"] for layout in layouts] == [4, 2]
    assert entries[1][1][0].shards[0].global_rank == 0


def test_common_weights_are_converted_and_staged_only_once():
    """Expert/embedding weights stay shared, including tied-lm-head aliases."""
    from types import SimpleNamespace

    calls = []
    tensor = torch.ones(2)

    def convert(name, parameter, **kwargs):
        calls.append(name)
        return [(name, parameter)]

    converter = LayoutWeightConverter(
        {tp: SimpleNamespace(convert_param=convert) for tp in (4, 2)}
    )
    name = "model.embed_tokens.weight"
    assert list(converter.convert_param(name, tensor)) == [(name, tensor)]
    assert calls == [name]
    entries = [
        ({"infer_atten_tp_size": tp}, _metadata(name, torch.ones(8, 2), tp, 4))
        for tp in (4, 2)
    ]
    parameters, _ = merge_reader_layouts(entries, [4, 4])
    assert [parameter.name for parameter in parameters] == [name]
    assert sorted(shard.global_rank for shard in parameters[0].shards) == list(range(8))


def test_packed_layouts_do_not_repeat_common_weights():
    from types import SimpleNamespace

    name = "model.layers.0.self_attn.qkv_proj.weight"
    shared = "model.embed_tokens.weight"
    tensor = torch.ones(2)
    converter = LayoutWeightConverter(
        {
            tp: SimpleNamespace(
                convert_param=lambda name, parameter, tp=tp: [
                    (name, parameter * tp),
                    (shared, parameter),
                ]
            )
            for tp in (4, 2)
        }
    )

    converted = list(converter.convert_param(name, tensor))

    assert [key for key, _ in converted] == [
        layout_name(4, name),
        shared,
        layout_name(2, name),
    ]
    for (_, value), scale in zip(converted, (4, 1, 2)):
        torch.testing.assert_close(value, tensor * scale, rtol=0, atol=0)


@pytest.mark.parametrize("world", [32, 160])
def test_recursive_partition_covers_each_peer_once(monkeypatch, world):
    """A 160-reader fleet must not skip peers when its size is not 2**N."""
    from awex.transfer import nccl_stream_batch

    monkeypatch.setattr(nccl_stream_batch.device_util, "synchronize", lambda: None)
    for rank in range(world):
        seen = []
        transport = object.__new__(NcclColocateStreamBatchTransport)
        transport._execute_ops_concurrent = (
            lambda ops, peers, seen=seen: seen.extend((ops, peer) for peer in peers)
            or 0
        )
        transport.execute_recursive_partition_stream_transfer(
            rank, world, "send", "recv", None, "test", 0
        )
        assert sorted(seen) == sorted(
            (op, peer)
            for op in ("send", "recv")
            for peer in range(world)
            if peer != rank
        )
