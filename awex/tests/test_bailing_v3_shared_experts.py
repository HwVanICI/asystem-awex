# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from awex.meta.meta_resolver import ParamMetaResolver
from awex.models.bailing_v3 import (
    BailingV3ShardingStrategy,
    BailingV3VLShardingStrategy,
)
from awex.models.ling import BailingMoeShardingStrategy


def strategy(cls, engine, rank):
    return cls(
        engine_name=engine,
        enable_dp_attention=False,
        enable_dp_lm_head=False,
        moe_dense_tp_size=rank.tp_size,
        tp_size=rank.tp_size,
        ep_size=rank.ep_size,
        ep_tp_size=1,
        rank_info=rank,
    )


class Resolver(ParamMetaResolver):
    def __init__(self, cls, rows):
        self.cls, self.rows = cls, rows

    def get_model_arch_name(self):
        return "Bailing"

    def get_parameters_meta(self):
        return self._build_params_meta()

    def _get_params_raw_meta(self):
        return self.rows

    def _get_sharding_info(self, name, rank_info, param_meta):
        return strategy(self.cls, "vllm", rank_info).get_sharding_strategy(name)


@pytest.mark.parametrize(
    "cls", [BailingV3ShardingStrategy, BailingV3VLShardingStrategy]
)
@pytest.mark.parametrize(
    "tp,dp,ep", [(4, 2, 8), (8, 1, 8), (8, 1, 1), (4, 1, 4), (1, 1, 1)]
)
@pytest.mark.parametrize(
    "projection,axis", [("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)]
)
def test_shared_expert_metadata_preserves_shape_and_dp_replicas(
    cls, tp, dp, ep, projection, axis
):
    name = f"model.layers.2.mlp.shared_experts.{projection}.weight"
    full_shape = (768, 2560) if axis == 0 else (2560, 768)
    local_shape = list(full_shape)
    local_shape[axis] //= tp
    rows = []
    for d in range(dp):
        for t in range(tp):
            rank = NS(
                tp_size=tp,
                tp_rank=t,
                dp_size=dp,
                dp_rank=d,
                ep_size=ep,
                ep_rank=(d * tp + t) % ep,
                ep_tp_rank=0,
                attn_tp_rank=t,
                pp_rank=0,
                global_rank=d * tp + t,
                engine_rank=0,
                world_size=tp * dp,
            )
            rows.append(
                {
                    "rank_info": rank,
                    "params_meta": [
                        {
                            "name": name,
                            "shape": tuple(local_shape),
                            "numel": local_shape[0] * local_shape[1],
                            "dtype": "bfloat16",
                        }
                    ],
                }
            )
    (meta,) = Resolver(cls, rows).get_parameters_meta()
    assert meta.global_shape == full_shape
    assert meta.global_numel == 1966080
    assert len(meta.replicas) == dp
    for replica in meta.replicas:
        assert len(replica.shards) == tp
        assert len({s.global_rank // tp for s in replica.shards}) == 1
        assert [s.global_offset[axis] for s in replica.shards] == [
            t * local_shape[axis] for t in range(tp)
        ]


@pytest.mark.parametrize(
    "cls", [BailingV3ShardingStrategy, BailingV3VLShardingStrategy]
)
@pytest.mark.parametrize("engine", ["vllm", "mcore", "sglang"])
@pytest.mark.parametrize("tp,dp,ep", [(4, 2, 8), (8, 1, 8), (8, 1, 1)])
def test_routed_experts_and_other_backends_unchanged(cls, engine, tp, dp, ep):
    rank = NS(tp_size=tp, tp_rank=0, dp_size=dp, ep_size=ep)
    actual = strategy(cls, engine, rank)
    previous = strategy(BailingMoeShardingStrategy, engine, rank)
    names = [
        "model.layers.2.mlp.experts.0.gate_proj.weight",
        "model.layers.2.mlp.experts.0.down_proj.weight",
    ]
    if engine != "vllm":
        names += [
            "model.layers.2.mlp.shared_experts.gate_proj.weight",
            "model.layers.2.mlp.shared_experts.down_proj.weight",
        ]
    for name in names:
        assert actual.get_sharding_strategy(name) == previous.get_sharding_strategy(
            name
        )
