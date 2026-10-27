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

"""Explicit reader ranks and separate namespaces for TP-dependent layouts."""

import copy


def layout_name(tp_size, name):
    # These tensors concatenate independently sharded components inside each
    # TP rank. Native and canonical expert tensors already have distinct names.
    packed = (
        ".qkv.weight",
        ".qkv.bias",
        ".qkv_proj.weight",
        ".qkv_proj.bias",
        ".query_key_value.weight",
        ".query_key_value.bias",
        ".query_key_value_proj.weight",
        ".query_key_value_proj.bias",
        ".linear_attn.in_proj_qkvz.weight",
        ".linear_attn.in_proj_ba.weight",
        ".linear_attn.conv1d.weight",
    )
    return f"tp{tp_size}/{name}" if name.endswith(packed) else name


def namespace_metadata(parameters, tp_size, rank_offset=0, world_size=None):
    parameters = copy.deepcopy(parameters)
    for parameter in parameters:
        parameter.name = layout_name(tp_size, parameter.name)
        for shard in parameter.shards:
            shard.name = parameter.name
            shard.global_rank += rank_offset
            if world_size is not None:
                shard.world_size = world_size
    return parameters


def merge_reader_layouts(entries, reader_world_sizes):
    """Merge actual instance replicas, not an assumed homogeneous template."""
    actual_sizes = [metadata[0].shards[0].world_size for _, metadata in entries]
    if reader_world_sizes != actual_sizes:
        raise ValueError(
            f"Expected reader_world_sizes matching {actual_sizes}, got {reader_world_sizes}"
        )
    parameters = {}
    layouts = {}
    offset = 0
    world_size = sum(reader_world_sizes)
    for (conf, metadata), size in zip(entries, reader_world_sizes):
        tp = conf["infer_atten_tp_size"]
        layouts.setdefault((tp, conf.get("direct_moe_transfer", False)), conf)
        for parameter in namespace_metadata(metadata, tp, offset, world_size):
            if parameter.name in parameters:
                parameters[parameter.name].shards.extend(parameter.shards)
                parameters[parameter.name].replicas.extend(parameter.replicas)
            else:
                parameters[parameter.name] = parameter
        offset += size
    return list(parameters.values()), list(layouts.values())


class LayoutWeightConverter:
    def __init__(self, converters, expert_converters=()):
        self.converters = converters
        self.expert_converters = expert_converters

    def convert_param(self, name, parameter, **kwargs):
        if self.expert_converters and ".experts." in name and ".weight" in name:
            for converter in self.expert_converters:
                yield from converter.convert_param(name, parameter, **kwargs)
            return
        converters = iter(self.converters.items())
        first_tp, first = next(converters)
        converted = list(first.convert_param(name, parameter, **kwargs))
        for converted_name, tensor in converted:
            yield layout_name(first_tp, converted_name), tensor
        if any(layout_name(first_tp, n) != n for n, _ in converted):
            for tp, converter in converters:
                for converted_name, tensor in converter.convert_param(
                    name, parameter, **kwargs
                ):
                    if layout_name(tp, converted_name) != converted_name:
                        yield layout_name(tp, converted_name), tensor
