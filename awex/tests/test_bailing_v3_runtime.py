# SPDX-License-Identifier: Apache-2.0
import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch


@pytest.fixture
def refresh(monkeypatch):
    helper = Path(__file__).parents[1] / "models/bailing_v3_runtime.py"
    spec = importlib.util.spec_from_file_location("bailing_runtime_test", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Execute the installed vLLM split function with the unquantized getter.
    path = Path(
        "/vllm-workspace/vllm/vllm/model_executor/layers/attention/mla_attention.py"
    )
    tree = ast.parse(path.read_text())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "split_kv_b_proj"
    )
    ns = {
        "torch": torch,
        "nn": torch.nn,
        "get_and_maybe_dequant_weights": lambda layer, out_dtype: layer.weight.to(
            out_dtype
        ),
    }
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    fake = types.ModuleType("vllm.model_executor.layers.attention.mla_attention")
    fake.split_kv_b_proj = ns["split_kv_b_proj"]
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    return module.refresh_bailing_v3_mla


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("ascend", [False, True])
def test_repeated_updates_refresh_projections_and_keep_storage(
    refresh, tp, shared, ascend
):
    h, latent, kd, vd = 32 // tp, 8, 4, 6
    inner = torch.nn.Module()
    inner.num_heads, inner.kv_lora_rank = h, latent
    inner.qk_nope_head_dim, inner.v_head_dim = kd, vd
    inner.kv_b_proj = torch.nn.Linear(latent, h * (kd + vd), bias=False)
    initial = inner.kv_b_proj.weight.detach().view(h, kd + vd, latent)
    k, v = initial[:, :kd], initial[:, kd:].transpose(1, 2)
    inner.W_UK_T = torch.nn.Parameter(k if shared else k.clone(), requires_grad=False)
    inner.W_UV = torch.nn.Parameter(v if shared else v.clone(), requires_grad=False)
    if ascend:
        # Match the backend's independent contiguous copies made at load time.
        impl_type = type("AscendMLAImpl", (), {})
        inner.impl = impl_type()
        inner.impl.W_UK_T = k.clone().contiguous()
        inner.impl.W_UV = v.clone().contiguous()
        inner.impl._prolog_v3_weights = {"key": k.clone()}

        def refresh_prolog():
            inner.impl._prolog_v3_weights["key"].copy_(inner.impl.W_UK_T)

        inner.impl._refresh_prolog_v3_weights = refresh_prolog
        backend_pointers = (
            inner.impl.W_UV.data_ptr(),
            inner.impl.W_UK_T.data_ptr(),
            inner.impl._prolog_v3_weights["key"].data_ptr(),
        )
    model = torch.nn.Module()
    model.config = types.SimpleNamespace(model_type="bailing_moe_v3_vl")
    model.mla_attn = torch.nn.Module()
    model.mla_attn.mla_attn = inner
    model.g_proj = torch.nn.Linear(8, 8)
    gate = model.g_proj.weight.detach().clone()
    pointers = (inner.W_UV.data_ptr(), inner.W_UK_T.data_ptr())
    for step in range(3):
        with torch.no_grad():
            inner.kv_b_proj.weight.copy_(
                torch.arange(h * (kd + vd) * latent).reshape(-1, latent) + step * 1000
            )
        assert refresh(model) == 1
        expected = inner.kv_b_proj.weight.view(h, kd + vd, latent)
        torch.testing.assert_close(inner.W_UK_T, expected[:, :kd])
        torch.testing.assert_close(inner.W_UV, expected[:, kd:].transpose(1, 2))
        assert pointers == (inner.W_UV.data_ptr(), inner.W_UK_T.data_ptr())
        torch.testing.assert_close(model.g_proj.weight, gate)
        if ascend:
            torch.testing.assert_close(inner.impl.W_UK_T, expected[:, :kd])
            torch.testing.assert_close(
                inner.impl.W_UV, expected[:, kd:].transpose(1, 2)
            )
            torch.testing.assert_close(
                inner.impl._prolog_v3_weights["key"], expected[:, :kd]
            )
            assert backend_pointers == (
                inner.impl.W_UV.data_ptr(),
                inner.impl.W_UK_T.data_ptr(),
                inner.impl._prolog_v3_weights["key"].data_ptr(),
            )


def test_other_models_unchanged(refresh):
    assert refresh(torch.nn.Linear(2, 2)) == 0


def test_dcp_replicas_rejected(refresh):
    model = torch.nn.Module()
    model.config = types.SimpleNamespace(model_type="bailing_moe_v3_vl")
    model.mla_attn = torch.nn.Module()
    model.mla_attn.mla_attn = torch.nn.Module()
    model.mla_attn.mla_attn.W_UV_dcp = torch.empty(1)
    with pytest.raises(NotImplementedError, match="DCP"):
        refresh(model)
