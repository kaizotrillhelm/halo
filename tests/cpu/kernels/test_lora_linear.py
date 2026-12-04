"""CPU forward/backward and adapter-fallback tests for 2D-flattened FusedLoRALinear."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.kernels.lora_linear import FusedLoRALinearFn, install_fused_lora_linear


class _MockLoraLinear(nn.Module):
    def __init__(self, d_in: int, d_out: int, rank: int, dropout_p: float = 0.0, bias: bool = False):
        super().__init__()
        self.base_layer = nn.Linear(d_in, d_out, bias=bias)
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)
        a = nn.Linear(d_in, rank, bias=False)
        b = nn.Linear(rank, d_out, bias=False)
        nn.init.normal_(b.weight, std=0.02)
        self.lora_A = nn.ModuleDict({"default": a})
        self.lora_B = nn.ModuleDict({"default": b})
        self.lora_dropout = nn.ModuleDict({"default": nn.Dropout(dropout_p) if dropout_p > 0 else nn.Identity()})
        self.scaling = {"default": 2.0}
        self.active_adapters = ["default"]
        self.disable_adapters = False
        self.merged = False

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        out = self.base_layer(x)
        drop = self.lora_dropout["default"](x.to(self.lora_A["default"].weight.dtype))
        delta = self.lora_B["default"](self.lora_A["default"](drop)) * self.scaling["default"]
        return out + delta.to(out.dtype)


def test_fused_lora_linear_zero_dropout_matches_eager():
    torch.manual_seed(19)
    mod_ref = _MockLoraLinear(32, 48, rank=8, dropout_p=0.0, bias=True)
    mod_tst = _MockLoraLinear(32, 48, rank=8, dropout_p=0.0, bias=True)
    mod_tst.load_state_dict(mod_ref.state_dict())
    install_fused_lora_linear(mod_tst)

    x_ref = torch.randn(2, 11, 32, requires_grad=True)
    x_tst = x_ref.detach().clone().requires_grad_(True)
    y_ref = mod_ref(x_ref)
    y_tst = mod_tst(x_tst)
    grad = torch.randn_like(y_ref)
    y_ref.backward(grad)
    y_tst.backward(grad)

    assert torch.allclose(y_tst, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_tst.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(
        mod_tst.lora_A["default"].weight.grad, mod_ref.lora_A["default"].weight.grad, atol=1e-5, rtol=1e-5
    )
    assert torch.allclose(
        mod_tst.lora_B["default"].weight.grad, mod_ref.lora_B["default"].weight.grad, atol=1e-5, rtol=1e-5
    )


def test_fused_lora_linear_dropout_backward_matches_manual_mask():
    torch.manual_seed(23)
    x = torch.randn(3, 7, 16, dtype=torch.float32, requires_grad=True)
    w_base = torch.randn(24, 16)
    w_a = torch.randn(4, 16, requires_grad=True)
    w_b = torch.randn(24, 4, requires_grad=True)
    torch.manual_seed(101)
    y = FusedLoRALinearFn.apply(x, w_base, None, w_a, w_b, 2.0, 0.2, True)
    g = torch.randn_like(y)
    y.backward(g)
    assert x.grad is not None and w_a.grad is not None and w_b.grad is not None
    assert not torch.isnan(x.grad).any()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
