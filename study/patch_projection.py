"""The native 3-D kernel covers exactly ONE flattened input patch. Apply its weights as a linear map."""

import torch, types
import torch.nn.functional as F


def project(self, hidden_states):
    w = self.proj.weight
    return F.linear(
        hidden_states.reshape(-1, w[0].numel()).to(w.dtype), w.flatten(1), self.proj.bias
    )


def install(net):
    layer = net.model.visual.patch_embed
    w = layer.proj
    assert tuple(w.kernel_size) == tuple(w.stride) == (2, 16, 16)
    assert w.groups == 1 and not any(w.padding) and w.dilation == (1, 1, 1)
    assert w.weight.shape[1:] == (3, 2, 16, 16)
    layer.forward = types.MethodType(project, layer)


def verify_ops():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        conv = torch.nn.Conv3d(
            3, 768, kernel_size=(2, 16, 16), stride=(2, 16, 16), bias=True, dtype=torch.float64
        )
        a = torch.randn(5, 3, 2, 16, 16, dtype=torch.float64, requires_grad=True)
        orig = conv(a).flatten(1)
        alt = project(types.SimpleNamespace(proj=conv), a.flatten(1))
        grad = torch.randn_like(orig)
        args = (a, conv.weight, conv.bias)
        g1 = torch.autograd.grad(orig, args, grad)
        g2 = torch.autograd.grad(alt, args, grad)
        errors = []
        for s, t in [(orig, alt), *zip(g1, g2)]:
            torch.testing.assert_close(s, t, atol=1.0e-9, rtol=1.0e-9)
            errors.append((s - t).abs().max().item())
        print("PATCH_VALUE_GRADIENT_OK", errors, flush=True)
