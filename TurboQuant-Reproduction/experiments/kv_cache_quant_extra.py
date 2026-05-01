"""
Additional KV-cache quantizers for the Sec. 7.6 comparison:
  - RaBitQExtKVCache : random rotation + per-coordinate sign + B-bit magnitude,
    decode = mag-on-unit-sphere * per-vector norm (Extended-RaBitQ style).
  - FreQuantKVCache  : random rotation + per-channel tail truncation + shared
    bucket width w = Delta / 2^B, decode = bucket-center inverse-projected.
  - INT4SymKVCache   : plain symmetric per-vector int4 (proxy for q4_0-style
    asymmetric scalar quantization, but executed inside the same hook so it is
    on equal footing with the others).

All three expose the same ``.quantize_dequantize(x: tensor [N, head_dim]) ->
tensor [N, head_dim]`` interface used by the patched DynamicCache.update hook.

Each class self-calibrates lazily on the FIRST forward call: the truncation
bounds / per-channel scales are estimated from that first batch of vectors,
then frozen.  This is the same convention the C++ reference uses.

The TurboQuant patcher in ``kv_cache_quant.py`` is reused via the new
``apply_factory_to_kv_cache(model, factory, ...)`` helper below.  Pass any
factory ``(head_dim, layer_idx, k_or_v) -> object_with_quantize_dequantize``.
"""

from __future__ import annotations

import math
from typing import Callable

import torch

from kv_cache_quant import _patch_dynamic_cache  # reuse existing hook


# ---------------------------------------------------------------------------
# RaBitQ-extended at B bits (per-vector normalized, rotated, sign + magnitude).
# ---------------------------------------------------------------------------
class RaBitQExtKVCache:
    def __init__(self, head_dim: int, B: int = 4, seed: int = 0,
                 device: torch.device | None = None) -> None:
        self.head_dim = head_dim
        self.B = B
        self.levels = 1 << B
        self.device = device or torch.device("cpu")
        # Random orthogonal rotation Q in R^{d x d}.
        g = torch.Generator(device="cpu").manual_seed(seed)
        A = torch.randn(head_dim, head_dim, generator=g, dtype=torch.float32)
        Q, _ = torch.linalg.qr(A)
        self.Q = Q.to(self.device)

    def move_to(self, device: torch.device) -> None:
        if device == self.device:
            return
        self.device = device
        self.Q = self.Q.to(device)

    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        flat = x.reshape(-1, orig_shape[-1]).to(torch.float32)
        # Rotate.
        rotated = flat @ self.Q
        # Per-vector L2 normalize, keep norm.
        norms = rotated.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        unit = rotated / norms
        # Per-coordinate quantize on [-1, 1] with B bits, midtread.
        max_abs = unit.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        unit_scaled = unit / max_abs                             # in [-1, 1]
        max_lvl = self.levels - 1
        # Symmetric mid-tread: round((x+1)/2 * max_lvl) - max_lvl/2 then dequant.
        q = torch.round((unit_scaled + 1.0) * 0.5 * max_lvl)
        q = q.clamp(0.0, max_lvl)
        unit_hat = (q / max_lvl) * 2.0 - 1.0
        unit_hat = unit_hat * max_abs
        # Re-renormalize so reconstruction sits on the unit sphere again, then
        # multiply back norm. Same recipe as ExRaBitQCpuReference::decode().
        unit_hat = unit_hat / unit_hat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        rotated_hat = unit_hat * norms
        flat_hat = rotated_hat @ self.Q.T
        return flat_hat.reshape(orig_shape).to(orig_dtype)


# ---------------------------------------------------------------------------
# FreQuant at B bits, s = head_dim (square random orthogonal projection so we
# can invert it for the dequantize-back-to-input-space path required by KV).
# ---------------------------------------------------------------------------
class FreQuantKVCache:
    def __init__(self, head_dim: int, B: int = 4, p_tau: float = 0.005,
                 seed: int = 0, device: torch.device | None = None) -> None:
        self.head_dim = head_dim
        self.B = B
        self.levels = 1 << B
        self.p_tau = p_tau
        self.device = device or torch.device("cpu")
        g = torch.Generator(device="cpu").manual_seed(seed)
        A = torch.randn(head_dim, head_dim, generator=g, dtype=torch.float32)
        Q, _ = torch.linalg.qr(A)                 # orthogonal so Q^T = Q^{-1}
        self.A = Q.to(self.device)
        self.fitted = False
        self.lb = torch.zeros(head_dim, device=self.device)
        self.ub = torch.zeros(head_dim, device=self.device)
        self.b_offset = torch.zeros(head_dim, device=self.device)
        self.w = torch.tensor(1.0, device=self.device)
        self.center_offset = 0.5 * float(self.levels)

    def move_to(self, device: torch.device) -> None:
        if device == self.device:
            return
        self.device = device
        self.A = self.A.to(device)
        self.lb = self.lb.to(device)
        self.ub = self.ub.to(device)
        self.b_offset = self.b_offset.to(device)
        self.w = self.w.to(device)

    def _fit(self, Z: torch.Tensor) -> None:
        # Z: [N, d] in projected space.
        ql = self.p_tau * 0.5
        qh = 1.0 - ql
        # torch.quantile on each column.
        lb = torch.quantile(Z, ql, dim=0)
        ub = torch.quantile(Z, qh, dim=0)
        Delta = float(torch.clamp((ub - lb).max(), min=1e-6).item())
        w = Delta / float(self.levels)
        self.lb = lb
        self.ub = ub
        self.w = torch.tensor(w, device=Z.device, dtype=Z.dtype)
        self.b_offset = -0.5 * (lb + ub)
        self.fitted = True

    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        flat = x.reshape(-1, orig_shape[-1]).to(torch.float32)
        # Step 1: project Z = X A^T (A is orthogonal here, doubles as rotation).
        Z = flat @ self.A.T
        # Step 2/3: lazy fit on first forward.
        if not self.fitted:
            self._fit(Z)
        # Step 4: bucketize.
        max_lvl = self.levels - 1
        v = (Z + self.b_offset) / self.w + self.center_offset
        q = torch.floor(v).clamp(0.0, float(max_lvl))
        # Decode: bucket center back in centered coordinates, then un-shift.
        Z_hat = (q + 0.5 - self.center_offset) * self.w - self.b_offset
        # Inverse projection: x_hat = Z_hat @ A
        flat_hat = Z_hat @ self.A
        return flat_hat.reshape(orig_shape).to(orig_dtype)


# ---------------------------------------------------------------------------
# Plain symmetric per-vector int-B (proxy for q4_0).
# ---------------------------------------------------------------------------
class IntSymKVCache:
    def __init__(self, head_dim: int, B: int = 4,
                 device: torch.device | None = None, **_unused) -> None:
        self.head_dim = head_dim
        self.B = B
        self.levels = 1 << B
        self.device = device or torch.device("cpu")

    def move_to(self, device: torch.device) -> None:
        self.device = device

    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        flat = x.reshape(-1, orig_shape[-1]).to(torch.float32)
        max_abs = flat.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        max_lvl = self.levels - 1
        q = torch.round((flat / max_abs + 1.0) * 0.5 * max_lvl).clamp(0.0, max_lvl)
        flat_hat = ((q / max_lvl) * 2.0 - 1.0) * max_abs
        return flat_hat.reshape(orig_shape).to(orig_dtype)


# ---------------------------------------------------------------------------
# Generic patching helper (mirrors apply_turboquant_to_kv_cache).
# ---------------------------------------------------------------------------
QFactory = Callable[[int, int, str], object]


def apply_factory_to_kv_cache(
    model,
    factory: QFactory,
    device: torch.device | None = None,
    label: str = "factory",
):
    """Patch model so KV writes go through factory(head_dim, layer_idx, kv)."""
    config = model.config
    head_dim = getattr(config, "head_dim",
                       config.hidden_size // config.num_attention_heads)
    n_layers = config.num_hidden_layers
    if device is None:
        device = next(model.parameters()).device

    kv_quantizers: dict[tuple[int, str], object] = {}
    for layer_idx in range(n_layers):
        for kv in ("k", "v"):
            kv_quantizers[(layer_idx, kv)] = factory(head_dim, layer_idx, kv)

    model._extra_kv_quantizers = kv_quantizers
    print(f"[{label}] patched DynamicCache.update for {n_layers} layers, "
          f"head_dim={head_dim}")
    try:
        from transformers.cache_utils import DynamicCache
        _patch_dynamic_cache(DynamicCache, kv_quantizers)
    except Exception as e:
        raise RuntimeError(f"Could not patch DynamicCache: {e}") from e
    return model
