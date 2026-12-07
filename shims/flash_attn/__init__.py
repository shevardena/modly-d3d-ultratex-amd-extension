"""Pure-PyTorch stand-in for the flash-attn 2 functions Direct3D-V3 and VecShape call.

flash-attn is CUDA-only; this runs anywhere torch's scaled_dot_product_attention runs
(ROCm on Windows included). Layouts follow flash-attn: dense [B, N, H, D], varlen [T, H, D].
Long sequences run in one fused SDPA call when flash / memory-efficient kernels fit; otherwise
queries are chunked so the math fallback never needs an N x N score matrix larger than
_SCORE_BUDGET elements.
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

_SCORE_BUDGET = 1 << 28  # elements of the attention score matrix per SDPA call (~512 MB fp16)


def _attend(q, k, v, softmax_scale=None, causal=False):
    """q [B, Nq, H, D], k/v [B, Nk, H, D] -> [B, Nq, H, D]."""
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    b, h, nq, _ = q.shape
    nk = k.shape[2]
    chunk = max(1, _SCORE_BUDGET // max(1, b * h * nk))
    if nq > chunk and not causal:
        # Fused kernels (flash / memory-efficient) need O(N) memory: one call is ~25% faster
        # than chunking. Only the math fallback needs the chunks; it raises here if no fused fits.
        try:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                return F.scaled_dot_product_attention(q, k, v, scale=softmax_scale).transpose(1, 2)
        except RuntimeError:
            pass
    if causal or nq <= chunk:
        out = F.scaled_dot_product_attention(q, k, v, scale=softmax_scale, is_causal=causal)
    else:
        out = torch.cat(
            [F.scaled_dot_product_attention(q[:, :, i:i + chunk], k, v, scale=softmax_scale)
             for i in range(0, nq, chunk)],
            dim=2,
        )
    return out.transpose(1, 2)


def _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale, causal):
    """q [Tq, H, D], k/v [Tk, H, D], sequences delimited by cumulative lengths."""
    cq = cu_seqlens_q.tolist()
    ck = cu_seqlens_k.tolist()
    out = torch.empty_like(q)
    # Direct3D-V3 passes few, large sequences (spatial windows, CFG batch): one SDPA each.
    for i in range(len(cq) - 1):
        a, b, c, d = cq[i], cq[i + 1], ck[i], ck[i + 1]
        if b > a:
            out[a:b] = _attend(q[None, a:b], k[None, c:d], v[None, c:d], softmax_scale, causal)[0]
    return out


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **_):
    return _attend(q, k, v, softmax_scale, causal)


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False, **_):
    q, k, v = qkv.unbind(dim=2)  # [B, N, 3, H, D]
    return _attend(q, k, v, softmax_scale, causal)


def flash_attn_kvpacked_func(q, kv, dropout_p=0.0, softmax_scale=None, causal=False, **_):
    k, v = kv.unbind(dim=2)  # [B, N, 2, H, D]
    return _attend(q, k, v, softmax_scale, causal)


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p=0.0,
                                     softmax_scale=None, causal=False, **_):
    q, k, v = qkv.unbind(dim=1)  # [T, 3, H, D]
    return _varlen(q, k, v, cu_seqlens, cu_seqlens, softmax_scale, causal)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                                    dropout_p=0.0, softmax_scale=None, causal=False, **_):
    k, v = kv.unbind(dim=1)  # [T, 2, H, D]
    return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale, causal)


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                           dropout_p=0.0, softmax_scale=None, causal=False, **_):
    return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale, causal)


__version__ = "2.7.0+torchsdpa"
