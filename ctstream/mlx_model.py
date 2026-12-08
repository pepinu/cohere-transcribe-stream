"""MLX port of the torch core for Apple silicon GPUs. Same math as ctstream.model.TorchCore.

Weights are taken from a loaded TorchCore (torch, fp32) and converted once. Features stay in torch on CPU (1-2 ms).
Decoder: static self-attention cache with a position mask and a compiled single-token step (static shapes), so each
token is one compiled graph launch.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import torch

from .model import TorchCore, prompt_ids


def _a(t, dt):
    return mx.array(t.detach().float().cpu().numpy()).astype(dt)


def _rope(x, cos, sin):
    h = x.shape[-1] // 2
    rot = mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)
    return x * cos + rot * sin


class _Q:
    """Group-quantized weight W (out, in); `x @ W.T` via quantized_matmul."""

    def __init__(self, W, bits, group=64):
        self.w, self.s, self.b = mx.quantize(W, group_size=group, bits=bits)
        self.bits, self.group = bits, group
        mx.eval(self.w, self.s, self.b)


def _mm(x, W):
    if isinstance(W, _Q):
        return mx.quantized_matmul(x, W.w, W.s, W.b, transpose=True, group_size=W.group, bits=W.bits)
    return x @ W.T


def _feed_forward(h, L, name):
    g, u = mx.split(_mm(h, L[name + ".gu_w"]) + L[name + ".gu_b"], 2, axis=-1)
    return _mm(g * mx.sigmoid(g) * u, L[name + ".d_w"]) + L[name + ".d_b"]


class MLXCore:
    def __init__(self, core: TorchCore, dtype=mx.float16, s_max: int = 450, max_len: int = 512, qbits: int = 0):
        """Convert a TorchCore's weights. qbits: 0 = dense decoder; 8 or 4 = MLX group-quantized decoder linears
        (group 64)."""
        self.dt, self.qbits = dtype, qbits
        self._convert_encoder(core, dtype)
        self._convert_decoder(core, dtype, qbits)
        self.s_max, self.max_len = s_max, max_len
        pos = np.arange(max_len, dtype=np.float32)[:, None] * core.inv_freq_dec.cpu().numpy()[None]
        emb = np.concatenate([pos, pos], -1)
        self.cos_tab, self.sin_tab = mx.array(np.cos(emb)).astype(dtype), mx.array(np.sin(emb)).astype(dtype)
        self.ar = mx.arange(max_len)
        self.K = [mx.zeros((1, self.nkv, max_len, self.hd), dtype) for _ in self.dec]
        self.V = [mx.zeros((1, self.nkv, max_len, self.hd), dtype) for _ in self.dec]
        self._step_c = mx.compile(self._step)
        mx.eval(self.enc, self.dec, self.embed)

    def _convert_encoder(self, core: TorchCore, dt):
        convs = [m for m in core.sub.layers if hasattr(m, "weight")]
        self.sub_w = [_a(c.weight.permute(0, 2, 3, 1), dt) for c in convs]  # torch (O, I/g, kh, kw) -> (O, kh, kw, I/g)
        self.sub_b = [_a(c.bias, dt) for c in convs]
        self.sub_groups = [c.groups for c in convs]
        self.sub_stride = [c.stride[0] for c in convs]
        self.sub_lin_w, self.sub_lin_b = _a(core.sub.linear.weight, dt), _a(core.sub.linear.bias, dt)
        self.enc = []
        for L in core.enc_layers:
            d = {k: _a(v, dt) for k, v in L.items() if k not in ("pw1_w", "pw2_w", "dw_w")}
            d["pw1_w"] = _a(L["pw1_w"][:, :, 0], dt)
            d["pw2_w"] = _a(L["pw2_w"][:, :, 0], dt)
            d["dw_w"] = _a(L["dw_w"].permute(0, 2, 1), dt)  # (C, k, 1)
            self.enc.append(d)
        self.enc_out_norm = _a(core.enc_out_norm, dt)
        self.inv_freq_enc = mx.array(core.inv_freq_enc.cpu().numpy())
        self.eps_e, self.H = core.enc_eps, core.enc_heads
        self.ctc_layer = core.ctc_layer
        self.ctc_w, self.ctc_b = _a(core.ctc_w, mx.float32), _a(core.ctc_b, mx.float32)

    def _convert_decoder(self, core: TorchCore, dt, qbits):
        self.bridge = _a(core.bridge, dt)
        self.embed = _a(core.embed, dt)
        self.dec_norm = _a(core.dec_norm, dt)
        self.dec = [{k: _a(v, dt) for k, v in L.items()} for L in core.dec_layers]
        self.embed_q = self.embed
        if qbits:
            for L in self.dec:
                for k in ("qkv", "o", "xq", "xkv", "xo", "gu", "d"):
                    L[k] = _Q(L[k], qbits)
            self.embed_q = _Q(self.embed, qbits)  # logits projection (tied); lookups keep the dense table
        self.eps_d, self.nh, self.nkv, self.hd = core.dec_eps, core.nh, core.nkv, core.hd
        self.eos = core.eos

    # ------------------------------------------------------------------ encoder
    def encode(self, feats, want_ctc=False):
        """feats: torch (T,128) or np -> mx (T', 768) [, CTC logits as a torch float32 tensor, like TorchCore]."""
        x = self._subsample(feats.detach().cpu().numpy() if hasattr(feats, "detach") else feats)
        T = x.shape[0]
        pos = mx.arange(T).astype(mx.float32)[:, None] * self.inv_freq_enc[None]
        emb = mx.concatenate([pos, pos], -1)
        cos, sin = mx.cos(emb).astype(self.dt), mx.sin(emb).astype(self.dt)
        ctc = None
        for li, L in enumerate(self.enc):
            x = self._conformer_layer(x, L, cos, sin)
            if want_ctc and li == self.ctc_layer:
                ctc = x.astype(mx.float32) @ self.ctc_w.T + self.ctc_b
        out = mx.fast.rms_norm(x, self.enc_out_norm, self.eps_e)
        if want_ctc:
            mx.eval(out, ctc)
            return out, torch.from_numpy(np.array(ctc))
        mx.eval(out)
        return out

    def _subsample(self, f):
        x = mx.array(f).astype(self.dt)[None, :, :, None]  # (1, T, F, 1) NHWC
        for w, b, g, s in zip(self.sub_w, self.sub_b, self.sub_groups, self.sub_stride):
            k = w.shape[1]
            x = mx.conv2d(x, w, stride=s, padding=(k - 1) // 2 if k > 1 else 0, groups=g) + b
            if k == 1 or g == 1:  # activation after the first conv and after each pointwise conv
                x = x * mx.sigmoid(x)
        _, T, Fp, C = x.shape
        x = x.transpose(0, 1, 3, 2).reshape(T, C * Fp)
        return x @ self.sub_lin_w.T + self.sub_lin_b

    def _conformer_layer(self, x, L, cos, sin):
        """Feed-forward (half step), self-attention, convolution module, feed-forward (half step)."""
        T, eps, H = x.shape[0], self.eps_e, self.H
        D = x.shape[-1] // H
        x = x + 0.5 * _feed_forward(mx.fast.rms_norm(x, L["n_ff1"], eps), L, "feed_forward1")
        h = mx.fast.rms_norm(x, L["n_att"], eps)
        qkv = _mm(h, L["qkv"]).reshape(T, 3, H, D)
        q = mx.fast.rms_norm(qkv[:, 0], L["qn"], eps).transpose(1, 0, 2)
        k = mx.fast.rms_norm(qkv[:, 1], L["kn"], eps).transpose(1, 0, 2)
        v = qkv[:, 2].transpose(1, 0, 2)
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        a = mx.fast.scaled_dot_product_attention(q[None], k[None], v[None], scale=D ** -0.5)[0]
        x = x + (_mm(a.transpose(1, 0, 2).reshape(T, -1), L["o_w"]) + L["o_b"])
        h = _mm(mx.fast.rms_norm(x, L["n_conv"], eps), L["pw1_w"]) + L["pw1_b"]
        a_, b_ = mx.split(h, 2, axis=-1)
        h = a_ * mx.sigmoid(b_)
        kk = L["dw_w"].shape[1]
        h = mx.conv1d(h[None], L["dw_w"], padding=kk // 2, groups=h.shape[-1])[0] + L["dw_b"]
        h = h * mx.sigmoid(h)
        x = x + (_mm(h, L["pw2_w"]) + L["pw2_b"])
        return x + 0.5 * _feed_forward(mx.fast.rms_norm(x, L["n_ff2"], eps), L, "feed_forward2")

    # ------------------------------------------------------------------ decoder
    def prompt_ids(self, tok, lang: str):
        return prompt_ids(tok, lang)

    def _cross(self, enc_out):
        S = enc_out.shape[0]
        m = enc_out @ self.bridge.T
        pad = self.s_max - S
        xk, xv = [], []
        for L in self.dec:
            kv = _mm(m, L["xkv"]).reshape(S, 2, self.nh, self.hd)
            k = mx.fast.rms_norm(kv[:, 0], L["xkn"], self.eps_d).transpose(1, 0, 2)
            v = kv[:, 1].transpose(1, 0, 2)
            k = mx.pad(k, [(0, 0), (0, pad), (0, 0)])[None]
            v = mx.pad(v, [(0, 0), (0, pad), (0, 0)])[None]
            xk.append(k); xv.append(v)
        xmask = (mx.arange(self.s_max) < S)[None, None, None, :]
        return xk, xv, xmask

    def _layers(self, x, pos_idx, self_mask, K, V, xk, xv, xmask):
        n = x.shape[0]
        eps, nh, nkv, hd = self.eps_d, self.nh, self.nkv, self.hd
        cos, sin = self.cos_tab[pos_idx], self.sin_tab[pos_idx]
        newK, newV = [], []
        for li, L in enumerate(self.dec):
            h = mx.fast.rms_norm(x, L["n_in"], eps)
            qkv = _mm(h, L["qkv"])
            q = qkv[:, : nh * hd].reshape(n, nh, hd)
            k = qkv[:, nh * hd: (nh + nkv) * hd].reshape(n, nkv, hd)
            v = qkv[:, (nh + nkv) * hd:].reshape(n, nkv, hd)
            q = _rope(mx.fast.rms_norm(q, L["qn"], eps).transpose(1, 0, 2), cos, sin)
            k = _rope(mx.fast.rms_norm(k, L["kn"], eps).transpose(1, 0, 2), cos, sin)
            Kl = K[li]
            Vl = V[li]
            Kl[0, :, pos_idx] = k  # scatter at the positions
            Vl[0, :, pos_idx] = v.transpose(1, 0, 2)
            newK.append(Kl); newV.append(Vl)
            a = mx.fast.scaled_dot_product_attention(q[None], Kl, Vl, scale=hd ** -0.5, mask=self_mask)
            x = x + _mm(a[0].transpose(1, 0, 2).reshape(n, -1), L["o"])
            h = mx.fast.rms_norm(x, L["n_x"], eps)
            q = mx.fast.rms_norm(_mm(h, L["xq"]).reshape(n, nh, hd), L["xqn"], eps).transpose(1, 0, 2)
            a = mx.fast.scaled_dot_product_attention(q[None], xk[li], xv[li], scale=hd ** -0.5, mask=xmask)
            x = x + _mm(a[0].transpose(1, 0, 2).reshape(n, -1), L["xo"])
            h = mx.fast.rms_norm(x, L["n_ff"], eps)
            g, u = mx.split(_mm(h, L["gu"]), 2, axis=-1)
            x = x + _mm(g * mx.sigmoid(g) * u, L["d"])
        x = mx.fast.rms_norm(x[-1:], self.dec_norm, eps)
        return _mm(x, self.embed_q)[0], newK, newV

    def _step(self, tok, pos, K, V, xk, xv, xmask):
        x = self.embed[tok]
        mask = (self.ar <= pos)[None, None, None, :]
        logits, K, V = self._layers(x, pos, mask, K, V, xk, xv, xmask)
        return mx.argmax(logits, axis=-1), K, V

    def decode(self, enc_out, prefix, max_new=256):
        xk, xv, xmask = self._cross(enc_out)
        n = len(prefix)
        pos_idx = mx.arange(n)
        mask = (self.ar[None, :] <= pos_idx[:, None])[None, None]
        K = [mx.zeros_like(k) for k in self.K]
        V = [mx.zeros_like(v) for v in self.V]
        logits, K, V = self._layers(self.embed[mx.array(prefix)], pos_idx, mask, K, V, xk, xv, xmask)
        nxt = mx.argmax(logits, axis=-1)
        out, pos = [], n
        limit = min(n + max_new, self.max_len - 1)
        while pos < limit:
            t = int(nxt.item())
            if t == self.eos:
                break
            out.append(t)
            nxt, K, V = self._step_c(mx.array([t]), mx.array([pos]), K, V, xk, xv, xmask)
            pos += 1
        return out
