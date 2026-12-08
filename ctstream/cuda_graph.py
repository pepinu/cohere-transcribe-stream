"""CUDA Graph greedy decoder for the torch core (batch 1).

Static shapes: self-attention cache of max_len positions with a position mask, cross-attention K/V padded to s_max
encoder frames with a key mask. The forced prefix runs eagerly (one parallel pass into the static cache); each greedy
step is one graph replay (embed -> 4 layers -> logits -> argmax), with one host sync per token for the EOS check.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import TorchCore, _rms, decoder_layer_rest, self_attention_inputs


class GraphDecoder:
    def __init__(self, core: TorchCore, s_max: int = 450, max_len: int = 512):
        assert str(core.device).startswith("cuda")
        self.m, self.s_max, self.max_len = core, s_max, max_len
        dev, dt = core.device, core.dtype
        nL, nh, nkv, hd = len(core.dec_layers), core.nh, core.nkv, core.hd
        self.K = torch.zeros(nL, 1, nkv, max_len, hd, device=dev, dtype=dt)
        self.V = torch.zeros_like(self.K)
        self.XK = torch.zeros(nL, 1, nh, s_max, hd, device=dev, dtype=dt)
        self.XV = torch.zeros_like(self.XK)
        self.xmask = torch.zeros(1, 1, 1, s_max, device=dev, dtype=torch.bool)
        pos = torch.arange(max_len, device=dev, dtype=torch.float32)
        fr = pos[:, None] * core.inv_freq_dec[None]
        emb = torch.cat([fr, fr], -1)
        self.cos_tab, self.sin_tab = emb.cos().to(dt), emb.sin().to(dt)
        self.ar = torch.arange(max_len, device=dev)
        self.g_tok = torch.zeros(1, dtype=torch.long, device=dev)
        self.g_pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.g_next = torch.zeros(1, dtype=torch.long, device=dev)
        self.graph = None

    # ---------------------------------------------------------------- shared math
    def _layers(self, x, n, pos_idx, self_mask):
        m = self.m
        eps, nh, nkv, hd = m.dec_eps, m.nh, m.nkv, m.hd
        cos, sin = self.cos_tab[pos_idx], self.sin_tab[pos_idx]
        for li, L in enumerate(m.dec_layers):
            q, k, v = self_attention_inputs(x, L, nh, nkv, hd, eps, cos, sin)
            self.K[li, 0].index_copy_(1, pos_idx, k)
            self.V[li, 0].index_copy_(1, pos_idx, v.transpose(0, 1))
            a = F.scaled_dot_product_attention(q[None], self.K[li], self.V[li], attn_mask=self_mask, enable_gqa=True)
            x = decoder_layer_rest(x, a, L, nh, hd, eps, self.XK[li], self.XV[li], self.xmask)
        x = _rms(x[-1:], m.dec_norm, eps)
        return F.linear(x, m.embed)[0]

    def _step_body(self):
        x = self.m.embed[self.g_tok]
        mask = (self.ar <= self.g_pos)[None, None, None, :]
        logits = self._layers(x, 1, self.g_pos, mask)
        self.g_next.copy_(logits.argmax(-1, keepdim=True))

    def _capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._step_body()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._step_body()

    # ---------------------------------------------------------------- API
    @torch.no_grad()
    def set_encoder(self, enc_out: torch.Tensor):
        S = enc_out.shape[0]
        assert S <= self.s_max, f"window too long: {S} frames > s_max {self.s_max}"
        for li, (k, v) in enumerate(self.m.cross_kv(enc_out)):
            self.XK[li, :, :, :S] = k
            self.XV[li, :, :, :S] = v
        self.xmask.zero_()
        self.xmask[..., :S] = True

    @torch.no_grad()
    def decode(self, enc_out: torch.Tensor, prefix: list[int], max_new: int = 256):
        if self.graph is None:
            self.set_encoder(enc_out[:1])
            self._capture()
        self.set_encoder(enc_out)
        n = len(prefix)
        ids = torch.tensor(prefix, device=enc_out.device)
        pos_idx = torch.arange(n, device=enc_out.device)
        mask = (self.ar[None, :] <= pos_idx[:, None])[None, None]
        logits = self._layers(self.m.embed[ids], n, pos_idx, mask)
        nxt = int(logits.argmax())
        out, pos = [], n
        limit = min(n + max_new, self.max_len - 1)
        while nxt != self.m.eos and pos < limit:
            out.append(nxt)
            self.g_tok.fill_(nxt)
            self.g_pos.fill_(pos)
            self.graph.replay()
            nxt = int(self.g_next.item())
            pos += 1
        return out


class EncoderGraphs:
    """One CUDA graph per padded feature length (bucket of `bucket` frames = bucket*10 ms), sharing a memory pool.
    Exact on valid frames: padded frames are masked in attention and zeroed before the depthwise convolution."""

    def __init__(self, core: TorchCore, bucket: int = 64, max_frames: int = 3500):
        self.m, self.bucket, self.max_frames = core, bucket, max_frames
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()

    def _get(self, P):
        if P in self.graphs:
            return self.graphs[P]
        dev, m = self.m.device, self.m
        f = torch.zeros(P, 128, device=dev, dtype=torch.float32)
        fmask = torch.zeros(P, device=dev, dtype=torch.bool)
        fmask[: P // 2] = True
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2):
                m._encode_core(f, fmask, True)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool), torch.no_grad():
            out, ctc = m._encode_core(f, fmask, True)
        self.graphs[P] = (g, f, fmask, out, ctc)
        return self.graphs[P]

    @torch.no_grad()
    def encode(self, feats, want_ctc=False):
        Tf = feats.shape[0]
        P = -(-Tf // self.bucket) * self.bucket
        if P > self.max_frames:
            out, ctc = self.m._encode_core(feats, None, want_ctc)
            return (out, ctc) if want_ctc else out
        g, f, fmask, out, ctc = self._get(P)
        f[:Tf].copy_(feats)
        f[Tf:].zero_()
        fmask.copy_(torch.arange(P, device=f.device) < Tf)
        g.replay()
        nv = self.m.enc_len(Tf)
        o = out[:nv].clone()
        return (o, ctc[:nv].clone()) if want_ctc else o
