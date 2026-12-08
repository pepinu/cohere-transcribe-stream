"""Inference core for Cohere Transcribe 2 (cohere_asr_v2): features, encoder, greedy decoder with KV cache.

Weights come from the transformers implementation (names already mapped from NeMo); the math is re-written here so the
streaming loop controls every tensor: no processor chunking, no generate() overhead, static decoder cache.
Batch size 1 (one live stream).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
SR = 16000
HOP = 160
N_FFT = 512
WIN = 400
PREEMPH = 0.97
LOG_GUARD = 2 ** -24
NORM_EPS = 1e-5


def _rms(x, w, eps):
    xf = x.float()
    return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _rope(x, cos, sin):
    h = x.shape[-1] // 2
    rot = torch.cat((-x[..., h:], x[..., :h]), -1)
    return x * cos + rot * sin


def self_attention_inputs(x, L, nh, nkv, hd, eps, cos, sin):
    """Decoder layer L, first half of self-attention: (q, k, v) for the n new positions of x (n, d), with q and k
    normalised and rotated. q (nh, n, hd), k (nkv, n, hd), v (n, nkv, hd)."""
    n = x.shape[0]
    qkv = F.linear(_rms(x, L["n_in"], eps), L["qkv"])
    q = qkv[:, : nh * hd].view(n, nh, hd)
    k = qkv[:, nh * hd: (nh + nkv) * hd].view(n, nkv, hd)
    v = qkv[:, (nh + nkv) * hd:].view(n, nkv, hd)
    q = _rope(_rms(q, L["qn"], eps).transpose(0, 1), cos, sin)
    k = _rope(_rms(k, L["kn"], eps).transpose(0, 1), cos, sin)
    return q, k, v


def decoder_layer_rest(x, attn, L, nh, hd, eps, xk, xv, xmask=None):
    """Decoder layer L after self-attention: output projection, cross-attention to the encoder (xk, xv), MLP."""
    n = x.shape[0]
    x = x + F.linear(attn[0].transpose(0, 1).reshape(n, -1), L["o"])
    q = _rms(F.linear(_rms(x, L["n_x"], eps), L["xq"]).view(n, nh, hd), L["xqn"], eps).transpose(0, 1)
    a = F.scaled_dot_product_attention(q[None], xk, xv, attn_mask=xmask)
    x = x + F.linear(a[0].transpose(0, 1).reshape(n, -1), L["xo"])
    g, u = F.linear(_rms(x, L["n_ff"], eps), L["gu"]).chunk(2, -1)
    return x + F.linear(F.silu(g) * u, L["d"])


class Features:
    """Log-mel exactly as CohereAsrFeatureExtractor (per-utterance per-bin mean/std normalisation included)."""

    def __init__(self, mel_filters: torch.Tensor, device):
        self.fb = mel_filters.to(device)  # (128, 257)
        self.window = torch.hann_window(WIN, periodic=False, device=device)
        self.device = device

    @torch.no_grad()
    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        """audio: (n,) float32 on any device -> (T, 128) normalised features, T = n // 160 (valid frames only)."""
        x = audio.to(self.device, torch.float32)
        n = x.shape[0]
        x = torch.cat([x[:1], x[1:] - PREEMPH * x[:-1]])
        st = torch.stft(x, N_FFT, hop_length=HOP, win_length=WIN, window=self.window, return_complex=True,
                        pad_mode="constant")
        mag = st.real.pow(2) + st.imag.pow(2)
        mel = torch.log(self.fb @ mag + LOG_GUARD).T  # (frames, 128)
        T = n // HOP
        mel = mel[:T]
        mean = mel.mean(0, keepdim=True)
        std = ((mel - mean).pow(2).sum(0, keepdim=True) / max(T - 1, 1)).sqrt()
        return (mel - mean) / (std + NORM_EPS)


class TorchCore(torch.nn.Module):
    def __init__(self, hf_model, dtype=torch.float32):
        super().__init__()
        cfg = hf_model.config
        ec, dc = cfg.encoder_config, cfg.decoder_config
        self.ec, self.dc = ec, dc
        self.dtype = dtype
        enc = hf_model.model.encoder
        sd = {k: v.detach() for k, v in hf_model.state_dict().items()}
        P = lambda k: sd[k].to(dtype)
        # --- subsampler (conv stack kept as modules: small, conv2d) ---
        self.sub = enc.subsampler.to(dtype)
        # --- encoder blocks ---
        self.enc_layers = []
        for i in range(ec.num_hidden_layers):
            p = f"model.encoder.layers.{i}."
            bn_w, bn_b = sd[p + "conv.norm.weight"], sd[p + "conv.norm.bias"]
            bn_m, bn_v = sd[p + "conv.norm.running_mean"], sd[p + "conv.norm.running_var"]
            scale = bn_w / torch.sqrt(bn_v + 1e-5)
            dw_w = sd[p + "conv.depthwise_conv.weight"] * scale[:, None, None]
            dw_b = (sd[p + "conv.depthwise_conv.bias"] - bn_m) * scale + bn_b
            L = dict(
                n_ff1=P(p + "norm_feed_forward1.weight"), n_att=P(p + "norm_self_att.weight"),
                n_conv=P(p + "norm_conv.weight"), n_ff2=P(p + "norm_feed_forward2.weight"),
                qkv=torch.cat([P(p + "self_attn.q_proj.weight"), P(p + "self_attn.k_proj.weight"),
                               P(p + "self_attn.v_proj.weight")]),
                o_w=P(p + "self_attn.o_proj.weight"), o_b=P(p + "self_attn.o_proj.bias"),
                qn=P(p + "self_attn.q_norm.weight"), kn=P(p + "self_attn.k_norm.weight"),
                pw1_w=P(p + "conv.pointwise_conv1.weight"), pw1_b=P(p + "conv.pointwise_conv1.bias"),
                dw_w=dw_w.to(dtype), dw_b=dw_b.to(dtype),
                pw2_w=P(p + "conv.pointwise_conv2.weight"), pw2_b=P(p + "conv.pointwise_conv2.bias"),
            )
            for f in ("feed_forward1", "feed_forward2"):
                L[f + ".gu_w"] = torch.cat([P(p + f + ".gate_proj.weight"), P(p + f + ".up_proj.weight")])
                L[f + ".gu_b"] = torch.cat([P(p + f + ".gate_proj.bias"), P(p + f + ".up_proj.bias")])
                L[f + ".d_w"] = P(p + f + ".down_proj.weight")
                L[f + ".d_b"] = P(p + f + ".down_proj.bias")
            self.enc_layers.append(L)
        self.enc_out_norm = P("model.encoder.out_norm.weight")
        self.inv_freq_enc = enc.rotary_emb.inv_freq.float()
        self.enc_eps = ec.rms_norm_eps
        self.enc_heads = ec.num_attention_heads
        # --- CTC (word timestamp) head on block 8 output ---
        self.ctc_layer = cfg.alignment_head_config.word_timestamp_layer
        ctc = hf_model.alignment_head.word_timestamp_head[str(self.ctc_layer)]
        self.ctc_w = ctc.weight.detach()[:, :, 0].float()
        self.ctc_b = ctc.bias.detach().float()
        # --- decoder ---
        self.bridge = P("model.multi_modal_projector.linear.weight")
        self.embed = P("model.decoder.embed_tokens.weight")
        self.dec_norm = P("model.decoder.norm.weight")
        self.dec_layers = []
        for i in range(dc.num_hidden_layers):
            p = f"model.decoder.layers.{i}."
            self.dec_layers.append(dict(
                n_in=P(p + "input_layernorm.weight"), n_x=P(p + "post_attention_layernorm.weight"),
                n_ff=P(p + "final_layernorm.weight"),
                qkv=torch.cat([P(p + "self_attn.q_proj.weight"), P(p + "self_attn.k_proj.weight"),
                               P(p + "self_attn.v_proj.weight")]),
                o=P(p + "self_attn.o_proj.weight"),
                qn=P(p + "self_attn.q_norm.weight"), kn=P(p + "self_attn.k_norm.weight"),
                xq=P(p + "encoder_attn.q_proj.weight"),
                xkv=torch.cat([P(p + "encoder_attn.k_proj.weight"), P(p + "encoder_attn.v_proj.weight")]),
                xo=P(p + "encoder_attn.o_proj.weight"),
                xqn=P(p + "encoder_attn.q_norm.weight"), xkn=P(p + "encoder_attn.k_norm.weight"),
                gu=torch.cat([P(p + "mlp.gate_proj.weight"), P(p + "mlp.up_proj.weight")]),
                d=P(p + "mlp.down_proj.weight"),
            ))
        self.inv_freq_dec = hf_model.model.decoder.rotary_emb.inv_freq.float()
        self.dec_eps = dc.rms_norm_eps
        self.nh, self.nkv, self.hd = dc.num_attention_heads, dc.num_key_value_heads, dc.head_dim
        self.eos = cfg.decoder_config.eos_token_id
        self.max_pos = dc.max_position_embeddings
        self._enc_graph = self._dec_graph = None  # CUDA Graphs, attached by load() on cuda devices

    # ------------------------------------------------------------------ device
    def to_device(self, device):
        mv = lambda d: {k: v.to(device) for k, v in d.items()}
        self.enc_layers = [mv(L) for L in self.enc_layers]
        self.dec_layers = [mv(L) for L in self.dec_layers]
        for k in ("enc_out_norm", "inv_freq_enc", "ctc_w", "ctc_b", "bridge", "embed", "dec_norm", "inv_freq_dec"):
            setattr(self, k, getattr(self, k).to(device))
        self.sub = self.sub.to(device)
        self.device = device
        return self

    # ------------------------------------------------------------------ encoder
    @staticmethod
    def enc_len(n_feat: int) -> int:
        """Encoder frames for n_feat valid feature frames (3 stride-2 convs, k=3, pad=1)."""
        for _ in range(3):
            n = (n_feat - 1) // 2 + 1
            n_feat = n
        return n_feat

    def _encode_core(self, f: torch.Tensor, fmask, want_ctc: bool):
        """f (Tf,128) possibly padded; fmask (Tf,) bool valid-frame mask or None. Returns (out (T',768), ctc)."""
        if fmask is None:
            x = self.sub(f.to(self.dtype)[None])[0]
            amask = cmask = None
        else:
            x = self.sub(f.to(self.dtype)[None], attention_mask=fmask[None].long())[0]
            n_valid = fmask.sum()
            T_ = x.shape[0]
            # same length rule as the subsampler, computed on device (graph-safe)
            nv = n_valid
            for _ in range(3):
                nv = torch.div(nv - 1, 2, rounding_mode="floor") + 1
            valid = torch.arange(T_, device=x.device) < nv
            amask = valid[None, None, None, :]
            cmask = valid[:, None].to(self.dtype)
        T = x.shape[0]
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        fr = pos[:, None] * self.inv_freq_enc[None]
        emb = torch.cat([fr, fr], -1)
        cos, sin = emb.cos().to(self.dtype), emb.sin().to(self.dtype)
        H, D = self.enc_heads, x.shape[-1] // self.enc_heads
        eps = self.enc_eps
        ctc = None
        for li, L in enumerate(self.enc_layers):
            h = _rms(x, L["n_ff1"], eps)
            g, u = F.linear(h, L["feed_forward1.gu_w"], L["feed_forward1.gu_b"]).chunk(2, -1)
            x = x + 0.5 * F.linear(F.silu(g) * u, L["feed_forward1.d_w"], L["feed_forward1.d_b"])
            h = _rms(x, L["n_att"], eps)
            q, k, v = F.linear(h, L["qkv"]).view(T, 3, H, D).unbind(1)
            q = _rope(_rms(q, L["qn"], eps).transpose(0, 1), cos, sin)
            k = _rope(_rms(k, L["kn"], eps).transpose(0, 1), cos, sin)
            a = F.scaled_dot_product_attention(q[None], k[None], v.transpose(0, 1)[None], attn_mask=amask)[0]
            x = x + F.linear(a.transpose(0, 1).reshape(T, -1), L["o_w"], L["o_b"])
            h = _rms(x, L["n_conv"], eps)
            h = F.glu(F.linear(h, L["pw1_w"][:, :, 0], L["pw1_b"]), dim=-1)
            if cmask is not None:
                h = h * cmask  # padded frames are zero before the depthwise conv, as in the reference
            h = F.conv1d(h.T[None], L["dw_w"], L["dw_b"], padding=L["dw_w"].shape[-1] // 2, groups=h.shape[1])
            h = F.linear(F.silu(h[0].T), L["pw2_w"][:, :, 0], L["pw2_b"])
            x = x + h
            h = _rms(x, L["n_ff2"], eps)
            g, u = F.linear(h, L["feed_forward2.gu_w"], L["feed_forward2.gu_b"]).chunk(2, -1)
            x = x + 0.5 * F.linear(F.silu(g) * u, L["feed_forward2.d_w"], L["feed_forward2.d_b"])
            if want_ctc and li == self.ctc_layer:
                ctc = F.linear(x.float(), self.ctc_w, self.ctc_b)
        return _rms(x, self.enc_out_norm, eps), ctc

    @torch.no_grad()
    def encode(self, feats: torch.Tensor, want_ctc: bool = False):
        """feats (T,128) -> encoder output (T', 768) after final norm [, CTC logits (T', 14965)]."""
        if self._enc_graph is not None:
            return self._enc_graph.encode(feats, want_ctc)
        out, ctc = self._encode_core(feats, None, want_ctc)
        return (out, ctc) if want_ctc else out

    # ------------------------------------------------------------------ decoder
    def prompt_ids(self, tok, lang: str):
        return prompt_ids(tok, lang)

    @torch.no_grad()
    def cross_kv(self, enc_out: torch.Tensor):
        m = F.linear(enc_out, self.bridge)  # (S, 1024)
        S = m.shape[0]
        kvs = []
        for L in self.dec_layers:
            k, v = F.linear(m, L["xkv"]).view(S, 2, self.nh, self.hd).unbind(1)
            k = _rms(k, L["xkn"], self.dec_eps).transpose(0, 1)[None]
            kvs.append((k, v.transpose(0, 1)[None]))
        return kvs

    @torch.no_grad()
    def _dec_step(self, ids: torch.Tensor, start: int, xkv, cache):
        """ids (n,) at positions start..start+n-1; cache: list of [K, V] preallocated (1, nkv, maxlen, hd)."""
        n = ids.shape[0]
        x = self.embed[ids]  # (n, 1024)
        pos = torch.arange(start, start + n, device=x.device, dtype=torch.float32)
        fr = pos[:, None] * self.inv_freq_dec[None]
        emb = torch.cat([fr, fr], -1)
        cos, sin = emb.cos().to(self.dtype), emb.sin().to(self.dtype)
        eps, nh, nkv, hd = self.dec_eps, self.nh, self.nkv, self.hd
        end = start + n
        for L, (xk, xv), (K, V) in zip(self.dec_layers, xkv, cache):
            q, k, v = self_attention_inputs(x, L, nh, nkv, hd, eps, cos, sin)
            K[0, :, start:end] = k
            V[0, :, start:end] = v.transpose(0, 1)
            Kc = K[:, :, :end].repeat_interleave(nh // nkv, 1)
            Vc = V[:, :, :end].repeat_interleave(nh // nkv, 1)
            if n == 1:
                a = F.scaled_dot_product_attention(q[None], Kc, Vc)
            else:
                mask = torch.ones(n, end, dtype=torch.bool, device=x.device).tril(start)
                a = F.scaled_dot_product_attention(q[None], Kc, Vc, attn_mask=mask)
            x = decoder_layer_rest(x, a, L, nh, hd, eps, xk, xv)
        x = _rms(x[-1:], self.dec_norm, eps)
        return F.linear(x, self.embed)[0]  # logits for the next token (tied embedding)

    @torch.no_grad()
    def decode(self, enc_out: torch.Tensor, prefix: list[int], max_new: int = 256):
        """Greedy: force `prefix` (prompt + any forced text tokens), then generate until EOS. Returns new ids."""
        if self._dec_graph is not None:
            return self._dec_graph.decode(enc_out, prefix, max_new)
        xkv = self.cross_kv(enc_out)
        maxlen = min(len(prefix) + max_new + 1, self.max_pos)
        cache = [[torch.zeros(1, self.nkv, maxlen, self.hd, device=enc_out.device, dtype=self.dtype),
                  torch.zeros(1, self.nkv, maxlen, self.hd, device=enc_out.device, dtype=self.dtype)]
                 for _ in self.dec_layers]
        ids = torch.tensor(prefix, device=enc_out.device)
        logits = self._dec_step(ids, 0, xkv, cache)
        out, pos = [], len(prefix)
        while len(out) < max_new and pos < maxlen - 1:
            nxt = int(logits.argmax())
            if nxt == self.eos:
                break
            out.append(nxt)
            logits = self._dec_step(torch.tensor([nxt], device=enc_out.device), pos, xkv, cache)
            pos += 1
        return out


def load(device="cpu", dtype=torch.float32, model_id=MODEL_ID, graph=None):
    """graph: None = CUDA Graph decoder on cuda devices, eager elsewhere; False = always eager."""
    from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration
    proc = AutoProcessor.from_pretrained(model_id)
    hf = CohereAsrV2ForConditionalGeneration.from_pretrained(model_id, dtype=torch.float32).eval()
    core = TorchCore(hf, dtype=dtype).to_device(device)
    feats = Features(proc.feature_extractor.mel_filters.contiguous(), device)
    del hf
    if graph is None:
        graph = str(device).startswith("cuda")
    if graph:
        from .cuda_graph import EncoderGraphs, GraphDecoder
        core._enc_graph, core._dec_graph = EncoderGraphs(core), GraphDecoder(core)
    return core, feats, proc


def prompt_ids(tok, lang: str) -> list[int]:
    """The decoder prompt: language tag and the verbatim transcript style (fillers and repetitions kept)."""
    toks = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", f"<|{lang}|>"]
    return [tok.convert_tokens_to_ids(t) for t in toks]
