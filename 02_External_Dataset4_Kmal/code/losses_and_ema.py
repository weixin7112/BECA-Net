import inspect, math
import torch
from torch import nn
from torch.nn import functional as F

AA_ORDER = 'ACDEFGHIKLMNPQRSTVWYX'
_RAW_PHYS = {
    'A': [ 1.8,  0.0,  88.6,  8.1, 0.0, 0.0, 0.0, 1.42, 0.83, 0.66],
    'C': [ 2.5,  0.0, 108.5,  5.5, 0.0, 0.0, 0.0, 0.70, 1.19, 1.19],
    'D': [-3.5, -1.0, 111.1, 13.0, 0.0, 0.0, 2.0, 1.01, 0.54, 1.46],
    'E': [-3.5, -1.0, 138.4, 12.3, 0.0, 0.0, 2.0, 1.51, 0.37, 0.74],
    'F': [ 2.8,  0.0, 189.9,  5.2, 1.0, 0.0, 0.0, 1.13, 1.38, 0.60],
    'G': [-0.4,  0.0,  60.1,  9.0, 0.0, 0.0, 0.0, 0.57, 0.75, 1.56],
    'H': [-3.2,  0.5, 153.2, 10.4, 1.0, 1.0, 1.0, 1.00, 0.87, 0.95],
    'I': [ 4.5,  0.0, 166.7,  5.2, 0.0, 0.0, 0.0, 1.08, 1.60, 0.47],
    'K': [-3.9,  1.0, 168.6, 11.3, 0.0, 2.0, 0.0, 1.16, 0.74, 1.01],
    'L': [ 3.8,  0.0, 166.7,  4.9, 0.0, 0.0, 0.0, 1.21, 1.30, 0.59],
    'M': [ 1.9,  0.0, 162.9,  5.7, 0.0, 0.0, 0.0, 1.45, 1.05, 0.60],
    'N': [-3.5,  0.0, 114.1, 11.6, 0.0, 1.0, 1.0, 0.67, 0.89, 1.56],
    'P': [-1.6,  0.0, 112.7,  8.0, 0.0, 0.0, 0.0, 0.57, 0.55, 1.52],
    'Q': [-3.5,  0.0, 143.8, 10.5, 0.0, 1.0, 1.0, 1.11, 1.10, 0.98],
    'R': [-4.5,  1.0, 173.4, 10.5, 0.0, 3.0, 0.0, 0.98, 0.93, 0.95],
    'S': [-0.8,  0.0,  89.0,  9.2, 0.0, 1.0, 1.0, 0.77, 0.75, 1.43],
    'T': [-0.7,  0.0, 116.1,  8.6, 0.0, 1.0, 1.0, 0.83, 1.19, 0.96],
    'V': [ 4.2,  0.0, 140.0,  5.9, 0.0, 0.0, 0.0, 1.06, 1.70, 0.50],
    'W': [-0.9,  0.0, 227.8,  5.4, 1.0, 1.0, 0.0, 1.08, 1.37, 0.96],
    'Y': [-1.3,  0.0, 193.6,  6.2, 1.0, 1.0, 1.0, 0.69, 1.47, 1.14],
    'X': [ 0.0,  0.0, 138.0,  8.5, 0.0, 0.0, 0.0, 1.00, 1.00, 1.00],
}

def build_phys_table():
    rows = [[0.0] * 10] + [_RAW_PHYS[c] for c in AA_ORDER]
    t = torch.tensor(rows, dtype=torch.float32)
    valid = t[1:21]
    t[1:] = (t[1:] - valid.mean(0, keepdim=True)) / valid.std(0, keepdim=True).clamp_min(1e-6)
    t[0] = 0.0
    return t

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0, dropout: float = 0.08):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.A = nn.Linear(base.in_features, rank, bias=False)
        self.B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / rank
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        base_out = self.base(x.to(self.base.weight.dtype))
        lora_out = self.B(self.A(self.drop(x.to(self.A.weight.dtype)))) * self.scale
        return (base_out.float() + lora_out.float()).to(x.dtype)

class DeepESMLoRA(nn.Module):

    def __init__(self, esm_path: str, total_layers: int, start_layer: int, rank: int = 16,
                 alpha: float = 32.0, dropout: float = 0.08, freeze_fp16: bool = False):
        super().__init__()
        from transformers import EsmModel
        load_kw = dict(add_pooling_layer=False, local_files_only=True)
        if freeze_fp16:
            load_kw['torch_dtype'] = torch.float16
        full = EsmModel.from_pretrained(esm_path, **load_kw)
        assert len(full.encoder.layer) == total_layers, f'Expected {total_layers} layers, got {len(full.encoder.layer)}'
        self.layers = nn.ModuleList([full.encoder.layer[i] for i in range(start_layer, total_layers)])
        self.final_ln = full.encoder.emb_layer_norm_after
        rot = getattr(full, 'rotary_emb', None) or getattr(full.encoder, 'rotary_emb', None)
        if rot is None:
            for mod in full.modules():
                if 'Rotary' in type(mod).__name__ and mod not in set(self.layers.modules()):
                    rot = mod
                    break
        self.rotary_emb = rot
        del full

        self.requires_grad_(False)
        for layer in self.layers:
            att = layer.attention
            att.self.query = LoRALinear(att.self.query, rank=rank, alpha=alpha, dropout=dropout)
            att.self.key = LoRALinear(att.self.key, rank=rank, alpha=alpha, dropout=dropout)
            att.self.value = LoRALinear(att.self.value, rank=rank, alpha=alpha, dropout=dropout)
            att.output.dense = LoRALinear(att.output.dense, rank=rank, alpha=alpha, dropout=dropout)

    def _run_layers(self, h, tok_mask):
        B, T, _ = h.shape
        target_dt = self.final_ln.weight.dtype
        h = h.to(target_dt)
        neg_inf = -1e4 if h.dtype == torch.float16 else -1e9
        ext_mask = (1.0 - tok_mask[:, None, None, :].to(h.dtype)) * neg_inf
        layer_kwargs = {}
        if self.rotary_emb is not None:
            pos_ids = torch.arange(T, device=h.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
            try:
                pos_emb = self.rotary_emb(h, pos_ids)
            except TypeError:
                pos_emb = self.rotary_emb(h)
            layer_kwargs['position_embeddings'] = pos_emb
        for layer in self.layers:
            out = layer(h, attention_mask=ext_mask, **layer_kwargs)
            h = out[0] if isinstance(out, tuple) else out
        h = self.final_ln(h)
        if self.training:
            h = h + torch.randn_like(h) * 0.006
        return h

    def forward(self, h_in, tok_mask, center=None, seq_lens=None, already_win61: bool = False):
        assert not torch.is_inference_mode_enabled(), 'Never run under inference_mode'
        h = self._run_layers(h_in, tok_mask)
        if already_win61:
            return h * tok_mask.unsqueeze(-1).to(h.dtype)
        B, T, D = h.shape
        rel = torch.arange(-30, 31, device=h.device)
        pos = center[:, None] + rel[None, :]
        valid = (pos >= 0) & (pos < seq_lens[:, None])
        tok_idx = (pos + 1).clamp(0, T - 1)
        gathered = h.gather(1, tok_idx[:, :, None].expand(-1, -1, D))
        return gathered * valid.unsqueeze(-1).to(gathered.dtype)

class DeepT5LoRA(nn.Module):

    def __init__(self, t5_path: str, start_layer: int = 20, rank: int = 16, alpha: float = 32.0, dropout: float = 0.08):
        super().__init__()
        from transformers import T5EncoderModel
        full = T5EncoderModel.from_pretrained(t5_path, torch_dtype=torch.float16, local_files_only=True)
        assert len(full.encoder.block) == 24
        self.bias_attn = full.encoder.block[0].layer[0].SelfAttention
        self.blocks = nn.ModuleList([full.encoder.block[i] for i in range(start_layer, 24)])
        self.final_ln = full.encoder.final_layer_norm
        del full

        self.requires_grad_(False)
        for blk in self.blocks:
            sa = blk.layer[0].SelfAttention
            sa.q = LoRALinear(sa.q, rank=rank, alpha=alpha, dropout=dropout)
            sa.k = LoRALinear(sa.k, rank=rank, alpha=alpha, dropout=dropout)
            sa.v = LoRALinear(sa.v, rank=rank, alpha=alpha, dropout=dropout)
            sa.o = LoRALinear(sa.o, rank=rank, alpha=alpha, dropout=dropout)

        sig = inspect.signature(self.blocks[0].forward)
        self._has_pos_bias = 'position_bias' in sig.parameters

    def forward(self, h20, tok_mask, center, seq_lens):
        assert not torch.is_inference_mode_enabled(), 'Never run under inference_mode'
        B, T, D = h20.shape
        h = h20.to(self.final_ln.weight.dtype)
        neg_inf = -1e4 if h.dtype == torch.float16 else -1e9
        ext_mask = (1.0 - tok_mask[:, None, None, :].to(h.dtype)) * neg_inf
        pos_bias = None
        if self._has_pos_bias and hasattr(self.bias_attn, 'compute_bias'):
            try:
                rb = self.bias_attn.compute_bias(T, T, device=h.device)
            except TypeError:
                rb = self.bias_attn.compute_bias(T, T).to(h.device)
            pos_bias = rb.to(h.dtype) + ext_mask
        for blk in self.blocks:
            if pos_bias is not None:
                out = blk(h, attention_mask=ext_mask, position_bias=pos_bias)
            else:
                out = blk(h, attention_mask=ext_mask)
            h = out[0] if isinstance(out, tuple) else out
        h = self.final_ln(h)
        if self.training:
            h = h + torch.randn_like(h) * 0.006
        rel = torch.arange(-30, 31, device=h.device)
        pos = center[:, None] + rel[None, :]
        valid = (pos >= 0) & (pos < seq_lens[:, None])
        tok_idx = pos.clamp(0, T - 1)
        gathered = h.gather(1, tok_idx[:, :, None].expand(-1, -1, D))
        return gathered * valid.unsqueeze(-1).to(gathered.dtype)

class CSREPlusPlus(nn.Module):
    def __init__(self, d: int = 256):
        super().__init__()
        self.register_buffer('phys_table', build_phys_table())
        self.log_sigmas = nn.Parameter(torch.log(torch.tensor([2.0, 5.0, 12.0], dtype=torch.float32)))
        self.bio_mlp = nn.Sequential(nn.Linear(18, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.scale_mix = nn.Linear(3 * d, d)
        self.aa_emb = nn.Embedding(22, d, padding_idx=0)
        self.rel_pos = nn.Parameter(torch.randn(61, d) * 0.02)
        self.norm = nn.LayerNorm(d)

    def forward(self, aa61, struct8_61, mask61):
        phys = self.phys_table[aa61]
        bio = torch.cat([phys, struct8_61.float()], dim=-1)
        h = self.bio_mlp(bio)
        rel = torch.arange(61, device=aa61.device, dtype=torch.float32) - 30.0
        sigmas = self.log_sigmas.exp().clamp(0.5, 30.0)
        weights = torch.exp(-(rel[None, :] ** 2) / (2.0 * (sigmas[:, None] ** 2)))
        multi = torch.cat([h * weights[i][None, :, None] for i in range(3)], dim=-1)
        out = self.scale_mix(multi) + self.aa_emb(aa61) + self.rel_pos[None, :, :]
        return self.norm(out) * mask61.unsqueeze(-1).float()

class ContactGraphBiGRUBlock(nn.Module):
    def __init__(self, d: int = 256, heads: int = 8, dropout: float = 0.20, use_bigru: bool = True):
        super().__init__()
        self.d = d; self.heads = heads; self.dh = d // heads; self.use_bigru = use_bigru
        self.norm1 = nn.LayerNorm(d)
        self.convs = nn.ModuleList([nn.Conv1d(d, d // 4, k, padding=k // 2) for k in (3, 5, 7, 11)])
        self.conv_mix = nn.Linear(4 * (d // 4), d)
        if use_bigru:
            self.bigru = nn.GRU(d, d // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.gru_norm = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d)
        self.w_logc = nn.Parameter(torch.full((heads,), 0.25))
        self.w_c = nn.Parameter(torch.full((heads,), 1.0))
        self.w_dist = nn.Parameter(torch.full((heads,), 0.5))
        self.norm3 = nn.LayerNorm(d)
        self.ff_gate = nn.Linear(d, 2 * d)
        self.ff_val = nn.Linear(d, 2 * d)
        self.ff_out = nn.Linear(2 * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask61, c61):
        m = mask61.unsqueeze(-1).float()
        n1 = self.norm1(x) * m
        a = n1.transpose(1, 2)
        c_out = torch.cat([F.gelu(conv(a)) for conv in self.convs], dim=1).transpose(1, 2)
        if self.use_bigru:
            g_out, _ = self.bigru(n1.float())
            x = (x + self.drop(self.conv_mix(c_out)) + self.drop(self.gru_norm(g_out.to(x.dtype)))) * m
        else:
            x = (x + self.drop(self.conv_mix(c_out))) * m

        B, L, D = x.shape
        h_in = self.norm2(x)
        q, k, v = self.qkv(h_in).chunk(3, dim=-1)
        q = q.view(B, L, self.heads, self.dh).transpose(1, 2).float()
        k = k.view(B, L, self.heads, self.dh).transpose(1, 2).float()
        v = v.view(B, L, self.heads, self.dh).transpose(1, 2).float()
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        idx = torch.arange(L, device=x.device, dtype=torch.float32)
        rel_dist = (idx[:, None] - idx[None, :]).abs() / 30.0
        log_c = torch.log(c61.float().clamp_min(1e-3))
        geo_bias = (
            self.w_logc[None, :, None, None] * log_c[:, None, :, :]
            + self.w_c[None, :, None, None] * c61.float()[:, None, :, :]
            - F.softplus(self.w_dist)[None, :, None, None] * rel_dist[None, None, :, :]
        )
        scores = (scores + geo_bias).masked_fill(~mask61[:, None, None, :], -1e9)
        attn = self.drop(F.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D).to(x.dtype)
        x = (x + self.drop(self.o_proj(ctx))) * m

        f = self.norm3(x)
        ff = self.ff_out(self.drop(F.silu(self.ff_gate(f)) * self.ff_val(f)))
        return (x + self.drop(ff)) * m

class HyperbolicTaskExpert(nn.Module):
    def __init__(self, d: int = 256, extra_ctx_dim: int = 0, dropout: float = 0.30, n_msd: int = 5):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(0.15), nn.Linear(d // 2, d),
        )
        self.anchor = nn.Parameter(torch.randn(d) * 0.02)
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.geo_scale = nn.Parameter(torch.tensor(0.0))
        self.contact_scale = nn.Parameter(torch.tensor(0.5))
        self.seq_scale = nn.Parameter(torch.tensor(-0.5))
        self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
        self.extra_ctx_dim = extra_ctx_dim
        if extra_ctx_dim > 0:
            self.ctx_proj = nn.Sequential(nn.LayerNorm(extra_ctx_dim), nn.Dropout(0.25), nn.Linear(extra_ctx_dim, d), nn.GELU())
            in_head = 6 * d
        else:
            in_head = 5 * d
        self.pre_head = nn.Sequential(nn.LayerNorm(in_head), nn.Linear(in_head, d), nn.GELU())
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(n_msd)])
        self.fc = nn.Linear(d, 1)

    def forward(self, x, mask61, d_hyp, c_center, extra_ctx=None):
        m = mask61.unsqueeze(-1).float()
        x = (x + self.adapter(x)) * m
        ctr = x[:, 30]
        q_vec = ctr + self.anchor[None, :]
        q = self.q_proj(q_vec)
        rel = (torch.arange(61, device=x.device, dtype=torch.float32) - 30.0).abs() / 30.0
        s = (
            (self.k_proj(x) * q[:, None, :]).sum(-1).float() / math.sqrt(x.shape[-1])
            - F.softplus(self.geo_scale) * d_hyp
            + F.softplus(self.contact_scale) * c_center.float()
            - F.softplus(self.seq_scale) * rel[None, :]
        )
        w = s.masked_fill(~mask61, -1e9).softmax(-1).to(x.dtype)
        ctx = (w.unsqueeze(-1) * self.v_proj(x)).sum(1)
        g = self.gate(torch.cat([q_vec, ctx], dim=-1))
        fused = g * q_vec + (1.0 - g) * ctx

        r_abs = (torch.arange(61, device=x.device) - 30).abs()[None, :]
        m3 = mask61 & (r_abs <= 3)
        m7 = mask61 & (r_abs <= 7)
        p3 = (x * m3.unsqueeze(-1).float()).sum(1) / m3.sum(1, keepdim=True).clamp_min(1)
        p7 = (x * m7.unsqueeze(-1).float()).sum(1) / m7.sum(1, keepdim=True).clamp_min(1)
        p_mean = x.sum(1) / mask61.sum(1, keepdim=True).clamp_min(1)
        p_max = x.masked_fill(~mask61.unsqueeze(-1), -1e4).max(1).values

        parts = [fused, p3, p7, p_mean, p_max]
        if self.extra_ctx_dim > 0 and extra_ctx is not None:
            parts.append(self.ctx_proj(extra_ctx.float()))
        feat = self.pre_head(torch.cat(parts, dim=-1))
        return torch.stack([self.fc(dp(feat)) for dp in self.dropouts], dim=0).mean(0)

class CGDLHNetV9(nn.Module):

    def __init__(self, backbone_kind: str, backbone_path: str, n_tasks: int = 2, d: int = 256,
                 lora_rank: int = 16, token_mask_p: float = 0.0, extra_ctx_dim: int = 0,
                 already_win61: bool = False, use_bigru: bool = True, dropout: float = 0.20):
        super().__init__()
        self.backbone_kind = backbone_kind
        self.n_tasks = n_tasks
        self.token_mask_p = token_mask_p
        self.already_win61 = already_win61

        if backbone_kind == 'esm3b':
            self.lora_backbone = DeepESMLoRA(backbone_path, total_layers=36, start_layer=32, rank=lora_rank, alpha=2.0 * lora_rank, freeze_fp16=True)
            self.proj_main = nn.Sequential(nn.LayerNorm(2560), nn.Dropout(0.12), nn.Linear(2560, d), nn.GELU())
            self.proj_aux1 = nn.Sequential(nn.LayerNorm(1024), nn.Dropout(0.12), nn.Linear(1024, d), nn.GELU())
            self.proj_aux2 = None
            n_streams = 3
        elif backbone_kind == 'esm650':
            self.lora_backbone = DeepESMLoRA(backbone_path, total_layers=33, start_layer=28, rank=lora_rank, alpha=2.0 * lora_rank, freeze_fp16=False)
            self.proj_main = nn.Sequential(nn.LayerNorm(1280), nn.Dropout(0.12), nn.Linear(1280, d), nn.GELU())
            self.proj_aux1 = nn.Sequential(nn.LayerNorm(2560), nn.Dropout(0.12), nn.Linear(2560, d), nn.GELU())
            self.proj_aux2 = nn.Sequential(nn.LayerNorm(1024), nn.Dropout(0.12), nn.Linear(1024, d), nn.GELU())
            n_streams = 4
        elif backbone_kind == 't5':
            self.lora_backbone = DeepT5LoRA(backbone_path, start_layer=20, rank=lora_rank, alpha=2.0 * lora_rank)
            self.proj_main = nn.Sequential(nn.LayerNorm(1024), nn.Dropout(0.12), nn.Linear(1024, d), nn.GELU())
            self.proj_aux1 = nn.Sequential(nn.LayerNorm(2560), nn.Dropout(0.12), nn.Linear(2560, d), nn.GELU())
            self.proj_aux2 = None
            n_streams = 3
        else:
            raise ValueError(f'Unknown backbone_kind: {backbone_kind}')

        self.csre = CSREPlusPlus(d)
        self.fuse_gate = nn.Sequential(nn.Linear(n_streams * d, n_streams * d), nn.Sigmoid())
        self.fuse_proj = nn.Sequential(nn.Linear(n_streams * d, d), nn.LayerNorm(d), nn.GELU())
        self.blocks = nn.ModuleList([
            ContactGraphBiGRUBlock(d, heads=8, dropout=dropout, use_bigru=use_bigru),
            ContactGraphBiGRUBlock(d, heads=8, dropout=dropout, use_bigru=use_bigru),
        ])
        self.hyp_proj = nn.Linear(d, 48)
        self.log_c = nn.Parameter(torch.tensor(-1.0))
        self.experts = nn.ModuleList([
            HyperbolicTaskExpert(d, extra_ctx_dim=extra_ctx_dim, dropout=0.32 if n_tasks == 1 else 0.28)
            for _ in range(n_tasks)
        ])

    @staticmethod
    def _poincare_dist_to_center(h_euclid, log_c):
        c = F.softplus(log_c).clamp(1e-3, 1.0)
        z = h_euclid.float()
        norm = z.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        max_r = (0.92 / torch.sqrt(c))
        u = z * (torch.tanh(torch.sqrt(c) * norm) / (torch.sqrt(c) * norm)).clamp_max(1.0)
        u = u * torch.clamp(max_r / u.norm(dim=-1, keepdim=True).clamp_min(1e-6), max=1.0)
        v = u[:, 30:31, :]
        sq_uv = ((u - v) ** 2).sum(-1)
        sq_u = (u ** 2).sum(-1)
        sq_v = (v ** 2).sum(-1)
        arg = 1.0 + 2.0 * c * sq_uv / ((1.0 - c * sq_u).clamp_min(1e-4) * (1.0 - c * sq_v).clamp_min(1e-4))
        return torch.acosh(arg.clamp_min(1.0 + 1e-5)) / torch.sqrt(c)

    def forward(self, h_in, tok_mask, center, seq_lens, aux1_61, aux2_61, aa61, struct8_61, c61, mask61, extra_ctx=None):
        if self.backbone_kind == 't5':
            main_61 = self.lora_backbone(h_in, tok_mask, center, seq_lens)
        else:
            main_61 = self.lora_backbone(h_in, tok_mask, center, seq_lens, already_win61=self.already_win61)

        if self.training and self.token_mask_p > 0.0:
            drop_tok = (torch.rand(mask61.shape, device=mask61.device) < self.token_mask_p) & mask61
            drop_tok[:, 30] = False
            keep = (~drop_tok).unsqueeze(-1).to(main_61.dtype)
            main_61 = main_61 * keep
            aux1_61 = aux1_61 * keep
            if aux2_61 is not None:
                aux2_61 = aux2_61 * keep

        streams = [self.proj_main(main_61.float()), self.proj_aux1(aux1_61.float())]
        if self.proj_aux2 is not None and aux2_61 is not None:
            streams.append(self.proj_aux2(aux2_61.float()))
        streams.append(self.csre(aa61, struct8_61, mask61))

        cat = torch.cat(streams, dim=-1)
        x = self.fuse_proj(cat * self.fuse_gate(cat)) * mask61.unsqueeze(-1).float()
        for blk in self.blocks:
            x = blk(x, mask61, c61)

        d_hyp = self._poincare_dist_to_center(self.hyp_proj(x), self.log_c)
        c_center = c61[:, 30, :]
        logits = [exp(x, mask61, d_hyp, c_center, extra_ctx=extra_ctx) for exp in self.experts]
        return torch.cat(logits, dim=-1)

    def param_groups(self, lr_lora=5e-5, lr_head=2e-4, wd=0.02):
        lora_p, head_p = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith('lora_backbone.'):
                lora_p.append(p)
            else:
                head_p.append(p)
        return [
            {'params': lora_p, 'lr': lr_lora, 'weight_decay': wd * 0.5},
            {'params': head_p, 'lr': lr_head, 'weight_decay': wd},
        ]

class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.decay = decay
        self.shadow = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: nn.Module):
        backup = {}
        for n, p in model.named_parameters():
            if p.requires_grad:
                backup[n] = p.detach().clone()
                p.data.copy_(self.shadow[n].to(p.dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: dict):
        for n, p in model.named_parameters():
            if n in backup:
                p.data.copy_(backup[n])

    def state_dict_cpu(self):
        return {k: v.detach().cpu().half() for k, v in self.shadow.items()}

def _pairwise_rank_loss(lg, y, max_pairs=256):

    pos_s = lg[y > 0.5]
    neg_s = lg[y < 0.5]
    if pos_s.numel() == 0 or neg_s.numel() == 0:
        return lg.new_tensor(0.0)
    if pos_s.numel() > 32:
        pos_s = pos_s[torch.randperm(pos_s.numel(), device=lg.device)[:32]]
    if neg_s.numel() > 64:
        neg_s = neg_s[torch.randperm(neg_s.numel(), device=lg.device)[:64]]
    diff = pos_s[:, None] - neg_s[None, :]
    return F.softplus(-1.5 * diff).mean()

def v9_multitask_loss(logits, y, mask, pos_weights, task_weights, smooth=0.02, rank_w=0.12):
    total = logits.new_tensor(0.0)
    for t in range(logits.shape[1]):
        m = mask[:, t] > 0.5
        if not m.any():
            continue
        lg = logits[m, t].float()
        yt = y[m, t].float()
        y_sm = yt * (1.0 - smooth) + (1.0 - yt) * (smooth * 0.5)
        w = torch.where(yt > 0.5, lg.new_tensor(float(pos_weights[t])), lg.new_tensor(1.0))
        bce = (F.binary_cross_entropy_with_logits(lg, y_sm, reduction='none') * w).mean()
        rk = _pairwise_rank_loss(lg, yt) if rank_w > 0 else 0.0
        total = total + float(task_weights[t]) * (bce + rank_w * rk)
    return total

def v9_kac_loss(lg, y, pos_weight=2.0, smooth=0.02, rank_w=0.20):
    lg = lg.float().view(-1)
    y = y.float().view(-1)
    y_sm = y * (1.0 - smooth) + (1.0 - y) * (smooth * 0.5)
    w = torch.where(y > 0.5, lg.new_tensor(float(pos_weight)), lg.new_tensor(1.0))
    bce = (F.binary_cross_entropy_with_logits(lg, y_sm, reduction='none') * w).mean()
    return bce + rank_w * _pairwise_rank_loss(lg, y)

def symmetric_kl_loss(lg1, lg2, mask=None):
    p1 = torch.sigmoid(lg1.float()).clamp(1e-5, 1.0 - 1e-5)
    p2 = torch.sigmoid(lg2.float()).clamp(1e-5, 1.0 - 1e-5)
    kl12 = p1 * torch.log(p1 / p2) + (1.0 - p1) * torch.log((1.0 - p1) / (1.0 - p2))
    kl21 = p2 * torch.log(p2 / p1) + (1.0 - p2) * torch.log((1.0 - p2) / (1.0 - p1))
    kl = 0.5 * (kl12 + kl21)
    if mask is not None:
        m = mask.float()
        return (kl * m).sum() / m.sum().clamp_min(1.0)
    return kl.mean()
