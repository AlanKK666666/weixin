"""OrbitalFormer: Dynamic-Scale Physics-Biased Coalition Transformer.

Upgraded for strict dynamic node-count zero-shot generalization (arbitrary N, M, K):
  - Continuous rank projection (replaces fixed 16-slot embedding)
  - Dynamic coalition size normalization (soft_n / max(N, 1) instead of hardcoded / 10.0)
  - Blue-Defense Cross-Attention + Physics-Biased Transformer Encoder
  - Non-Autoregressive Iterative Soft-Coalition Refinement Decoder
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadBiasedAttention(nn.Module):
    """Multi-head attention with learned pairwise bias injection."""

    def __init__(self, d_model: int, n_heads: int = 4, pair_dim: int | None = None) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.pair_bias = (
            nn.Sequential(
                nn.Linear(pair_dim, n_heads * 2),
                nn.GELU(),
                nn.Linear(n_heads * 2, n_heads),
            )
            if pair_dim is not None
            else None
        )

    def forward(
        self,
        q_in: torch.Tensor,                      # (Lq, d)
        kv_in: torch.Tensor,                     # (Lk, d)
        pair_feats: torch.Tensor | None = None,  # (Lq, Lk, pair_dim)
        scalar_bias: torch.Tensor | None = None, # (Lq, Lk)
    ) -> torch.Tensor:
        Lq, Lk = q_in.size(0), kv_in.size(0)
        q = self.q_proj(q_in).view(Lq, self.n_heads, self.d_head).transpose(0, 1)
        k = self.k_proj(kv_in).view(Lk, self.n_heads, self.d_head).transpose(0, 1)
        v = self.v_proj(kv_in).view(Lk, self.n_heads, self.d_head).transpose(0, 1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if self.pair_bias is not None and pair_feats is not None:
            scores = scores + self.pair_bias(pair_feats).permute(2, 0, 1)
        if scalar_bias is not None:
            scores = scores + scalar_bias.unsqueeze(0)

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(0, 1).contiguous().view(Lq, self.d_model)
        return self.o_proj(out)


class OrbitalEncoderBlock(nn.Module):
    """Physics-Biased Orbital Transformer block: Red-Red Self-Attn + Red<->HVT Cross-Attn."""

    def __init__(self, d_model: int, n_heads: int, pair_dim: int, rr_dim: int) -> None:
        super().__init__()
        self.rr_attn = MultiHeadBiasedAttention(d_model, n_heads, pair_dim=rr_dim)
        self.rr_ln = nn.LayerNorm(d_model)

        self.rh_attn = MultiHeadBiasedAttention(d_model, n_heads, pair_dim=pair_dim)
        self.rh_ln = nn.LayerNorm(d_model)
        self.red_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.red_ffn_ln = nn.LayerNorm(d_model)

        self.hr_attn = MultiHeadBiasedAttention(d_model, n_heads, pair_dim=pair_dim)
        self.hr_ln = nn.LayerNorm(d_model)
        self.hvt_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.hvt_ffn_ln = nn.LayerNorm(d_model)

    def forward(
        self,
        h_red: torch.Tensor,
        h_hvt: torch.Tensor,
        pair_feats: torch.Tensor,
        rr_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_red = self.rr_ln(h_red + self.rr_attn(h_red, h_red, pair_feats=rr_feats))
        h_red = self.rh_ln(h_red + self.rh_attn(h_red, h_hvt, pair_feats=pair_feats))
        h_red = self.red_ffn_ln(h_red + self.red_ffn(h_red))

        pair_t = pair_feats.transpose(0, 1)
        h_hvt = self.hr_ln(h_hvt + self.hr_attn(h_hvt, h_red, pair_feats=pair_t))
        h_hvt = self.hvt_ffn_ln(h_hvt + self.hvt_ffn(h_hvt))
        return h_red, h_hvt


class SoftCoalitionRefinementLayer(nn.Module):
    """Differentiable joint coalition feedback step (scale-invariant over arbitrary N, M)."""

    def __init__(self, d_model: int, pair_dim: int) -> None:
        super().__init__()
        self.hvt_coalition_upd = nn.Sequential(
            nn.Linear(2 * d_model + 4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.hvt_ln = nn.LayerNorm(d_model)
        self.red_feedback_upd = nn.Sequential(
            nn.Linear(2 * d_model + 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.red_ln = nn.LayerNorm(d_model)
        self.delta_scorer = nn.Sequential(
            nn.Linear(2 * d_model + pair_dim + 4, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        logits: torch.Tensor,        # (N, M)
        valid_mask: torch.Tensor,    # (N, M) bool
        h_red: torch.Tensor,         # (N, d)
        h_hvt: torch.Tensor,         # (M, d)
        pair_feats: torch.Tensor,    # (N, M, pair_dim)
        t_eff_norm: torch.Tensor,    # (N, M)
        def_strength: torch.Tensor,  # (M,)
        hvt_value: torch.Tensor,     # (M,)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N, M = logits.shape
        n_scale = float(max(N, 1))
        masked_logits = logits.masked_fill(~valid_mask, -1e9)
        probs = F.softmax(masked_logits, dim=-1)  # (N, M)

        soft_n = probs.sum(dim=0)                                   # (M,)
        soft_n_frac = soft_n / n_scale                              # dynamic N normalization
        denom = soft_n.clamp(min=1e-4)
        soft_t_mean = (probs * t_eff_norm).sum(dim=0) / denom
        soft_t_var = (probs * (t_eff_norm - soft_t_mean.unsqueeze(0)) ** 2).sum(dim=0) / denom
        soft_t_std = torch.sqrt(soft_t_var.clamp(min=1e-6)) * torch.clamp(soft_n - 0.5, 0.0, 1.0)
        sat_cue = hvt_value * (1.0 + 0.5 * def_strength) / (1.0 + soft_n / (1.0 + 0.5 * def_strength))

        pooled_red = torch.matmul(probs.transpose(0, 1), h_red) / denom.unsqueeze(-1)
        coal_stats = torch.stack([soft_n_frac, soft_t_mean, soft_t_std, sat_cue], dim=-1)

        h_hvt_new = self.hvt_ln(
            h_hvt + self.hvt_coalition_upd(torch.cat([h_hvt, pooled_red, coal_stats], dim=-1))
        )

        exp_hvt_emb = torch.matmul(probs, h_hvt_new)
        exp_n = torch.matmul(probs, soft_n_frac.unsqueeze(-1))
        exp_std = torch.matmul(probs, soft_t_std.unsqueeze(-1))
        h_red_new = self.red_ln(
            h_red + self.red_feedback_upd(torch.cat([h_red, exp_hvt_emb, exp_n, exp_std], dim=-1))
        )

        hr_exp = h_red_new.unsqueeze(1).expand(N, M, -1)
        hh_exp = h_hvt_new.unsqueeze(0).expand(N, M, -1)
        t_diff = torch.abs(t_eff_norm - soft_t_mean.unsqueeze(0))
        pair_coal = torch.stack(
            [
                probs,
                soft_n_frac.unsqueeze(0).expand(N, M),
                sat_cue.unsqueeze(0).expand(N, M),
                t_diff,
            ],
            dim=-1,
        )
        delta_z = self.delta_scorer(
            torch.cat([hr_exp, hh_exp, pair_feats, pair_coal], dim=-1)
        ).squeeze(-1)

        new_logits = (logits + delta_z).masked_fill(~valid_mask, -1e9)
        return new_logits, h_red_new, h_hvt_new


class OrbitalFormer(nn.Module):
    """Dynamic-Scale Physics-Biased Coalition Transformer (supports any N, M, K)."""

    def __init__(
        self,
        red_dim: int = 10,
        hvt_dim: int = 10,
        def_dim: int = 7,
        pair_dim: int = 8,
        rr_dim: int = 2,
        d_model: int = 64,
        n_heads: int = 4,
        num_encoder_layers: int = 2,
        num_refine_steps: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_refine_steps = num_refine_steps

        self.red_in = nn.Sequential(nn.Linear(red_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        # Continuous rank projection: zero upper bound on N (replaces fixed Embedding(16))
        self.rank_proj = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.hvt_in = nn.Sequential(nn.Linear(hvt_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.def_in = nn.Sequential(nn.Linear(def_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        self.hd_attn = MultiHeadBiasedAttention(d_model, n_heads=n_heads, pair_dim=None)
        self.hd_ln = nn.LayerNorm(d_model)

        self.encoder_layers = nn.ModuleList(
            [OrbitalEncoderBlock(d_model, n_heads, pair_dim, rr_dim) for _ in range(num_encoder_layers)]
        )
        self.init_scorer = nn.Sequential(
            nn.Linear(2 * d_model + pair_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.refine_layers = nn.ModuleList(
            [SoftCoalitionRefinementLayer(d_model, pair_dim) for _ in range(num_refine_steps)]
        )

    def forward(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return masked joint assignment logits of shape (N, M) for any N >= 1, M >= 1."""
        N = inp["red_feats"].size(0)
        min_c = inp["red_feats"][:, 9]
        order = torch.argsort(min_c)
        ranks = torch.empty_like(order, dtype=torch.float32)
        ranks[order] = torch.arange(N, device=order.device, dtype=torch.float32)
        rank_norm = ranks / max(N - 1, 1)
        rank_feat = torch.stack([rank_norm, 1.0 - rank_norm], dim=-1)  # (N, 2)

        h_red = self.red_in(inp["red_feats"]) + 0.15 * self.rank_proj(rank_feat)
        h_hvt = self.hvt_in(inp["hvt_feats"])
        h_def = self.def_in(inp["def_feats"])
        hd_bias = inp["hd_bias"] * 3.0

        h_hvt = self.hd_ln(h_hvt + self.hd_attn(h_hvt, h_def, scalar_bias=hd_bias))

        pair_feats = inp["pair_feats"]
        rr_feats = inp["rr_feats"]
        for enc in self.encoder_layers:
            h_red, h_hvt = enc(h_red, h_hvt, pair_feats, rr_feats)

        M = h_hvt.size(0)
        valid_mask = inp["valid_mask"]
        init_in = torch.cat(
            [
                h_red.unsqueeze(1).expand(N, M, -1),
                h_hvt.unsqueeze(0).expand(N, M, -1),
                pair_feats,
            ],
            dim=-1,
        )
        logits = self.init_scorer(init_in).squeeze(-1).masked_fill(~valid_mask, -1e9)

        for ref in self.refine_layers:
            logits, h_red, h_hvt = ref(
                logits,
                valid_mask,
                h_red,
                h_hvt,
                pair_feats,
                inp["t_eff_norm"],
                inp["def_strength"],
                inp["hvt_value"],
            )
        return logits
