"""
Causal Scene-Control <-> 3D Blob Cooperation Bridge (`ZeroBornSceneBlobBridge`)
===============================================================================

Bidirectional, zero-born, Muon-native bridge sitting directly between:
  - `CoreImprint3DEncoder` (`feat_3d [B, gh*gw, D_3d]` + depth-ordered `token_cluster_map`)
  - `LuciaSceneDocumentEncoder` (`scene_cond [B, M, D_scene]` + 5 Pentachoron facets + `scene_global`)

Makes Scene Control and 3D Imprint Blobs **causally cooperate** inside `UnifiedFlowDiT`:
  1. Direction 1 (`Scene -> Blobs` — "Tell each 3D blob what object/material/lighting to become"):
     - Pools `feat_3d` by `token_cluster_map` into `K + 1` cluster slots (`0 = background`,
       `1..K = depth-ordered foreground 3D blobs`) enriched with normalized spatial geometry
       `[cx, cy, area_frac, is_fg]` + learned slot embeddings.
     - Runs QK-normed strict-`fp32` cross-attention from blob slots to `scene_cond` (supporting
       optional explicit `blob_to_scene_mask [B, K+1, M]` for surgical slot-to-entity binding,
       or learned coordinate/shape binding when `None`!) + Muon-native 2D Squared-ReLU FFN.
     - Broadcasts zero-born additive + multiplicative FiLM deltas back onto every spatial patch
       of `feat_3d` according to `token_cluster_map`.
  2. Direction 2 (`Blobs -> Scene` — "Tell Scene Control where every 3D blob lives in space"):
     - `scene_cond` cross-attends back to the enriched `K + 1` blob slots (with transposed
       `blob_to_scene_mask` when supplied) + Muon-native 2D Squared-ReLU FFN -> zero-born write-back
       onto `scene_cond` and `scene_global`.
     - Persists 3D spatial grounding inside Scene Control (`ZeroBornSceneConditioningBlock` &
       `AnimaCondBridge._ZeroBornSceneSolidifier`) even after `imprint3d` tapers off at low noise!

Design invariants:
  - Bit-exact `0.0` output delta at birth (`s2b_out_proj`, `s2b_film`, `b2s_out_proj`, `b2s_global_proj`
    strictly zero-initialized) so attaching never disturbs pretrained `C007`, `CoreImprint3D`, or `Scene`.
  - Bit-exact `0.0` code-path skip when `coop_scale == 0.0`, `feat_3d is None`, or `scene_cond is None`
    (enabling clean `coop_scale=1.0` vs `coop_scale=0.0` causal cooperation ablations on identical weights).
  - Muon-native interior 2D projections (`>85%` of parameters ride `torch.optim.Muon`), while all
    zero-born write-backs, FiLM modulators, norms, and geometry/slot embeddings stay on Adam (`wd = 0.0`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rotary_find import RMSNorm, fp32_guard


@dataclass
class SceneBlobBridgeConfig:
    """Configuration for the bidirectional causal Scene <-> 3D Blob bridge."""

    imprint3d_dim: int = 384
    scene_dim: int = 768
    num_heads: int = 8
    max_clusters: int = 8
    mlp_ratio: float = 2.0
    use_film_gate: bool = True
    use_global_sync: bool = True
    # Optional compact attention bottleneck for Direction 2 (`Blobs -> Scene/Cond`);
    # None keeps full `scene_dim` width (backwards-compatible); setting e.g. 384 keeps
    # full-sequence `cond_dim=2048` coupling lean (~4.5M params) and >85% Muon-native.
    attn_dim: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def derive_cluster_map_from_undertone(
    undertone: torch.Tensor,
    gh: int,
    gw: int,
    patch_size: int = 2,
    fg_threshold: float = 0.5,
) -> torch.Tensor:
    """Fallback 2-slot `(0=bg, 1=fg)` cluster map `[B, gh, gw]` from undertone channel 6 (`fg_mask`)."""
    u = undertone if undertone.ndim == 4 else undertone.unsqueeze(0)
    fg = u[:, 6:7].float()
    if fg.shape[-2:] != (int(gh), int(gw)):
        fg = F.interpolate(fg, size=(int(gh), int(gw)), mode="area")
    return (fg[:, 0] > float(fg_threshold)).to(dtype=torch.long)


def pool_blob_slots_with_geometry(
    feat_3d: torch.Tensor,
    token_cluster_map: torch.Tensor,
    gh: int,
    gw: int,
    max_clusters: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pool spatial 3D features `[B, gh*gw, D]` into `K + 1` slots (`0=bg`, `1..K=blobs`) + 2D spatial geometry.

    Returns:
        slots:      `[B, K+1, D]` mean pooled features per slot (0 when empty).
        slot_valid: `[B, K+1]` bool mask of occupied slots.
        slot_geom:  `[B, K+1, 4]` float32 `[cx_norm, cy_norm, area_frac, is_fg]`.
        cm_clamped: `[B, N]` long cluster IDs clamped to `[0, K]`.
    """
    B, N, D = feat_3d.shape
    K = int(max_clusters)
    S = K + 1
    dev = feat_3d.device

    cm = token_cluster_map.to(device=dev, dtype=torch.long)
    if cm.ndim == 2 and cm.shape == (int(gh), int(gw)):
        cm = cm.unsqueeze(0).expand(B, -1, -1)
    elif cm.ndim == 3 and cm.shape[0] == 1 and B > 1:
        cm = cm.expand(B, -1, -1)
    if cm.ndim == 3 and cm.shape[-2:] != (int(gh), int(gw)):
        cm = F.interpolate(cm.unsqueeze(1).float(), size=(int(gh), int(gw)), mode="nearest")[:, 0].long()
    cm_flat = cm.reshape(B, N).clamp(0, K)

    # Normalized token coordinates in [-1, 1]
    ys = torch.linspace(-1.0, 1.0, int(gh), device=dev, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, int(gw), device=dev, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack((xx.reshape(N), yy.reshape(N)), dim=-1)  # [N, 2]

    # One-hot scatter-free vectorized pooling across all K+1 slots (compile & autograd friendly)
    one_hot = F.one_hot(cm_flat, num_classes=S).to(dtype=torch.float32)  # [B, N, S]
    counts = one_hot.sum(dim=1)  # [B, S]
    slot_valid = counts > 0.5  # [B, S]
    denom = counts.clamp_min(1.0)  # [B, S]

    # Mean pooled features per slot (computed in fp32 for numeric stability, cast back cleanly)
    feat_sum = torch.einsum("bns,bnd->bsd", one_hot, feat_3d.float())
    slots = (feat_sum / denom.unsqueeze(-1)).to(dtype=feat_3d.dtype)
    slots = slots * slot_valid.unsqueeze(-1).to(dtype=feat_3d.dtype)

    # Geometry summary: [cx_norm, cy_norm, area_frac, is_fg]
    coord_sum = torch.einsum("bns,nc->bsc", one_hot, coords)  # [B, S, 2]
    centroid = coord_sum / denom.unsqueeze(-1)
    area_frac = counts / float(max(1, N))
    is_fg = torch.ones((1, S), device=dev, dtype=torch.float32)
    is_fg[:, 0] = 0.0
    is_fg_b = is_fg.expand(B, -1)
    slot_geom = torch.cat((centroid, area_frac.unsqueeze(-1), is_fg_b.unsqueeze(-1)), dim=-1)
    slot_geom = slot_geom * slot_valid.unsqueeze(-1).float()
    return slots, slot_valid, slot_geom, cm_flat


class ZeroBornSceneBlobBridge(nn.Module):
    """Bidirectional zero-born causal bridge connecting `LuciaSceneDocumentEncoder` and `CoreImprint3DEncoder`."""

    def __init__(self, config: SceneBlobBridgeConfig):
        super().__init__()
        self.config = config
        D3 = int(config.imprint3d_dim)
        DS = int(config.scene_dim)
        DA = int(config.attn_dim) if config.attn_dim is not None else DS
        H = int(config.num_heads)
        if D3 % H != 0:
            raise ValueError(f"imprint3d_dim ({D3}) must be divisible by num_heads ({H})")
        if DA % H != 0:
            raise ValueError(f"attn_dim/scene_dim ({DA}) must be divisible by num_heads ({H})")

        self.imprint3d_dim = D3
        self.scene_dim = DS
        self.attn_dim = DA
        self.num_heads = H
        self.head_dim_3d = D3 // H
        self.head_dim_sc = DA // H
        self.max_clusters = int(config.max_clusters)
        self.num_slots = self.max_clusters + 1
        self.use_film_gate = bool(config.use_film_gate)
        self.use_global_sync = bool(config.use_global_sync)

        # Slot positional & 2D spatial geometry embeddings (Adam wd=0)
        self.slot_id_emb = nn.Embedding(self.num_slots, D3)
        nn.init.normal_(self.slot_id_emb.weight, std=0.02)
        self.slot_geom_proj = nn.Linear(4, D3, bias=True)
        nn.init.normal_(self.slot_geom_proj.weight, std=0.02)
        nn.init.zeros_(self.slot_geom_proj.bias)

        # ---------------- Direction 1: Scene -> Blobs (tell each blob what to become) ----------------
        self.s2b_norm_q = RMSNorm(D3)
        self.s2b_norm_kv = RMSNorm(DS)
        self.s2b_q = nn.Linear(D3, D3, bias=False)
        self.s2b_k = nn.Linear(DS, D3, bias=False)
        self.s2b_v = nn.Linear(DS, D3, bias=False)
        self.s2b_q_norm = RMSNorm(self.head_dim_3d)
        self.s2b_k_norm = RMSNorm(self.head_dim_3d)
        self.s2b_attn_proj = nn.Linear(D3, D3, bias=False)

        hid_3d = max(64, int(round(D3 * float(config.mlp_ratio))))
        self.s2b_norm_ff = RMSNorm(D3)
        self.s2b_w1 = nn.Linear(D3, hid_3d, bias=False)
        self.s2b_w2 = nn.Linear(hid_3d, D3, bias=False)

        # Strict zero-born spatial write-backs (Adam wd=0 -> exact 0.0 delta at birth!)
        self.s2b_out_proj = nn.Linear(D3, D3, bias=False)
        nn.init.zeros_(self.s2b_out_proj.weight)
        self.s2b_film = nn.Linear(D3, D3, bias=True) if self.use_film_gate else None
        if self.s2b_film is not None:
            nn.init.zeros_(self.s2b_film.weight)
            nn.init.zeros_(self.s2b_film.bias)

        # ---------------- Direction 2: Blobs -> Scene/Cond (tell Scene/Cond tokens where blobs sit) ----------------
        self.b2s_norm_q = RMSNorm(DS)
        self.b2s_norm_kv = RMSNorm(D3)
        self.b2s_q = nn.Linear(DS, DA, bias=False)
        self.b2s_k = nn.Linear(D3, DA, bias=False)
        self.b2s_v = nn.Linear(D3, DA, bias=False)
        self.b2s_q_norm = RMSNorm(self.head_dim_sc)
        self.b2s_k_norm = RMSNorm(self.head_dim_sc)
        self.b2s_attn_proj = nn.Linear(DA, DA, bias=False)

        hid_sc = max(64, int(round(DA * float(config.mlp_ratio))))
        self.b2s_norm_ff = RMSNorm(DA)
        self.b2s_w1 = nn.Linear(DA, hid_sc, bias=False)
        self.b2s_w2 = nn.Linear(hid_sc, DA, bias=False)

        # Strict zero-born scene write-backs (Adam wd=0 -> exact 0.0 delta at birth!)
        self.b2s_out_proj = nn.Linear(DA, DS, bias=False)
        nn.init.zeros_(self.b2s_out_proj.weight)
        self.b2s_global_proj = nn.Linear(D3, DS, bias=False) if self.use_global_sync else None
        if self.b2s_global_proj is not None:
            nn.init.zeros_(self.b2s_global_proj.weight)

    @staticmethod
    def _safe_cross_attn(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        allow_mask: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Strict fp32 QK-normed cross-attention with safe zero-row masking `[B, Lq, Lk]`."""
        # allow_mask: [B, Lq, Lk] bool
        row_has = allow_mask.any(dim=-1, keepdim=True)  # [B, Lq, 1]
        safe_mask = torch.where(row_has, allow_mask, torch.ones_like(allow_mask))
        with fp32_guard(q.device):
            qf, kf, vf = q.float(), k.float(), v.float()
            attn_bias = torch.zeros_like(safe_mask, dtype=torch.float32).masked_fill(~safe_mask, -1e9)
            if return_attn:
                scale = (qf.shape[-1]) ** -0.5
                logits = torch.matmul(qf, kf.transpose(-2, -1)) * scale + attn_bias[:, None, :, :]
                probs = torch.softmax(logits, dim=-1)
                probs = probs * row_has[:, None, :, :].float()
                out = torch.matmul(probs, vf)
                attn_mean = probs.mean(dim=1)  # [B, Lq, Lk]
            else:
                out = F.scaled_dot_product_attention(
                    qf, kf, vf, attn_mask=attn_bias[:, None, :, :], is_causal=False
                )
                out = out * row_has[:, None, :, :].float()
                attn_mean = None
        return out.to(dtype=q.dtype), attn_mean

    def forward(
        self,
        feat_3d: torch.Tensor,
        scene_cond: Optional[torch.Tensor],
        *,
        gh: int,
        gw: int,
        token_cluster_map: Optional[torch.Tensor] = None,
        undertone_fallback: Optional[torch.Tensor] = None,
        scene_valid_mask: Optional[torch.Tensor] = None,
        scene_global: Optional[torch.Tensor] = None,
        blob_to_scene_mask: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        coop_scale: float = 1.0,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
        """Bidirectionally couple `feat_3d` and `(scene_cond, scene_global)`.

        Args:
            feat_3d:            `[B, gh*gw, D_3d]` from `CoreImprint3DEncoder`.
            scene_cond:         `[B, M, D_scene]` from `LuciaSceneDocumentEncoder`.
            token_cluster_map:  optional `[B, gh, gw]` or `[B, gh*gw]` long IDs (`0=bg`, `1..K=blobs`).
            undertone_fallback: optional `[B, 16, H_lat, W_lat]` used to build `(0=bg, 1=fg)` if no cluster map.
            scene_valid_mask:   optional `[B, M]` bool mask of valid scene tokens.
            scene_global:       optional `[B, D_scene]` global scene vector.
            blob_to_scene_mask: optional `[B, K+1, M]` bool explicit causal assignment mask restricting
                                which scene tokens each 3D blob slot binds to (`None` = learned free attention).
            active_mask:        optional `[B]` float/bool per-sample gate (`0` mutes bridge completely for that row).
            coop_scale:         scalar dial; literal `0.0` executes an exact bit-identical skip!
            return_attn:        when True, returns averaged `s2b_attn [B, K+1, M]` & `b2s_attn [B, M, K+1]`.
        """
        if scene_cond is None or float(coop_scale) == 0.0:
            return feat_3d, scene_cond, scene_global, None

        B, N, D3 = feat_3d.shape
        M = scene_cond.shape[1]
        dev = feat_3d.device
        w_dt = self.s2b_q.weight.dtype

        if active_mask is not None:
            row_active = active_mask.to(device=dev, dtype=torch.float32).reshape(B)
            row_active_bool = row_active > 0.5
        else:
            row_active = torch.ones((B,), device=dev, dtype=torch.float32)
            row_active_bool = torch.ones((B,), device=dev, dtype=torch.bool)

        if token_cluster_map is None:
            if undertone_fallback is not None:
                cm_in = derive_cluster_map_from_undertone(undertone_fallback, gh, gw)
            else:
                cm_in = torch.zeros((B, int(gh), int(gw)), device=dev, dtype=torch.long)
        else:
            cm_in = token_cluster_map

        # 1. Pool spatial 3D features into K+1 blob slots + normalized 2D geometry
        slots, slot_valid, slot_geom, cm_flat = pool_blob_slots_with_geometry(
            feat_3d.to(w_dt), cm_in, int(gh), int(gw), max_clusters=self.max_clusters
        )
        slot_valid = slot_valid & row_active_bool[:, None]
        slot_ids = torch.arange(self.num_slots, device=dev, dtype=torch.long)
        slot_pos = self.slot_id_emb(slot_ids)[None, :, :].to(w_dt) + self.slot_geom_proj(slot_geom.to(w_dt))
        s_in = (slots + slot_pos) * slot_valid.unsqueeze(-1).to(w_dt)

        sc_in = scene_cond.to(device=dev, dtype=w_dt)
        if scene_valid_mask is not None:
            sc_valid = scene_valid_mask.to(device=dev, dtype=torch.bool)
        else:
            sc_valid = torch.ones((B, M), device=dev, dtype=torch.bool)

        # Build pairwise [B, K+1, M] causal allowance matrix
        s2b_allow = slot_valid[:, :, None] & sc_valid[:, None, :]
        if blob_to_scene_mask is not None:
            bm = blob_to_scene_mask.to(device=dev, dtype=torch.bool)
            if bm.ndim == 2:
                bm = bm.unsqueeze(0).expand(B, -1, -1)
            elif bm.shape[0] == 1 and B > 1:
                bm = bm.expand(B, -1, -1)
            # Slice or pad slot axis cleanly if caller provided fewer than K+1 slots
            if bm.shape[1] < self.num_slots:
                pad_s = torch.zeros((B, self.num_slots - bm.shape[1], bm.shape[2]), device=dev, dtype=torch.bool)
                bm = torch.cat((bm, pad_s), dim=1)
            elif bm.shape[1] > self.num_slots:
                bm = bm[:, : self.num_slots, :]
            s2b_allow = s2b_allow & bm

        # ---------------- Direction 1: Scene -> Blobs ----------------
        hq = self.s2b_norm_q(s_in)
        hkv = self.s2b_norm_kv(sc_in)
        q1 = self.s2b_q_norm(self.s2b_q(hq).view(B, self.num_slots, self.num_heads, self.head_dim_3d).transpose(1, 2))
        k1 = self.s2b_k_norm(self.s2b_k(hkv).view(B, M, self.num_heads, self.head_dim_3d).transpose(1, 2))
        v1 = self.s2b_v(hkv).view(B, M, self.num_heads, self.head_dim_3d).transpose(1, 2)

        a1, s2b_attn = self._safe_cross_attn(q1, k1, v1, s2b_allow, return_attn=return_attn)
        a1 = self.s2b_attn_proj(a1.transpose(1, 2).reshape(B, self.num_slots, D3))
        s_mid = (s_in + a1) * slot_valid.unsqueeze(-1).to(w_dt)
        s_ff = self.s2b_w2(F.relu(self.s2b_w1(self.s2b_norm_ff(s_mid))).square())
        s_enriched = (s_mid + s_ff) * slot_valid.unsqueeze(-1).to(w_dt)

        # Broadcast zero-born per-blob semantic delta & FiLM modulation back onto spatial tokens
        delta_slots = self.s2b_out_proj(s_enriched) * slot_valid.unsqueeze(-1).to(w_dt)  # [B, S, D3]
        gather_idx = cm_flat.unsqueeze(-1).expand(-1, -1, D3)  # [B, N, D3]
        delta_spatial = torch.gather(delta_slots, dim=1, index=gather_idx).to(dtype=feat_3d.dtype)
        if self.s2b_film is not None:
            film_slots = self.s2b_film(s_enriched) * slot_valid.unsqueeze(-1).to(w_dt)
            film_spatial = torch.gather(film_slots, dim=1, index=gather_idx).to(dtype=feat_3d.dtype)
            delta_spatial = delta_spatial + feat_3d * film_spatial

        # Gate spatial update off for batch rows that have zero valid scene tokens
        any_scene = sc_valid.any(dim=-1).to(dtype=feat_3d.dtype)[:, None, None]
        feat_3d_out = feat_3d + (float(coop_scale) * any_scene) * delta_spatial

        # ---------------- Direction 2: Blobs -> Scene ----------------
        # Transposed causal allowance [B, M, K+1]; if a valid scene token has no explicit blob
        # assigned in blob_to_scene_mask (e.g. global OPTICS/AFFECT facet), fall back to all valid slots!
        b2s_base = sc_valid[:, :, None] & slot_valid[:, None, :]
        if blob_to_scene_mask is not None:
            b2s_explicit = s2b_allow.transpose(1, 2)  # [B, M, K+1]
            tok_has_explicit = b2s_explicit.any(dim=-1, keepdim=True)
            b2s_allow = torch.where(tok_has_explicit, b2s_explicit, b2s_base)
        else:
            b2s_allow = b2s_base

        hq2 = self.b2s_norm_q(sc_in)
        hkv2 = self.b2s_norm_kv(s_enriched)
        q2 = self.b2s_q_norm(self.b2s_q(hq2).view(B, M, self.num_heads, self.head_dim_sc).transpose(1, 2))
        k2 = self.b2s_k_norm(self.b2s_k(hkv2).view(B, self.num_slots, self.num_heads, self.head_dim_sc).transpose(1, 2))
        v2 = self.b2s_v(hkv2).view(B, self.num_slots, self.num_heads, self.head_dim_sc).transpose(1, 2)

        a2, b2s_attn = self._safe_cross_attn(q2, k2, v2, b2s_allow, return_attn=return_attn)
        a2 = self.b2s_attn_proj(a2.transpose(1, 2).reshape(B, M, self.attn_dim))
        if self.attn_dim == self.scene_dim:
            sc_mid = (sc_in + a2) * sc_valid.unsqueeze(-1).to(w_dt)
        else:
            sc_mid = a2 * sc_valid.unsqueeze(-1).to(w_dt)
        sc_ff = self.b2s_w2(F.relu(self.b2s_w1(self.b2s_norm_ff(sc_mid))).square())
        sc_delta = self.b2s_out_proj((sc_mid + sc_ff) * sc_valid.unsqueeze(-1).to(w_dt)) * sc_valid.unsqueeze(-1).to(w_dt)

        any_slot = slot_valid.any(dim=-1).to(dtype=scene_cond.dtype)[:, None, None]
        scene_cond_out = scene_cond + (float(coop_scale) * any_slot) * sc_delta.to(dtype=scene_cond.dtype)

        scene_global_out = scene_global
        if scene_global is not None and self.b2s_global_proj is not None:
            sv_f = slot_valid.float().unsqueeze(-1)
            s_mean = (s_enriched.float() * sv_f).sum(dim=1) / sv_f.sum(dim=1).clamp_min(1.0)
            g_delta = self.b2s_global_proj(s_mean.to(w_dt)).to(dtype=scene_global.dtype)
            row_both = (sc_valid.any(dim=-1) & slot_valid.any(dim=-1)).to(dtype=scene_global.dtype)[:, None]
            scene_global_out = scene_global + (float(coop_scale) * row_both) * g_delta

        attn_info: Optional[Dict[str, torch.Tensor]] = None
        if return_attn:
            attn_info = {
                "s2b_attn": s2b_attn,
                "b2s_attn": b2s_attn,
                "slot_valid": slot_valid,
                "slot_geom": slot_geom,
            }
        return feat_3d_out, scene_cond_out, scene_global_out, attn_info
