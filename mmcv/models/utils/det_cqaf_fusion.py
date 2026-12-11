import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy.optimize import linear_sum_assignment
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


class DET_CQAF_Module(nn.Module):

    def __init__(
        self,
        det_embed_dim=256,
        vlm_embed_dim=4096,
        vlm_inner_dim=2048,
        tau=2.0,
        match_thresh=2.0,
        n_extra=300,
    ):
        super().__init__()
        self.det_embed_dim = det_embed_dim
        self.vlm_embed_dim = vlm_embed_dim
        self.vlm_inner_dim = vlm_inner_dim
        self.match_thresh = float(match_thresh)
        self.n_extra = int(n_extra)
        self.register_buffer('tau', torch.tensor(float(tau)))

        self.cross_agent_align = nn.Linear(det_embed_dim + 9, det_embed_dim)

        self.geo_encoder = nn.Linear(3, det_embed_dim)

        self.domain_adapt_mlp = nn.Sequential(
            nn.Linear(det_embed_dim, det_embed_dim),
            nn.LayerNorm(det_embed_dim),
            nn.GELU(),
            nn.Linear(det_embed_dim, det_embed_dim),
            nn.LayerNorm(det_embed_dim),
        )

        self.det_fusion_layer = nn.Sequential(
            nn.Linear(det_embed_dim * 2, det_embed_dim),
            nn.LayerNorm(det_embed_dim),
            nn.GELU(),
            nn.Linear(det_embed_dim, det_embed_dim),
        )

        self.gate_mlp = nn.Sequential(
            nn.Linear(det_embed_dim * 2, det_embed_dim),
            nn.LayerNorm(det_embed_dim),
        )

        self.n_visual_tokens = 256
        self.ego_vlm_proj = nn.Sequential(
            nn.Linear(vlm_embed_dim, vlm_inner_dim),
            nn.LayerNorm(vlm_inner_dim),
            nn.GELU(),
            nn.Linear(vlm_inner_dim, vlm_inner_dim),
            nn.LayerNorm(vlm_inner_dim),
        )

        self.det2vlm_proj = nn.Linear(det_embed_dim, vlm_inner_dim)
        self.det2vlm_norm = nn.LayerNorm(vlm_inner_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=vlm_inner_dim,
            num_heads=8,
            batch_first=True,
            dropout=0.1,
        )
        self.vlm_norm = nn.LayerNorm(vlm_inner_dim)
        self.inner_to_out_proj = nn.Linear(vlm_inner_dim, vlm_embed_dim)

    @staticmethod
    def _masked_min_fill(logits, mask_keep):
        return logits.masked_fill(~mask_keep, torch.finfo(logits.dtype).min)

    def _hungarian_matched_mask(self, dist, valid_rs_mask):
        B, N_ego, N_rs = dist.shape
        device = dist.device
        matched = torch.zeros(B, N_rs, dtype=torch.bool, device=device)
        dist_np = dist.detach().float().cpu().numpy()
        valid_np = valid_rs_mask.detach().cpu().numpy()
        BIG = 1e6
        for b in range(B):
            cost = dist_np[b].copy()
            invalid_cols = ~valid_np[b]
            cost[:, invalid_cols] = BIG
            if _HAS_SCIPY:
                row_ind, col_ind = linear_sum_assignment(cost)
            else:
                col_ind = np.arange(N_rs)
                row_ind = cost.argmin(axis=0)
            for r, c in zip(row_ind, col_ind):
                if (not invalid_cols[c]) and cost[r, c] <= self.match_thresh:
                    matched[b, c] = True
        return matched

    def forward(
        self,
        ego_det_query,
        rs_det_query,
        ego_vlm_query,
        ego_ref_pts,
        rs_ref_pts,
        rs2ego_rt,
        pc_range,
    ):
        B, N_ego, C = ego_det_query.shape
        N_rs = rs_det_query.shape[1]
        device = ego_det_query.device
        dtype = ego_det_query.dtype

        rs_ref_pts_homo = torch.cat(
            [rs_ref_pts, torch.ones((B, N_rs, 1), device=device, dtype=rs_ref_pts.dtype)],
            dim=-1,
        )
        proj_rs_ref_pts = torch.matmul(rs_ref_pts_homo, rs2ego_rt.transpose(1, 2))[..., :3]

        valid_spatial_mask = (
            (proj_rs_ref_pts[..., 0] >= pc_range[0]) & (proj_rs_ref_pts[..., 0] <= pc_range[3]) &
            (proj_rs_ref_pts[..., 1] >= pc_range[1]) & (proj_rs_ref_pts[..., 1] <= pc_range[4])
        )
        ego_box_mask = (
            (proj_rs_ref_pts[..., 0] >= -2.04) & (proj_rs_ref_pts[..., 0] <= 2.04) &
            (proj_rs_ref_pts[..., 1] >= -0.92) & (proj_rs_ref_pts[..., 1] <= 0.92)
        )
        valid_rs_mask = valid_spatial_mask & (~ego_box_mask)

        rot_matrix = rs2ego_rt[:, :3, :3].reshape(B, 1, 9).repeat(1, N_rs, 1).to(dtype)
        rs_det_query_rot = torch.cat([rs_det_query, rot_matrix], dim=-1)
        adapted_rs = self.cross_agent_align(rs_det_query_rot)

        pc_min = proj_rs_ref_pts.new_tensor(pc_range[0:3])
        pc_size = proj_rs_ref_pts.new_tensor(pc_range[3:6]) - pc_min
        proj_rs_norm = (proj_rs_ref_pts - pc_min) / pc_size * 2.0 - 1.0
        geo_feat = self.geo_encoder(proj_rs_norm.to(dtype))
        adapted_rs = self.domain_adapt_mlp(adapted_rs + geo_feat)

        with torch.cuda.amp.autocast(enabled=False):
            dist = torch.cdist(
                ego_ref_pts.float(), proj_rs_ref_pts.float(), p=2
            )
        attn_logits = (-dist / self.tau).to(dtype)

        attn_logits = self._masked_min_fill(attn_logits, valid_rs_mask.unsqueeze(1).expand_as(attn_logits))

        all_masked = (~valid_rs_mask).all(dim=-1, keepdim=True)
        all_masked_3d = all_masked.unsqueeze(1).expand_as(attn_logits)
        attn_logits = torch.where(
            all_masked_3d,
            torch.zeros_like(attn_logits),
            attn_logits,
        )

        attn = F.softmax(attn_logits, dim=-1)
        rs_aggregated = torch.einsum('bnr,brc->bnc', attn, adapted_rs)

        concat_feat = torch.cat([ego_det_query, rs_aggregated], dim=-1)
        delta = self.det_fusion_layer(concat_feat)
        gate = torch.sigmoid(self.gate_mlp(concat_feat))

        gate = gate * (~all_masked).to(gate.dtype).unsqueeze(-1)

        enhanced_ego_query = ego_det_query + gate * delta
        enhanced_ego_query = torch.nan_to_num(enhanced_ego_query, nan=0.0, posinf=10.0, neginf=-10.0)
        enhanced_ego_query = enhanced_ego_query.clamp(min=-10.0, max=10.0)

        matched_rs_mask = self._hungarian_matched_mask(dist, valid_rs_mask)
        unmatched_mask = valid_rs_mask & (~matched_rs_mask)

        n_extra = min(self.n_extra, N_rs)
        min_dist_to_ego = dist.min(dim=1).values.to(dtype)
        select_score = torch.where(
            unmatched_mask, min_dist_to_ego, torch.full_like(min_dist_to_ego, -1.0))
        topk_val, topk_idx = select_score.topk(n_extra, dim=1)
        extra_valid = (topk_val > 0)

        idx_c = topk_idx.unsqueeze(-1).expand(-1, -1, C)
        idx_3 = topk_idx.unsqueeze(-1).expand(-1, -1, 3)
        extra_query = torch.gather(adapted_rs, 1, idx_c)
        extra_ref_pts = torch.gather(proj_rs_ref_pts, 1, idx_3)
        extra_query = extra_query * extra_valid.unsqueeze(-1).to(dtype)
        extra_query = torch.nan_to_num(extra_query, nan=0.0, posinf=10.0, neginf=-10.0)
        extra_query = extra_query.clamp(min=-10.0, max=10.0)

        fused_det_query = torch.cat([enhanced_ego_query, extra_query], dim=1)
        fused_ref_pts = torch.cat([ego_ref_pts, extra_ref_pts], dim=1)

        T_vis = min(self.n_visual_tokens, ego_vlm_query.shape[1])
        ego_vlm_visual = ego_vlm_query[:, :T_vis, :]
        ego_vlm_canbus = ego_vlm_query[:, T_vis:, :]

        with torch.cuda.amp.autocast(enabled=False):
            ego_vlm_visual_f32 = ego_vlm_visual.float()
            fused_det_query_f32 = fused_det_query.float()

            fused_vlm_visual_inner = self.ego_vlm_proj(ego_vlm_visual_f32)

            det_kv = self.det2vlm_proj(fused_det_query_f32)
            det_kv = self.det2vlm_norm(det_kv)
            attn_output, _ = self.cross_attn(
                query=fused_vlm_visual_inner, key=det_kv, value=det_kv)
            fused_vlm_visual_inner = self.vlm_norm(fused_vlm_visual_inner + attn_output)

            fused_vlm_visual_out = self.inner_to_out_proj(fused_vlm_visual_inner)

        fused_vlm_visual_out = fused_vlm_visual_out.to(dtype)
        final_vlm_query = torch.cat([fused_vlm_visual_out, ego_vlm_canbus], dim=1)
        final_vlm_query = torch.nan_to_num(final_vlm_query, nan=0.0, posinf=10.0, neginf=-10.0)
        final_vlm_query = final_vlm_query.clamp(min=-10.0, max=10.0)

        return final_vlm_query, fused_det_query, fused_ref_pts
