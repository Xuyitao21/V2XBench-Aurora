import torch
import torch.nn as nn
import torch.nn.functional as F


class MAP_CQAF_Module(nn.Module):

    def __init__(
        self,
        lane_embed_dim=256,
        vlm_embed_dim=4096,
        vlm_inner_dim=2048,
        n_control=11,
        filter_threshold=0.05,
        min_keep_queries=1,
    ):
        super().__init__()
        self.lane_embed_dim = lane_embed_dim
        self.vlm_embed_dim = vlm_embed_dim
        self.vlm_inner_dim = vlm_inner_dim
        self.n_control = n_control
        self.filter_threshold = filter_threshold
        self.min_keep_queries = min_keep_queries

        self.geo_encoder = nn.Linear(n_control * 3, lane_embed_dim)

        self.cross_agent_align = nn.Linear(lane_embed_dim + 9, lane_embed_dim)

        self.domain_adapt_mlp = nn.Sequential(
            nn.Linear(lane_embed_dim, lane_embed_dim),
            nn.LayerNorm(lane_embed_dim),
            nn.GELU(),
            nn.Linear(lane_embed_dim, lane_embed_dim),
            nn.LayerNorm(lane_embed_dim),
        )

        self.n_visual_tokens = 256
        self.ego_vlm_proj = nn.Sequential(
            nn.Linear(vlm_embed_dim, vlm_inner_dim),
            nn.LayerNorm(vlm_inner_dim),
            nn.GELU(),
            nn.Linear(vlm_inner_dim, vlm_inner_dim),
            nn.LayerNorm(vlm_inner_dim),
        )

        self.lane2vlm_proj = nn.Linear(lane_embed_dim, vlm_inner_dim)
        self.lane2vlm_norm = nn.LayerNorm(vlm_inner_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=vlm_inner_dim,
            num_heads=8,
            batch_first=True,
            dropout=0.1,
        )
        self.vlm_norm = nn.LayerNorm(vlm_inner_dim)
        self.inner_to_out_proj = nn.Sequential(
            nn.Linear(vlm_inner_dim, vlm_embed_dim),
            nn.LayerNorm(vlm_embed_dim),
        )

    def forward(
        self,
        ego_lane_query,
        rs_lane_query,
        ego_vlm_query,
        rs_lane_ref_pts,
        rs2ego_rt,
        rs_lane_scores=None,
    ):
        B = rs_lane_query.shape[0]
        device = rs_lane_query.device
        dtype = rs_lane_query.dtype

        fused_lane_query_list = []

        for b in range(B):
            cur_ego_query = ego_lane_query[b]

            if rs_lane_scores is not None:
                cls_score = rs_lane_scores[b].sigmoid()
                max_scores, _ = cls_score.max(dim=-1)
                valid_mask = max_scores > self.filter_threshold
                if valid_mask.sum().item() < self.min_keep_queries:
                    keep_k = min(self.min_keep_queries, max_scores.numel())
                    if keep_k > 0:
                        topk_idx = torch.topk(max_scores, k=keep_k, dim=0).indices
                        valid_mask = valid_mask.clone()
                        valid_mask[topk_idx] = True
                cur_rs_query = rs_lane_query[b][valid_mask]
                cur_rs_ref_pts = rs_lane_ref_pts[b][valid_mask]
            else:
                cur_rs_query = rs_lane_query[b]
                cur_rs_ref_pts = rs_lane_ref_pts[b]

            N_valid = cur_rs_query.shape[0]

            if N_valid > 0:
                cur_rs2ego_rt = rs2ego_rt[b].to(dtype)

                cur_pts_3d = cur_rs_ref_pts.reshape(N_valid, self.n_control, 3)
                cur_pts_homo = torch.cat(
                    [cur_pts_3d, torch.ones((N_valid, self.n_control, 1), device=device, dtype=dtype)],
                    dim=-1,
                )
                cur_pts_homo_flat = cur_pts_homo.reshape(N_valid * self.n_control, 4)
                proj_rs_pts_flat = torch.matmul(cur_pts_homo_flat, cur_rs2ego_rt.T)
                proj_rs_pts = proj_rs_pts_flat[..., :3].reshape(N_valid, self.n_control * 3)

                proj_rs_pts_norm = proj_rs_pts / 50.0
                geo_feat = self.geo_encoder(proj_rs_pts_norm)

                rot_matrix_9 = cur_rs2ego_rt[:3, :3].reshape(9).unsqueeze(0).repeat(N_valid, 1)
                rot_aware_query = self.cross_agent_align(torch.cat([cur_rs_query, rot_matrix_9], dim=-1))
                adapted_rs_query = self.domain_adapt_mlp(rot_aware_query + geo_feat)

                cur_fused_query = torch.cat([cur_ego_query, adapted_rs_query], dim=0)
            else:
                cur_fused_query = cur_ego_query

            fused_lane_query_list.append(cur_fused_query)

        fused_lane_query = torch.nn.utils.rnn.pad_sequence(fused_lane_query_list, batch_first=True)

        T_vis = min(self.n_visual_tokens, ego_vlm_query.shape[1])
        ego_vlm_visual = ego_vlm_query[:, :T_vis, :]
        ego_vlm_canbus = ego_vlm_query[:, T_vis:, :]

        with torch.cuda.amp.autocast(enabled=False):
            ego_vlm_visual_f32 = ego_vlm_visual.float()
            ego_vlm_canbus_f32 = ego_vlm_canbus.float() if ego_vlm_canbus.numel() > 0 else ego_vlm_canbus
            fused_lane_query_f32 = fused_lane_query.float()

            fused_vlm_visual_inner = self.ego_vlm_proj(ego_vlm_visual_f32)

            lane_kv = self.lane2vlm_proj(fused_lane_query_f32)
            lane_kv = self.lane2vlm_norm(lane_kv)
            attn_output, _ = self.cross_attn(
                query=fused_vlm_visual_inner,
                key=lane_kv,
                value=lane_kv,
            )
            fused_vlm_visual_inner = self.vlm_norm(fused_vlm_visual_inner + attn_output)

            fused_vlm_visual_out_f32 = self.inner_to_out_proj(fused_vlm_visual_inner)
            if ego_vlm_canbus_f32.numel() > 0:
                final_vlm_query_f32 = torch.cat(
                    [fused_vlm_visual_out_f32, ego_vlm_canbus_f32], dim=1)
            else:
                final_vlm_query_f32 = fused_vlm_visual_out_f32

        final_vlm_query = final_vlm_query_f32.to(dtype)
        final_vlm_query = torch.nan_to_num(final_vlm_query, nan=0.0, posinf=10.0, neginf=-10.0)
        final_vlm_query = final_vlm_query.clamp(min=-10.0, max=10.0)
        fused_lane_query = torch.nan_to_num(fused_lane_query, nan=0.0, posinf=10.0, neginf=-10.0)
        fused_lane_query = fused_lane_query.clamp(min=-10.0, max=10.0)

        return final_vlm_query, fused_lane_query
