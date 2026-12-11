N_DET = 600
N_LANE = 300
EMBED_DIM = 256
VLM_DIM = 4096
N_CONTROL = 11
REF_XYZ = 3

BYTES_PER_ELEM = {'fp16': 2, 'fp32': 4}


def per_frame_elements(content='all'):


    det_query = N_DET * EMBED_DIM          # 600 * 256
    map_query = N_LANE * EMBED_DIM         # 300 * 256
    det_vlm = N_DET * VLM_DIM              # 600 * 4096
    map_vlm = N_LANE * VLM_DIM             # 300 * 4096
    det_ref = N_DET * REF_XYZ              # 600 * 3
    lane_ref = N_LANE * (N_CONTROL * REF_XYZ)  # 300 * 33

    detail = {}
    if content in ('all', 'query_only'):
        detail['roadside_det_query'] = det_query
        detail['roadside_lane_query'] = map_query
        detail['roadside_det_ref_pts'] = det_ref
        detail['roadside_lane_ref_pts'] = lane_ref
    if content in ('all', 'vlm_only'):
        detail['roadside_det_vlm_query'] = det_vlm
        detail['roadside_map_vlm_query'] = map_vlm

    total = sum(detail.values())
    return detail, total


def compute_bandwidth(num_active_frames, total_frames, fps,
                      content='all', dtypes=('fp16', 'fp32')):


    detail, total_elems = per_frame_elements(content)
    res = {
        'content': content,
        'fps': fps,
        'num_active_frames': int(num_active_frames),
        'total_frames': int(total_frames),
        'active_ratio': (float(num_active_frames) / total_frames) if total_frames else 0.0,
        'per_frame_elements': int(total_elems),
        'per_frame_elements_detail': detail,
    }
    for dt in dtypes:
        b = BYTES_PER_ELEM[dt]
        per_frame_bytes = total_elems * b

        avg_bytes_per_sec = per_frame_bytes * num_active_frames * fps / max(total_frames, 1)
        res[f'per_frame_KB_{dt}'] = per_frame_bytes / 1024.0
        res[f'per_frame_MB_{dt}'] = per_frame_bytes / (1024.0 ** 2)

        res[f'active_Mbps_{dt}'] = per_frame_bytes * fps * 8 / 1e6
        res[f'avg_Mbps_{dt}'] = avg_bytes_per_sec * 8 / 1e6
    return res
