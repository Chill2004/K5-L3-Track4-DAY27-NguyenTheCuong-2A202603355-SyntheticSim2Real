"""CP2 · Cổng kiểm chứng độ tin cậy nhãn của dữ liệu AI sinh (Label Trust Filter)."""
from __future__ import annotations

import numpy as np


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Tính diện tích của mảng N hộp giới hạn [x1, y1, x2, y2].

    Hộp suy biến hoặc không hợp lệ (x2 <= x1 hoặc y2 <= y1, ví dụ [-1, -1, -1, -1]) phải có diện tích bằng 0.0.
    """
    boxes = np.asarray(boxes, dtype=float)
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    return w * h


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính IoU (Intersection over Union) từng cặp giữa hai mảng hộp cùng kích thước (N, 4).

    Mỗi hàng có dạng [x1, y1, x2, y2]. Nếu một trong hai hộp có diện tích <= 0 (ví dụ hộp rỗng [-1, -1, -1, -1]),
    IoU của cặp đó bằng 0.0.

    Ví dụ:
        box_a = [[0, 0, 10, 10]], box_b = [[5, 0, 15, 10]]
        -> diện tích giao = 50, diện tích hợp = 100 + 100 - 50 = 150 -> IoU = 1/3 ≈ 0.333333.
    """
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    area_a = box_area(a)
    area_b = box_area(b)
    inter_box = np.column_stack([
        np.maximum(a[:, 0], b[:, 0]),
        np.maximum(a[:, 1], b[:, 1]),
        np.minimum(a[:, 2], b[:, 2]),
        np.minimum(a[:, 3], b[:, 3]),
    ])
    inter = box_area(inter_box)  # hộp giao rời nhau -> 0.0 nhờ đã sửa B2
    union = area_a + area_b - inter
    valid = (area_a > 0) & (area_b > 0) & (union > 0)
    iou = np.zeros(len(a), dtype=float)
    iou[valid] = inter[valid] / union[valid]
    return iou


def filter_label_trust(
    gen_pack: dict,
    min_iou: float = 0.60,
    min_score: float = 0.55,
    max_ghosts: int = 0,
) -> tuple[np.ndarray, dict]:
    """Lọc mẫu AI sinh bị lỗi nhãn bằng detector độc lập (verifier).

    Xét từng mẫu theo đúng thứ tự ưu tiên loại trừ (mỗi mẫu bị loại chỉ tính vào nguyên nhân đầu tiên khớp):
        1. Thiếu vật ("missing_object"): `verifier_scores < min_score` HOẶC `box_area(verifier_boxes) <= 0`.
        2. Lệch hộp ("low_iou")        : `box_iou(prompt_boxes, verifier_boxes) < min_iou`.
        3. Thừa vật ma ("unlabeled_ghost"): `ghost_count > max_ghosts`.
        4. Các mẫu qua cả 3 cổng trên được giữ (`keep_mask[i] = True`).

    Trả về `(keep_mask, report)` với `report` gồm:
        `total`, `kept`, `retention_rate`, `dropped_missing`, `dropped_low_iou`, `dropped_ghost`.
    """
    prompt_boxes = np.asarray(gen_pack["prompt_boxes"], dtype=float)
    verifier_boxes = np.asarray(gen_pack["verifier_boxes"], dtype=float)
    scores = np.asarray(gen_pack["verifier_scores"], dtype=float).ravel()
    ghosts = np.asarray(gen_pack["ghost_count"]).ravel()
    n = len(scores)

    # Cổng 1: verifier không thấy vật (điểm thấp hoặc hộp rỗng)
    missing = (scores < min_score) | (box_area(verifier_boxes) <= 0)
    # Cổng 2: hộp prompt lệch so với hộp verifier (chỉ xét mẫu chưa bị loại ở cổng 1)
    low_iou = (~missing) & (box_iou(prompt_boxes, verifier_boxes) < min_iou)
    # Cổng 3: vật ma (chỉ xét mẫu chưa bị loại ở cổng 1, 2)
    ghost = (~missing) & (~low_iou) & (ghosts > max_ghosts)

    keep_mask = ~(missing | low_iou | ghost)
    kept = int(np.sum(keep_mask))
    report = {
        "total": int(n),
        "kept": kept,
        "retention_rate": float(kept / n) if n > 0 else 0.0,
        "dropped_missing": int(np.sum(missing)),
        "dropped_low_iou": int(np.sum(low_iou)),
        "dropped_ghost": int(np.sum(ghost)),
    }
    return keep_mask, report


def audit_filter_quality(
    keep_mask: np.ndarray,
    audit_mask: np.ndarray,
    audit_is_clean: np.ndarray,
) -> dict:
    """Đo chất lượng cổng lọc trên tập con đã kiểm tay (human audit subset — Slide 75).

    Tham số:
        keep_mask      : mảng bool (N,) toàn bộ gen_pool từ filter_label_trust.
        audit_mask     : mảng bool (N,) đánh dấu M mẫu đã được người kiểm tay.
        audit_is_clean : mảng {0, 1} dài M (1 = mẫu thật sự sạch, 0 = mẫu lỗi nhãn).

    Trả về dict:
        - "kept_in_audit"          : số mẫu được giữ trong tập kiểm tay.
        - "clean_precision_kept"   : tỷ lệ mẫu sạch trong nhóm được giữ (0.0 nếu kept_in_audit == 0).
        - "dirty_rejection_recall" : tỷ lệ mẫu bẩn (audit_is_clean == 0) đã bị loại thành công (1.0 nếu không có mẫu bẩn).
        - "residual_noise_rate"    : 1.0 - clean_precision_kept (0.0 nếu kept_in_audit == 0).
    """
    keep_mask = np.asarray(keep_mask, dtype=bool).ravel()
    audit_mask = np.asarray(audit_mask, dtype=bool).ravel()
    is_clean = np.asarray(audit_is_clean).astype(int).ravel()

    kept_a = keep_mask[audit_mask]  # thứ tự khớp với audit_is_clean
    n_kept = int(np.sum(kept_a))
    clean_kept = int(np.sum(kept_a & (is_clean == 1)))
    dirty = is_clean == 0
    n_dirty = int(np.sum(dirty))
    dirty_rejected = int(np.sum(dirty & ~kept_a))

    precision = float(clean_kept / n_kept) if n_kept > 0 else 0.0
    return {
        "kept_in_audit": n_kept,
        "clean_precision_kept": precision,
        "dirty_rejection_recall": float(dirty_rejected / n_dirty) if n_dirty > 0 else 1.0,
        "residual_noise_rate": (1.0 - precision) if n_kept > 0 else 0.0,
    }


def tune_trust_thresholds(
    gen_pack: dict,
    min_precision: float = 0.98,
    iou_grid=None,
    score_grid=None,
    max_ghosts: int = 0,
) -> dict:
    """[Mở rộng ST1] Dò lưới (min_iou, min_score) trên tập kiểm tay `audit_mask`.

    Chọn cặp ngưỡng giữ được NHIỀU mẫu nhất trong toàn gen_pool với điều kiện
    `clean_precision_kept >= min_precision` trên tập kiểm tay. Hoà thì ưu tiên precision cao hơn,
    rồi ưu tiên cặp gần mặc định (0.60, 0.55). Không có cặp nào đạt -> trả về cặp chặt nhất của lưới.
    """
    if iou_grid is None:
        iou_grid = np.round(np.arange(0.30, 0.9001, 0.05), 2)
    if score_grid is None:
        score_grid = np.round(np.arange(0.30, 0.9001, 0.05), 2)
    audit_mask = np.asarray(gen_pack["audit_mask"], dtype=bool)
    audit_clean = np.asarray(gen_pack["audit_is_clean"])

    grid_rows = []
    best, best_key = None, None
    for iou_t in iou_grid:
        for sc_t in score_grid:
            km, rep = filter_label_trust(gen_pack, min_iou=float(iou_t), min_score=float(sc_t), max_ghosts=max_ghosts)
            aq = audit_filter_quality(km, audit_mask, audit_clean)
            row = {"min_iou": float(iou_t), "min_score": float(sc_t), "kept": rep["kept"], **aq}
            grid_rows.append(row)
            if aq["kept_in_audit"] == 0 or aq["clean_precision_kept"] + 1e-12 < min_precision:
                continue
            key = (rep["kept"], aq["clean_precision_kept"], -abs(iou_t - 0.60) - abs(sc_t - 0.55))
            if best_key is None or key > best_key:
                best_key, best = key, row
    feasible = best is not None
    if best is None:
        best = next(r for r in grid_rows
                    if r["min_iou"] == float(max(iou_grid)) and r["min_score"] == float(max(score_grid)))
    return {
        "min_iou": best["min_iou"],
        "min_score": best["min_score"],
        "max_ghosts": int(max_ghosts),
        "feasible": bool(feasible),
        "best": best,
        "grid": grid_rows,
    }
