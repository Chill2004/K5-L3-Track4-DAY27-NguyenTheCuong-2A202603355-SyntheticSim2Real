"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math

import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A = np.atleast_2d(np.asarray(A, dtype=float))
    B = np.atleast_2d(np.asarray(B, dtype=float))
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return An @ Bn.T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    embs = np.asarray(embs, dtype=float)
    cand = np.asarray(candidate_mask, dtype=bool).ravel()
    val_embs = np.asarray(val_embs, dtype=float)
    keep = cand.copy()
    cand_idx = np.where(cand)[0]

    # Bước 1: chống rò rỉ sang tập kiểm định (chạy TRƯỚC khử trùng nội bộ)
    dropped_leak = 0
    if len(cand_idx) > 0 and val_embs.size > 0:
        max_sim_val = cosine_sim_matrix(embs[cand_idx], val_embs.reshape(-1, embs.shape[1])).max(axis=1)
        leak = max_sim_val >= leak_thresh
        keep[cand_idx[leak]] = False
        dropped_leak = int(np.sum(leak))

    # Bước 2: khử trùng lặp tham lam theo chỉ số tăng dần, chỉ so với các mẫu ĐÃ GIỮ
    remain = np.where(keep)[0]
    dropped_dup = 0
    if len(remain) > 0:
        S = cosine_sim_matrix(embs[remain], embs[remain])
        kept_local: list[int] = []
        for j in range(len(remain)):
            if kept_local and float(np.max(S[j, kept_local])) >= dup_thresh:
                keep[remain[j]] = False
                dropped_dup += 1
            else:
                kept_local.append(j)

    stats = {
        "candidates_in": int(len(cand_idx)),
        "dropped_val_leak": dropped_leak,
        "dropped_duplicate": dropped_dup,
        "kept_final": int(np.sum(keep)),
    }
    return keep, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    w = np.asarray(weights, dtype=float).ravel()
    if w.size == 0:
        return 0.0
    s = float(np.sum(w))
    s2 = float(np.sum(w * w))
    if s <= 0 or s2 <= 0:
        return 0.0
    return float(s * s / s2)


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    labels = np.asarray(labels).astype(int).ravel()
    p = np.asarray(v1_probs, dtype=float).ravel()
    km = np.asarray(keep_mask, dtype=bool).ravel()
    selected = np.zeros(len(labels), dtype=bool)

    cand = np.where(km)[0]
    if len(cand) <= budget_k:
        selected[cand] = True
        return selected

    u = 1.0 - np.abs(2.0 * p - 1.0)

    def _rank(idx: np.ndarray) -> np.ndarray:
        # u giảm dần, hoà thì chỉ số nhỏ hơn trước
        return idx[np.lexsort((idx, -u[idx]))]

    pos = _rank(cand[labels[cand] == 1])
    neg = _rank(cand[labels[cand] == 0])
    q = int(math.floor(budget_k * min_class_ratio))
    chosen = list(pos[:q]) + list(neg[:q])
    chosen = chosen[:budget_k]
    selected[chosen] = True

    rest = budget_k - int(np.sum(selected))
    if rest > 0:
        others = _rank(cand[~selected[cand]])
        selected[others[:rest]] = True
    return selected
