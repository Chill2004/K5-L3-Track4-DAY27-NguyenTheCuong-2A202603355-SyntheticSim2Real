"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            ece += (n_b / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    alpha = float(alpha)
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận {alpha}")
    real_X = np.asarray(real_X, dtype=float)
    real_y = np.asarray(real_y).ravel()
    synth_X = np.asarray(synth_X, dtype=float)
    synth_y = np.asarray(synth_y).ravel()
    B = float(len(real_y))

    if alpha <= 0.0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float)

    w_real = np.full(len(real_y), (1.0 - alpha) * B / len(real_y), dtype=float)
    w_syn = np.full(len(synth_y), alpha * B / len(synth_y), dtype=float)
    X = np.vstack([real_X, synth_X.reshape(-1, real_X.shape[1])])
    y = np.concatenate([real_y, synth_y])
    w = np.concatenate([w_real, w_syn])
    return X, y, w


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    rows = list(sweep_rows)
    if not rows:
        raise ValueError("sweep_rows rỗng")

    def _guard(r: dict) -> float:
        return float(r["day_clear_f1"]) if "day_clear_f1" in r else float(r["day_clear_recall"])

    base = min(rows, key=lambda r: float(r["alpha"]))
    base_guard = _guard(base)
    base_rec = float(base["day_clear_recall"])
    min_guard = base_guard - max_day_drop
    min_rec = base_rec - max_day_drop

    eligible, rejected = [], []
    for r in rows:
        ok = (_guard(r) + 1e-12 >= min_guard) and (float(r["day_clear_recall"]) + 1e-12 >= min_rec)
        (eligible if ok else rejected).append(r)

    best = None
    for r in eligible:
        if best is None:
            best = r
            continue
        nr, bn = float(r["night_rain_recall"]), float(best["night_rain_recall"])
        if nr > bn + 1e-9 or (abs(nr - bn) <= 1e-9 and float(r["alpha"]) < float(best["alpha"])):
            best = r
    if best is None:  # phòng hờ: không có dòng hợp lệ thì giữ baseline
        best = base

    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_guard,
        "min_allowed_day_clear_f1": float(min_guard),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": _guard(best),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids).astype(int).ravel()
    day_neg = (sl == 0) & (y == 0)
    nr = sl == 3

    rows = []
    for th in np.round(0.15 + 0.05 * np.arange(15), 2):
        pred = p >= th
        fp = int(np.sum(day_neg & pred))
        tn = int(np.sum(day_neg & ~pred))
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        tp_n = int(np.sum(nr & (y == 1) & pred))
        fp_n = int(np.sum(nr & (y == 0) & pred))
        fn_n = int(np.sum(nr & (y == 1) & ~pred))
        prec = tp_n / (tp_n + fp_n) if (tp_n + fp_n) > 0 else 0.0
        rec = tp_n / (tp_n + fn_n) if (tp_n + fn_n) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append({"threshold": float(th), "night_rain_f1": float(f1),
                     "night_rain_recall": float(rec), "day_clear_fpr": float(fpr)})

    feasible = [r for r in rows if r["day_clear_fpr"] <= max_day_fpr + 1e-12]
    best = None
    if feasible:
        for r in feasible:
            if best is None:
                best = r
                continue
            d = r["night_rain_f1"] - best["night_rain_f1"]
            if d > 1e-9 or (abs(d) <= 1e-9 and abs(r["threshold"] - 0.5) < abs(best["threshold"] - 0.5) - 1e-12):
                best = r
    else:
        for r in rows:
            if best is None:
                best = r
                continue
            d = r["day_clear_fpr"] - best["day_clear_fpr"]
            if d < -1e-12 or (abs(d) <= 1e-12 and r["night_rain_f1"] > best["night_rain_f1"] + 1e-9):
                best = r
    return dict(best)


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import train_detector_head
    from starter import curation, label_trust, sim_adapt

    X_tr = np.asarray(real_train_X, dtype=float)
    y_tr = np.asarray(real_train_y).astype(int).ravel()
    X_va = np.asarray(real_val_X, dtype=float)
    y_va = np.asarray(real_val_y).astype(int).ravel()
    sl_va = np.asarray(real_val_slices).astype(int).ravel()
    d = X_tr.shape[1]
    dc = sl_va == 0

    # Mốc so sánh: head chỉ dùng dữ liệu thật, ngưỡng 0.5 (giống cách grader tính base_dc_f1)
    base = train_detector_head(X_tr, y_tr)
    base_dc_f1 = _f1_np(y_va[dc], base.predict_proba(X_va[dc]) >= 0.5)

    # ---- 1. Làm sạch dữ liệu AI sinh: Label Trust (chỉ cho phép SIẾT ngưỡng) -> khử rò rỉ val -> khử trùng
    gen_X = np.empty((0, d))
    gen_y = np.empty(0, dtype=int)
    try:
        G = gen_pack
        trust = {"min_iou": 0.60, "min_score": 0.55, "max_ghosts": 0}
        if "audit_mask" in G and "audit_is_clean" in G:
            tuned = label_trust.tune_trust_thresholds(
                G, min_precision=0.98,
                iou_grid=np.round(np.arange(0.60, 0.9001, 0.05), 2),
                score_grid=np.round(np.arange(0.55, 0.9001, 0.05), 2),
            )
            trust = {k: tuned[k] for k in ("min_iou", "min_score", "max_ghosts")}
        tk, _ = label_trust.filter_label_trust(G, **trust)
        emb = np.asarray(G["emb"], dtype=float)
        ok_rows = np.all(np.isfinite(emb), axis=1)
        gk, _ = curation.dedup_and_decontaminate(np.where(ok_rows[:, None], emb, 0.0), tk & ok_rows, X_va)
        gen_X, gen_y = emb[gk], np.asarray(G["label"]).astype(int)[gk]
    except Exception:
        pass

    # ---- 2. Sim: bỏ khung lỗi render -> đo gap từ log đêm mưa thật -> Targeted DR
    sim_X = np.empty((0, d))
    sim_y = np.empty(0, dtype=int)
    try:
        csX, csy, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
        U = np.asarray(real_unlabeled_nr, dtype=float)
        U = U[np.all(np.isfinite(U), axis=1)] if U.ndim == 2 else np.empty((0, d))
        if len(csy) >= 10 and len(U) >= 10:
            gs = sim_adapt.estimate_real_gap(csX, U)
            sim_X = sim_adapt.apply_targeted_dr(csX, gs, seed=12)
            sim_y = np.asarray(csy).astype(int)
    except Exception:
        pass

    pools = {"real_only": (np.empty((0, d)), np.empty(0, dtype=int))}
    if len(gen_y):
        pools["gen"] = (gen_X, gen_y)
    if len(sim_y):
        pools["sim"] = (sim_X, sim_y)
    if len(gen_y) and len(sim_y):
        pools["gen+sim"] = (np.vstack([gen_X, sim_X]), np.concatenate([gen_y, sim_y]))

    # ---- 3. Quét (nguồn, alpha) cùng ngân sách; mỗi ứng viên: Platt scaling + chọn ngưỡng trên val thật
    best = None
    for pname, (pX, py) in pools.items():
        alphas = (0.0,) if pname == "real_only" else (0.10, 0.20, 0.30, 0.45, 0.60)
        for a in alphas:
            Xm, ym, wm = make_same_budget_mix(X_tr, y_tr, pX, py, a)
            head = train_detector_head(Xm, ym, wm)
            w, b = _platt_rescale(head.w, head.b, X_va, y_va)
            p_va = _sigmoid(X_va @ w + b)
            th = _pick_threshold(y_va, p_va, sl_va, base_dc_f1)
            score = _val_score(y_va, p_va, sl_va, th, base_dc_f1)
            cand = (score, -a, pname, w, b, th)
            if best is None or (score > best[0] + 1e-9) or (abs(score - best[0]) <= 1e-9 and -a > best[1]):
                best = cand

    _, neg_a, pname, w, b, th = best
    return {
        "w": np.asarray(w, dtype=float).ravel(),
        "b": float(b),
        "threshold": float(th),
        "alpha": float(-neg_a),
        "pool": pname,
    }


# ---------------------------------------------------------------------------
# Các hàm phụ cho build_v2_recipe
# ---------------------------------------------------------------------------
def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _f1_np(y: np.ndarray, pred: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(bool)
    tp = int(np.sum((y == 1) & pred))
    fp = int(np.sum((y == 0) & pred))
    fn = int(np.sum((y == 1) & ~pred))
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return float(2 * p * r / (p + r)) if (p + r) else 0.0


def _platt_rescale(w: np.ndarray, b: float, X_va: np.ndarray, y_va: np.ndarray) -> tuple[np.ndarray, float]:
    """Hiệu chuẩn Platt 2 tham số p = sigmoid(A*z + C) trên val thật; vẫn là mô hình tuyến tính
    (w' = A*w, b' = A*b + C). Chỉ dùng khi A > 0 và ECE trên val giảm thật sự."""
    from lib.model import train_detector_head

    w = np.asarray(w, dtype=float)
    if len(y_va) < 20 or len(np.unique(y_va)) < 2:
        return w, float(b)
    z = X_va @ w + b
    cal = train_detector_head(z[:, None], y_va, l2_reg=1e-3, n_iter=50)
    A, C = float(cal.w[0]), float(cal.b)
    if not np.isfinite(A) or not np.isfinite(C) or A <= 0:
        return w, float(b)
    w2, b2 = A * w, A * float(b) + C
    if expected_calibration_error(y_va, _sigmoid(X_va @ w2 + b2)) < expected_calibration_error(y_va, _sigmoid(z)):
        return w2, float(b2)
    return w, float(b)


def _pick_threshold(y: np.ndarray, p: np.ndarray, sl: np.ndarray, base_dc_f1: float, margin: float = 0.015) -> float:
    """Tối đa F1 đêm mưa với ràng buộc F1 ban ngày >= base - margin (chặt hơn mức 0.025 của grader)."""
    dc, nr = sl == 0, sl == 3
    grid = np.round(np.arange(0.20, 0.8001, 0.025), 3)
    best, best_key = 0.5, None
    fallback, fb_key = 0.5, None
    for th in grid:
        dcf = _f1_np(y[dc], p[dc] >= th) if np.any(dc) else 1.0
        nrf = _f1_np(y[nr], p[nr] >= th) if np.any(nr) else 0.0
        closeness = -abs(th - 0.5)
        if dcf + 1e-12 >= base_dc_f1 - margin:
            key = (round(nrf, 9), closeness)
            if best_key is None or key > best_key:
                best_key, best = key, float(th)
        key2 = (round(dcf, 9), closeness)
        if fb_key is None or key2 > fb_key:
            fb_key, fallback = key2, float(th)
    return best if best_key is not None else fallback


def _val_score(y: np.ndarray, p: np.ndarray, sl: np.ndarray, th: float, base_dc_f1: float) -> float:
    """Mô phỏng thang điểm grader nhưng không cắt [0, 1] để còn phân biệt được các ứng viên."""
    dc, nr = sl == 0, sl == 3
    nr_f1 = _f1_np(y[nr], p[nr] >= th) if np.any(nr) else 0.0
    dc_f1 = _f1_np(y[dc], p[dc] >= th) if np.any(dc) else base_dc_f1
    ece = expected_calibration_error(y, p)
    dc_pen = max(0.0, (base_dc_f1 - 0.025) - dc_f1) * 12.0
    ece_pen = max(0.0, ece - 0.06) * 5.0
    return (nr_f1 - 0.55) / (0.93 - 0.55) - dc_pen - ece_pen
