"""ST1 (+5) · Tự chọn ngưỡng Label Trust (min_iou, min_score) từ 60 mẫu kiểm tay.

    python stretch/tune_trust.py [--data tests/fixtures/P1] [--min-precision 0.98]

Quét lưới min_iou × min_score ∈ [0.30, 0.90] bước 0.05, giữ các cặp có clean_precision_kept >= 0.98
trên tập kiểm tay, chọn cặp giữ được nhiều mẫu nhất. Sau đó chạy lại pipeline CP5 (cùng ngân sách,
cùng Targeted DR, cùng max_day_drop = 0.04) với ngưỡng mặc định và ngưỡng đã dò để đo thay đổi Recall đêm mưa.
Ghi kết quả vào results/stretch_st1_tune_trust.json.
"""
from __future__ import annotations

import argparse

import numpy as np

from _common import (MAX_DAY_DROP, RES, adapted_sim, curated_gen, label_trust, load, mixing, split,
                     sweep)
from lib.io import write_json


def run_cp5(pack, X_tr, y_tr, X_va, y_va, sl_va, sim_dr, sim_y, **trust) -> dict:
    G = pack.gen
    gk, rep, st = curated_gen(pack, X_va, **trust)
    aq = label_trust.audit_filter_quality(
        label_trust.filter_label_trust(G, **trust)[0], G["audit_mask"], G["audit_is_clean"])
    cur_X = np.vstack([G["emb"][gk], sim_dr])
    cur_y = np.concatenate([G["label"][gk], sim_y])
    rows = sweep(X_tr, y_tr, X_va, y_va, sl_va, cur_X, cur_y)
    sel = mixing.select_mix_ratio(rows, max_day_drop=MAX_DAY_DROP)
    at_030 = next(r for r in rows if abs(r["alpha"] - 0.30) < 1e-9)
    return {
        "thresholds": trust,
        "label_trust_report": rep,
        "audit_quality": aq,
        "dedup_stats": st,
        "curated_gen_samples": int(np.sum(gk)),
        "sweep": rows,
        "selection": sel,
        "night_rain_recall_at_alpha_star": sel["selected_night_rain_recall"],
        "night_rain_recall_at_alpha_0.30": at_030["night_rain_recall"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ST1: dò ngưỡng Label Trust trên tập kiểm tay")
    ap.add_argument("--data", default=None)
    ap.add_argument("--min-precision", type=float, default=0.98)
    args = ap.parse_args(argv)

    pack = load(args.data)
    X_tr, y_tr, X_va, y_va, sl_va = split(pack)
    sim_dr, sim_y = adapted_sim(pack)

    tuned = label_trust.tune_trust_thresholds(pack.gen, min_precision=args.min_precision)
    default_kw = {"min_iou": 0.60, "min_score": 0.55, "max_ghosts": 0}
    tuned_kw = {k: tuned[k] for k in ("min_iou", "min_score", "max_ghosts")}

    res_default = run_cp5(pack, X_tr, y_tr, X_va, y_va, sl_va, sim_dr, sim_y, **default_kw)
    res_tuned = run_cp5(pack, X_tr, y_tr, X_va, y_va, sl_va, sim_dr, sim_y, **tuned_kw)

    delta_star = res_tuned["night_rain_recall_at_alpha_star"] - res_default["night_rain_recall_at_alpha_star"]
    delta_030 = res_tuned["night_rain_recall_at_alpha_0.30"] - res_default["night_rain_recall_at_alpha_0.30"]
    out = {
        "mshv": pack.meta.get("mshv"),
        "min_precision_required": args.min_precision,
        "tuning_feasible": tuned["feasible"],
        "tuned_thresholds": tuned_kw,
        "tuned_best_row": tuned["best"],
        "default": res_default,
        "tuned": res_tuned,
        "delta_night_rain_recall_at_alpha_star": delta_star,
        "delta_night_rain_recall_at_alpha_0.30": delta_030,
        "grid": tuned["grid"],
    }
    write_json(RES / "stretch_st1_tune_trust.json", out)

    print(f"Ngưỡng mặc định : min_iou=0.60, min_score=0.55 -> giữ {res_default['label_trust_report']['kept']} mẫu, "
          f"precision kiểm tay={res_default['audit_quality']['clean_precision_kept']:.3f}")
    print(f"Ngưỡng đã dò    : min_iou={tuned_kw['min_iou']:.2f}, min_score={tuned_kw['min_score']:.2f} -> giữ "
          f"{res_tuned['label_trust_report']['kept']} mẫu, precision kiểm tay="
          f"{res_tuned['audit_quality']['clean_precision_kept']:.3f} (feasible={tuned['feasible']})")
    print(f"α* mặc định={res_default['selection']['selected_alpha']}, NR={res_default['night_rain_recall_at_alpha_star']:.3f} | "
          f"α* đã dò={res_tuned['selection']['selected_alpha']}, NR={res_tuned['night_rain_recall_at_alpha_star']:.3f} "
          f"(Δ={delta_star:+.3f}); tại α=0.30: Δ={delta_030:+.3f}")
    print("Đã ghi results/stretch_st1_tune_trust.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
