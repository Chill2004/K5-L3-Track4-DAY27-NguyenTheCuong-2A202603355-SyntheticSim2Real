"""ST2 (+5) · Hard-Example Curation: giữ 50 % mẫu tổng hợp gần biên quyết định nhất của det-v1.

    python stretch/hard_mining.py [--data tests/fixtures/P1] [--n-random 5]

1. Dựng kho tổng hợp đã làm sạch giống CP5 (gen_pool qua Label Trust + khử rò rỉ/trùng, sim qua Targeted DR).
2. Huấn luyện det-v1 chỉ trên dữ liệu thật, chấm p = v1(x) cho từng mẫu tổng hợp.
3. hard-mining 50 %: giữ một nửa mẫu có |p - 0.5| nhỏ nhất (hoà -> chỉ số nhỏ trước).
   random 50 %   : chọn ngẫu nhiên cùng số lượng, lặp `--n-random` seed rồi lấy trung bình.
4. Quét α giống run.py (cùng ngân sách tổng trọng số = len(y_train)), so sánh hai đường cong.
Ghi results/stretch_st2_hard_mining.json và results/fig_st2_hard_mining.png.
"""
from __future__ import annotations

import argparse

import numpy as np

from _common import (ALPHAS, MAX_DAY_DROP, RES, adapted_sim, curated_gen, load, mixing, split, sweep)
from lib.io import write_json
from lib.model import train_detector_head

KEYS = ("night_rain_recall", "day_clear_f1", "day_clear_recall", "macro_recall")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ST2: hard-mining 50 % vs ngẫu nhiên 50 %")
    ap.add_argument("--data", default=None)
    ap.add_argument("--n-random", type=int, default=5)
    args = ap.parse_args(argv)

    pack = load(args.data)
    G = pack.gen
    X_tr, y_tr, X_va, y_va, sl_va = split(pack)
    gk, _, _ = curated_gen(pack, X_va)
    sim_dr, sim_y = adapted_sim(pack)
    cur_X = np.vstack([G["emb"][gk], sim_dr])
    cur_y = np.concatenate([G["label"][gk], sim_y]).astype(int)
    n = len(cur_y)
    k = n // 2

    v1 = train_detector_head(X_tr, y_tr)
    p = v1.predict_proba(cur_X)
    margin = np.abs(p - 0.5)
    hard_idx = np.lexsort((np.arange(n), margin))[:k]

    rows_full = sweep(X_tr, y_tr, X_va, y_va, sl_va, cur_X, cur_y)
    rows_hard = sweep(X_tr, y_tr, X_va, y_va, sl_va, cur_X[hard_idx], cur_y[hard_idx])

    rand_runs = []
    for s in range(args.n_random):
        idx = np.random.default_rng(1000 + s).choice(n, size=k, replace=False)
        rand_runs.append(sweep(X_tr, y_tr, X_va, y_va, sl_va, cur_X[idx], cur_y[idx]))
    rows_rand = []
    for i, a in enumerate(ALPHAS):
        r = {"alpha": a}
        for key in KEYS:
            vals = [run[i][key] for run in rand_runs]
            r[key] = float(np.mean(vals))
            r[key + "_std"] = float(np.std(vals))
        rows_rand.append(r)

    sel_hard = mixing.select_mix_ratio(rows_hard, max_day_drop=MAX_DAY_DROP)
    sel_rand = mixing.select_mix_ratio(rows_rand, max_day_drop=MAX_DAY_DROP)
    sel_full = mixing.select_mix_ratio(rows_full, max_day_drop=MAX_DAY_DROP)

    def _auc(rows):  # diện tích dưới đường NR recall theo α (trung bình đều trên các α > 0)
        return float(np.mean([r["night_rain_recall"] for r in rows if r["alpha"] > 0]))

    out = {
        "mshv": pack.meta.get("mshv"),
        "pool_size": n,
        "kept_half": k,
        "hard_pool_label_balance": float(np.mean(cur_y[hard_idx])),
        "full_pool_label_balance": float(np.mean(cur_y)),
        "hard_mean_abs_margin": float(np.mean(margin[hard_idx])),
        "full_mean_abs_margin": float(np.mean(margin)),
        "n_random_seeds": args.n_random,
        "sweep_full_pool": rows_full,
        "sweep_hard_50": rows_hard,
        "sweep_random_50_mean": rows_rand,
        "selection_full_pool": sel_full,
        "selection_hard_50": sel_hard,
        "selection_random_50": sel_rand,
        "mean_nr_recall_over_alpha": {"full": _auc(rows_full), "hard_50": _auc(rows_hard), "random_50": _auc(rows_rand)},
    }
    write_json(RES / "stretch_st2_hard_mining.json", out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    al = [r["alpha"] for r in rows_hard]
    for rows, lab, st in ((rows_full, "toàn bộ kho (100 %)", ":"), (rows_rand, f"ngẫu nhiên 50 % (TB {args.n_random} seed)", "--"),
                          (rows_hard, "hard-mining 50 %", "-")):
        axes[0].plot(al, [r["night_rain_recall"] for r in rows], st, marker="o", label=lab)
        axes[1].plot(al, [r["day_clear_f1"] for r in rows], st, marker="o", label=lab)
    base_f1 = rows_full[0]["day_clear_f1"]
    axes[1].axhline(base_f1 - MAX_DAY_DROP, color="red", lw=0.8, label=f"ngưỡng bảo vệ (−{MAX_DAY_DROP:.2f})")
    axes[0].set_title("Recall night_rain theo α (cùng ngân sách)")
    axes[1].set_title("F1 day_clear theo α")
    for ax in axes:
        ax.set_xlabel("α (tỷ lệ trọng số dữ liệu tổng hợp)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "fig_st2_hard_mining.png", dpi=120)
    plt.close(fig)

    print(f"Kho tổng hợp đã làm sạch: {n} mẫu -> giữ {k} (50 %)")
    print(f"{'alpha':>6} | {'NR hard':>8} {'NR rand':>8} {'NR full':>8} | {'DC-F1 hard':>10} {'DC-F1 rand':>10}")
    for h, r, f in zip(rows_hard, rows_rand, rows_full):
        print(f"{h['alpha']:6.2f} | {h['night_rain_recall']:8.3f} {r['night_rain_recall']:8.3f} {f['night_rain_recall']:8.3f} | "
              f"{h['day_clear_f1']:10.3f} {r['day_clear_f1']:10.3f}")
    print(f"α* hard={sel_hard['selected_alpha']} (NR {sel_hard['selected_night_rain_recall']:.3f}) | "
          f"α* random={sel_rand['selected_alpha']} (NR {sel_rand['selected_night_rain_recall']:.3f})")
    print("Đã ghi results/stretch_st2_hard_mining.json và results/fig_st2_hard_mining.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
