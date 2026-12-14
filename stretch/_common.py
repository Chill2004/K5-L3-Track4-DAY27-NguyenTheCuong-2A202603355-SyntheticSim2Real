"""Hàm dùng chung cho các script mở rộng ST1, ST2 (tái hiện đúng pipeline CP5 của run.py all)."""
from __future__ import annotations

import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

import numpy as np  # noqa: E402

from lib.io import load_pack  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

RES = LAB / "results"
ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)  # giống run.py
MAX_DAY_DROP = 0.04  # giống run.py


def load(data: str | None):
    return load_pack(Path(data) if data else LAB / "data" / "my_data")


def split(pack):
    R = pack.real
    hv = R["honest_val_mask"].astype(bool)
    return R["emb"][~hv], R["label"][~hv], R["emb"][hv], R["label"][hv], R["slice_id"][hv]


def adapted_sim(pack):
    S, R = pack.sim, pack.real
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    return sim_adapt.apply_targeted_dr(csX, gs, seed=12), csy


def curated_gen(pack, X_va, min_iou=0.60, min_score=0.55, max_ghosts=0):
    G = pack.gen
    tk, rep = label_trust.filter_label_trust(G, min_iou=min_iou, min_score=min_score, max_ghosts=max_ghosts)
    gk, st = curation.dedup_and_decontaminate(G["emb"], tk, X_va)
    return gk, rep, st


def sweep(X_tr, y_tr, X_va, y_va, sl_va, cur_X, cur_y, alphas=ALPHAS) -> list[dict]:
    rows = []
    for a in alphas:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
        mh = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, mh.predict_proba(X_va), sl_va)
        rows.append({
            "alpha": a,
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "macro_recall": sm["macro_recall"],
        })
    return rows
