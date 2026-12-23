"""How the foundation model is adapted, on all six datasets: Table S-XXXVI (continued in Table S-XXXVII).

Chronos-2 and TimesFM 2.5 as fraud detectors, three ways (fraudadv.models.foundation, foundation_adapt):
  frozen + head   the study's models: frozen encoder, MLP head on [tabular features, encoding]
  LoRA + head     rank-8 LoRA adapters on the encoder's attention projections, trained with the same head
  zero-shot       no training: the forecast surprise of the transaction's log-amount and log-gap given the card's history

One row per dataset and model: clean metrics (test means over three seeds; zero-shot is deterministic), detected frauds
among the attacked ones (constrained), worst-case ASR at eps 0.25 under U, C and K (K = C on ULB, TabFormer and BAF),
the RL memory attacker of the companion RL study (dollar reward, constrained, eps 0.25, whole fraud sample), history
injection with eight transactions, and robust recall = recall x (1 - worst-case ASR C).

Inputs
  - clean metrics and the grid: fraudadv.report.all_detectors (clean_all, grid_all); history: supp_all.history_all
  - RL memory attacker (a separate study, fraud-rl-attack): FRAUDADV_RL_RESULTS/results_usd_fm/<fam>/<d>/results_<d>.csv
    (frozen models) and FRAUDADV_RL_RESULTS/results_usd_adapt/<fam>/<d>/results_<d>.csv (variants; frozen on ULB and
    BAF). A missing file leaves the RL column empty.

Outputs
  reports/tables/fmadapt_all.csv   Tables S-XXXVI and S-XXXVII
  reports/pareto_extra_fm_adapt.csv  the foundation-model points of Figure S7 (frozen, LoRA, zero-shot, every
                                     defense) that the study's own Pareto inputs do not hold (fraudadv.report.pareto)

  python -m fraudadv.report.fmadapt_all
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from fraudadv.paths import REPO, REPORTS
from fraudadv.report.all_detectors import EPS, WORST, _write, clean_all, defenses_all, detection_note, grid_all
from fraudadv.report.make_report import DS
from fraudadv.report.supp_all import history_all

RL_ROOT = Path(os.environ.get("FRAUDADV_RL_RESULTS", REPO / "runs_rl"))
BACKBONES = [("chronos2", "Chronos-2"), ("timesfm", "TimesFM 2.5")]
ADAPT = [("", "frozen + head"), ("_lora", "LoRA + head"), ("_zs", "zero-shot")]
FMS = [b + s for b, _ in BACKBONES for s, _ in ADAPT]


def rl_mem(d, f):
    """(ASR, detected frauds) of the RL memory attacker on detector f, dataset d, or (nan, nan) when it did not run."""
    roots = ([RL_ROOT / "results_usd_fm" / f / d] if f in ("chronos2", "timesfm") else []) + \
            [RL_ROOT / "results_usd_adapt" / f / d]
    for r in roots:
        p = r / f"results_{d}.csv"
        if p.exists() and p.stat().st_size > 1:
            R = pd.read_csv(p)
            q = R[(R["model"] == f) & (R["mode"] == "constrained") & np.isclose(R["eps"], EPS) & (R["attacker"] == "rl_mem")]
            if len(q):
                return float(q["asr"].iloc[0]), int(q["n_detected"].iloc[0])
    return np.nan, np.nan


def rows():
    C = clean_all().set_index(["dataset", "model"])
    G = grid_all()
    W = G[(G["attack"] == WORST) & np.isclose(G["eps"], EPS)]
    H = history_all()
    H8 = H[H["k"] == 8].set_index(["dataset", "model"]) if len(H) else None
    out = []
    for d in DS:
        for b, bname in BACKBONES:
            for suf, aname in ADAPT:
                f = b + suf
                if (d, f) not in C.index:
                    continue
                c = C.loc[(d, f)]
                r = dict(dataset=d, backbone=bname, adaptation=aname, model=f, seeds=int(c["seeds"]), auc=c["auc"],
                         auprc=c["auprc"], recall=c["recall@1%fpr"])
                for m, mode in (("u", "unconstrained"), ("c", "constrained"), ("k", "consistent")):
                    g = W[(W["dataset"] == d) & (W["model"] == f) & (W["mode"] == mode)]
                    r[f"asr_{m}"] = float(g["asr"].iloc[0]) if len(g) else np.nan
                    r[f"n_detected_{m}"] = float(g["n_detected"].iloc[0]) if len(g) else np.nan
                r["asr_rl_mem"], r["n_detected_rl"] = rl_mem(d, f)
                h = H8.loc[(d, f)] if H8 is not None and (d, f) in H8.index else None
                r["asr_history_k8"] = float(h["asr"]) if h is not None else np.nan
                r["n_detected_history"] = float(h["n_detected"]) if h is not None and "n_detected" in h else np.nan
                r["robust_recall"] = r["recall"] * (1 - r["asr_c"]) if not np.isnan(r["asr_c"]) else np.nan
                # the paper prints (rate) below ten detected frauds and a null sign when none is detected
                r["note_c"] = detection_note(r["n_detected_c"])
                out.append(r)
    return pd.DataFrame(out)


def pareto_extra(T):
    """Points for Figure S7 that the study's tables do not hold: every defense row of a foundation model (the defended
    pipeline's own clean recall and AUC; worst case at eps 0.25, U on ULB, C elsewhere), then the undefended variants
    without a defense run (seed means)."""
    D = defenses_all()
    D = D[D["model"].isin(FMS)]
    rows = [dict(dataset=r["dataset"], model=r["model"], defense=r["defense"], recall=r["clean_recall@1%fpr"],
                 asr=r["asr"], auc=r["clean_auc"]) for _, r in D.iterrows()]
    have = {(r["dataset"], r["model"], r["defense"]) for r in rows}
    for r in T.itertuples():
        a = r.asr_u if r.dataset == "ulb" else r.asr_c
        if (r.dataset, r.model, "none") not in have and not pd.isna(a):
            rows.append(dict(dataset=r.dataset, model=r.model, defense="none", recall=r.recall, asr=a, auc=r.auc))
    E = pd.DataFrame(rows, columns=["dataset", "model", "defense", "recall", "asr", "auc"])
    old = set()
    p = REPORTS / "table7_defenses_by_dataset.csv"
    if p.exists():
        Q = pd.read_csv(p)
        old |= {tuple(x) for x in Q[["dataset", "model", "defense"]].itertuples(index=False)}
    p = REPORTS / "table6_worstcase_ci.csv"
    if p.exists():                                   # undefended models the study's clean and worst-case tables hold
        Q = pd.read_csv(p)
        old |= {(d, m, "none") for d, m in zip(Q["dataset"], Q["model"])}
    E = E[[(d, m, x) not in old for d, m, x in zip(E["dataset"], E["model"], E["defense"])]]
    REPORTS.mkdir(parents=True, exist_ok=True)
    E.round(4).to_csv(REPORTS / "pareto_extra_fm_adapt.csv", index=False)
    return E


def main():
    T = rows()
    _write(T, "fmadapt_all.csv")
    E = pareto_extra(T)
    print(T[["dataset", "model", "auc", "n_detected_c", "asr_u", "asr_c", "asr_k", "asr_rl_mem", "asr_history_k8",
             "robust_recall"]].round(3).to_string())
    print(len(E), "extra Pareto points in", REPORTS / "pareto_extra_fm_adapt.csv")


if __name__ == "__main__":
    main()
