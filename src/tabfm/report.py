"""Summaries of the tabular-FM detectors beside the study's nine families (and the LoRA / zero-shot time-series FMs).

Reads (folders default to fraudadv.paths: RUNS, RUNS_CONSISTENT, TABFM_RUNS, TABFM_RUNS_CONSISTENT, FM_ADAPT_MODELS)
  study:   <study-runs>/<d>/<fam>/metrics.json, <study-runs>/<d>/attacks/results*.csv, robust_auc_{all,fm}.csv
           <study-consistent>/<d>/attacks/results_consistent*.csv (IEEE-CIS, PaySim, Sparkov)
           <adapt>/<d>/<fam>/metrics.json (chronos2_lora, timesfm_lora, chronos2_zs, timesfm_zs) when present
  new:     <tfm-runs>/<d>/<fam>/metrics.json, <tfm-runs>/<d>/attacks/results_<fam>.csv,
           <tfm-consistent>/<d>/attacks/results_<fam>.csv
           <tfm-runs|tfm-consistent>/<d>/attacks/robust_auc_rauc_<be>.csv          (tabfm.rauc)
           <tfm-runs|tfm-consistent>/<d>/defenses/results[_consistent]_<be>.csv    (tabfm.defend)
           <tfm-runs|tfm-consistent>/<d>/attacks/transfer_<mode>_tfm.npz           (tabfm.transfer_x merge)
           <tfm-runs>/<d>/<lora fam>/metrics_seed<k>.json                         (val_curve from tabfm.train)
Writes   <out>/clean.csv, worst.csv (worst case at each eps, U/C/K), by_attack_eps025.csv, robust.csv,
         defenses.csv (worst-case ASR per defense), transfer.csv (long: source, target, T, N), lora.csv
         (default out: TABFM_REPORT). fraudadv.report.all_detectors, supp_all and tabfm.tables read them.
usage: python -m tabfm.report [--study-runs DIR] [--study-consistent DIR] [--tfm-runs DIR] [--tfm-consistent DIR]
                              [--adapt DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

DS = ["ulb", "ieee_cis", "sparkov", "tabformer", "paysim", "baf"]
STUDY_FAMS = ["xgboost", "catboost", "mlp", "ft_transformer", "ivis", "hgnn", "hgt", "chronos2", "timesfm"]
TFM = ["tabicl", "tabpfn", "tabicl_lora", "tabpfn_lora"]
WORST = "worst case (all attacks)"
MODE = {"unconstrained": "U", "constrained": "C", "consistent": "K"}


def clean_rows(root, fams, src):
    out = []
    for d in DS:
        for f in fams:
            p = Path(root) / d / f / "metrics.json"
            if not p.exists():
                continue
            m = json.loads(p.read_text())
            m = m if isinstance(m, list) else [m]
            df = pd.DataFrame(m)
            r = dict(dataset=d, model=f, source=src, seeds=len(df))
            for k in ("auc", "auprc", "ks", "recall@1%fpr", "auc_usd", "ks_usd"):
                if k in df:
                    r[k], r[k + "_sd"] = float(df[k].mean()), float(df[k].std(ddof=0))
            out.append(r)
    return out


def grid_rows(files, src):
    dfs = []
    for p in files:
        try:
            dfs.append(pd.read_csv(p).assign(source=src, file=os.path.basename(p)))
        except Exception:
            pass
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    return df.drop_duplicates(["dataset", "model", "mode", "attack", "eps"], keep="last")


def _glob_csv(pattern, **extra):
    dfs = []
    for p in sorted(glob.glob(pattern)):
        try:
            dfs.append(pd.read_csv(p).assign(file=os.path.basename(p), **extra))
        except Exception:
            pass
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def robust_rows(tfm_runs, tfm_cons, study_runs):
    """Robust AUC (scores after the worst-case attack on every fraud, legits untouched) per (model, mode, eps)."""
    R = [_glob_csv(f"{r}/*/attacks/robust_auc_rauc_*.csv", source="tfm") for r in (tfm_runs, tfm_cons)]
    R += [_glob_csv(f"{study_runs}/*/attacks/robust_auc_{k}.csv", source="study") for k in ("all", "fm")]
    R = pd.concat([r for r in R if len(r)], ignore_index=True) if any(len(r) for r in R) else pd.DataFrame()
    if len(R):
        R = R.drop_duplicates(["dataset", "model", "mode", "eps"], keep="last")
    return R


def defense_rows(tfm_runs, tfm_cons):
    parts = [d for d in (_glob_csv(f"{tfm_runs}/*/defenses/results_*.csv"),
                         _glob_csv(f"{tfm_cons}/*/defenses/results_consistent_*.csv")) if len(d)]
    D = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not len(D):
        return D
    # results_xmode_<be>.csv (defended models under the other attacker) belong to the meta-learner paper, not here
    D = D[~D["file"].str.startswith("results_xmode_")]
    D = D[D["attack"] == WORST].drop_duplicates(["dataset", "model", "defense", "mode", "eps"], keep="last")
    return D.assign(m=D["mode"].map(MODE))


def transfer_rows(tfm_runs, tfm_cons):
    out = []
    for p in sorted(glob.glob(f"{tfm_runs}/*/attacks/transfer_*_tfm.npz") + glob.glob(f"{tfm_cons}/*/attacks/transfer_*_tfm.npz")):
        z = np.load(p)
        ds = Path(p).parent.parent.name
        mode = Path(p).name[len("transfer_"):-len("_tfm.npz")]
        fams = [str(f) for f in z["families"]]
        for i, s_ in enumerate(fams):
            for j, t in enumerate(fams):
                if i != j and not np.isnan(z["T"][i, j]):
                    out.append(dict(dataset=ds, mode=mode, m=MODE.get(mode, mode), source=s_, target=t,
                                    T=float(z["T"][i, j]), N=int(z["N"][i, j]),
                                    pair=("tfm->tfm" if s_ in TFM and t in TFM else "tfm->study" if s_ in TFM
                                          else "study->tfm" if t in TFM else "study->study")))
    return pd.DataFrame(out)


def selected_epoch(curve, min_delta=1e-4):
    """The vendor loops' early-stopping choice: curve[0] is the pretrained baseline (never kept under FORCE_FT);
    an epoch replaces the best only if it beats it by more than min_delta, in order."""
    best, k = -np.inf, None
    for e, v in enumerate(curve[1:], 1):
        if v > best + min_delta:
            best, k = v, e
    return k, best


def lora_rows(tfm_runs):
    out = []
    for p in sorted(glob.glob(f"{tfm_runs}/*/*_lora/metrics_seed*.json")):
        m = json.loads(Path(p).read_text())
        c = m.get("val_curve")
        if not c:
            continue
        k, best = selected_epoch(c)
        out.append(dict(dataset=Path(p).parent.parent.name, model=Path(p).parent.name,
                        seed=int(Path(p).stem.split("seed")[1]), val_baseline=c[0], val_selected=best,
                        selected_epoch=k, epochs_run=len(c) - 1, argmax_epoch=int(np.argmax(c[1:])) + 1,
                        gain=best - c[0], ft_chunk_rows=m.get("ft_chunk_rows"), ft_seconds=m.get("ft_seconds"),
                        test_auc=m.get("auc"), test_auprc=m.get("auprc"), test_recall=m.get("recall@1%fpr")))
    return pd.DataFrame(out)


def main(study_runs, study_cons, tfm_runs, tfm_cons, out, adapt=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    clean = clean_rows(study_runs, STUDY_FAMS, "study") + clean_rows(tfm_runs, TFM, "tfm")
    if adapt:
        clean += clean_rows(adapt, ["chronos2_lora", "timesfm_lora", "chronos2_zs", "timesfm_zs"], "fm_adapt")
    pd.DataFrame(clean).to_csv(out / "clean.csv", index=False)
    S = []
    for d in DS:
        S.append(grid_rows(glob.glob(f"{study_runs}/{d}/attacks/results*.csv"), "study"))
        S.append(grid_rows(glob.glob(f"{study_cons}/{d}/attacks/results_consistent*.csv"), "study"))
        S.append(grid_rows(glob.glob(f"{tfm_runs}/{d}/attacks/results_*.csv"), "tfm"))
        S.append(grid_rows(glob.glob(f"{tfm_cons}/{d}/attacks/results_*.csv"), "tfm"))
    G = pd.concat([s for s in S if len(s)], ignore_index=True)
    G = G[~G["file"].str.startswith("partial")]
    W = G[G["attack"] == WORST].copy()
    W["m"] = W["mode"].map(MODE)
    W[["dataset", "model", "m", "eps", "n", "n_detected", "asr", "asr_usd", "clean_auc", "robust_auc", "source"]] \
        .sort_values(["dataset", "model", "m", "eps"]).to_csv(out / "worst.csv", index=False)
    # ASR by attack at eps 0.25 (white-box share of worst case)
    A = G[np.isclose(G["eps"], 0.25)].pivot_table(index=["dataset", "model", "mode"], columns="attack", values="asr")
    A.to_csv(out / "by_attack_eps025.csv")
    for name, df in (("robust", robust_rows(tfm_runs, tfm_cons, study_runs)), ("defenses", defense_rows(tfm_runs, tfm_cons)),
                     ("transfer", transfer_rows(tfm_runs, tfm_cons)), ("lora", lora_rows(tfm_runs))):
        df.to_csv(out / f"{name}.csv", index=False)
        print(name, len(df), "rows", flush=True)
    print(pd.DataFrame(clean)[["dataset", "model", "auprc", "recall@1%fpr"]].pivot(index="model", columns="dataset").round(3).to_string())
    print(W[np.isclose(W["eps"], 0.25)].pivot_table(index="model", columns=["dataset", "m"], values="asr").round(2).to_string())


if __name__ == "__main__":
    from fraudadv.paths import FM_ADAPT_MODELS, RUNS, RUNS_CONSISTENT, TABFM_REPORT, TABFM_RUNS, TABFM_RUNS_CONSISTENT
    ap = argparse.ArgumentParser(description="Summaries of the tabular-FM detectors (CSV).")
    ap.add_argument("--study-runs", default=str(RUNS))
    ap.add_argument("--study-consistent", default=str(RUNS_CONSISTENT))
    ap.add_argument("--tfm-runs", default=str(TABFM_RUNS))
    ap.add_argument("--tfm-consistent", default=str(TABFM_RUNS_CONSISTENT))
    ap.add_argument("--adapt", default=str(FM_ADAPT_MODELS), help="LoRA / zero-shot Chronos-2 and TimesFM models")
    ap.add_argument("--out", default=str(TABFM_REPORT))
    o = ap.parse_args()
    main(o.study_runs, o.study_consistent, o.tfm_runs, o.tfm_consistent, o.out, o.adapt if Path(o.adapt).exists() else None)
