"""The supplement's per-detector tables and the robustness curves with every detector: the nine study families beside
the LoRA-tuned and zero-shot Chronos-2 / TimesFM 2.5 and the tabular foundation models TabICLv2 and TabPFN-3.5
(untrained and LoRA-tuned), as fraudadv.report.all_detectors does for the main tables.

Inputs
  - the nine families: RUNS/<d>/attacks/results*.csv, history*.csv, robust_auc*.csv (the study's own files)
  - LoRA and zero-shot Chronos-2 / TimesFM: FM_ADAPT_RUNS/<d>/attacks/results_full_{lora_<backbone>,zs}_{u,c}.csv,
    history_{lora,zs}_*.csv, robust_auc_{lora_<backbone>,zs}.csv
  - TabICLv2 / TabPFN-3.5: TABFM_RUNS/<d>/attacks/results_<model>.csv, history_tfm_<model>.csv,
    robust_auc_rauc_<model>.csv (python -m tabfm.*, same columns as the study's)
  - the consistent attacker (IEEE-CIS, Sparkov, PaySim): RUNS_CONSISTENT, FM_ADAPT_CONSISTENT/<d>/ and
    TABFM_RUNS_CONSISTENT/<d>/attacks/

Outputs (reports/tables/ unless noted; rates are shares in [0, 1]; note: 'none' = the detector flags no fraud, so
there is no rate; 'few' = fewer than ten detected frauds, printed in parentheses in the paper)
  survey_full_all.csv      Table S-XVIII   ASR by attack, detector, setting and budget, mean over the n datasets
  perdataset_all.csv       Tables S-VI to S-XVII  per dataset and setting (U: even, C: odd table numbers):
                           ASR by attack, detector and budget; robust AUC and KS at eps 0.25 (minimum-effort attack)
  history_all.csv          Table S-XIX     history injection, best of four amounts, k = 1, 2, 4, 8
  robustauc_all.csv        Table S-XLVII   ranking metrics under attack, mean over datasets (constrained)
  robustaucfull_all.csv    Tables S-XLVIII and S-XLIX  the same per dataset and setting
  reports/fig_robust_curves_all_{constrained,unconstrained}.{pdf,png}  Figures S1 and S2
  consistent attacker:
  cons_summary_all.csv     Table S-XXI     C beside K per attack, history at k = 8, best defense, mean over detectors
  cons_perdataset_all.csv  Tables S-XXII to S-XXIV  every attack, detector and budget, C beside K
  cons_history_all.csv     Table S-XXVI    history injection with the study's (S) and repaired (K) warm-up records
  cons_robustauc_all.csv   Table S-XXV     score-minimizing attacker, C beside K

  python -m fraudadv.report.supp_all
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fraudadv.paths import (REPORTS, RUNS, RUNS_CONSISTENT, TABFM_RUNS, TABFM_RUNS_CONSISTENT,
                            fm_adapt_consistent_dirs)
from fraudadv.report.all_detectors import (CLASS, FM_ADAPT_CONSISTENT, FM_ADAPT_RUNS, NAME, ORDER, TABFM_REPORT, TAG,
                                           TFMS, VARIANTS, _write, detection_note)
from fraudadv.report.consistent_tables import (ATTACK_ORDER, EPS, EPS_GRID, K_DATASETS, LETTER, WORST,
                                               defenses_consistent, defenses_study)
from fraudadv.report.make_report import DS, DS_NAME, load_attacks

ATTACK_SHORT = {"white-box (PGD)": "White-box APGD", "white-box (AATS)": "White-box AATS",
                "white-box (AATS + exact MILP)": "White-box AATS+MILP", "score black-box (Square)": "Score (Square)",
                "decision black-box (HopSkipJump)": "Decision (HSJ)", WORST: "Worst case"}


def _read(paths):
    """The non-empty CSVs among paths in one frame (None if there are none). Rates stay as the run files store them
    (0 where nothing is detected; the note column marks those rows 'none')."""
    fr = [pd.read_csv(p) for p in paths if Path(p).exists() and Path(p).stat().st_size > 1]
    fr = [f for f in fr if len(f)]
    return pd.concat(fr, ignore_index=True) if fr else None


def _models(g):
    return [f for f in ORDER if f in set(g["model"])]


def _sorted(T, keys):
    """Rows in the paper's order: datasets as DS, attacks as ATTACK_ORDER, detectors as ORDER."""
    o = {"dataset": DS, "attack": ATTACK_ORDER, "model": ORDER}
    for k in reversed(keys):
        T = T.sort_values(k, key=lambda s, k=k: s.map({x: i for i, x in enumerate(o[k])}) if k in o else s,
                          kind="stable")
    return T.reset_index(drop=True)


# ---------------------------------------------------------------- reading

def grid_uc():
    """Every U and C grid row of every detector, all attacks and budgets."""
    rows = []
    A = load_attacks()
    if not A.empty:
        rows.append(A[A["mode"].isin(["unconstrained", "constrained"]) & A["model"].isin(ORDER)])
    for d in DS:
        for f in VARIANTS:
            g = _read([FM_ADAPT_RUNS / d / "attacks" / f"results_full_{TAG[f]}_{m}.csv" for m in ("u", "c")])
            if g is not None:
                rows.append(g[g["model"] == f])
        for f in TFMS:
            g = _read([TABFM_RUNS / d / "attacks" / f"results_{f}.csv"])
            if g is not None:
                rows.append(g[g["model"] == f])
    G = pd.concat(rows, ignore_index=True)
    G = G[G["mode"].isin(["unconstrained", "constrained"])]
    return G.drop_duplicates(["dataset", "model", "mode", "attack", "eps"])


def history_all():
    """History injection of every detector (study records): the best of the four candidate amounts per k."""
    fr = []
    for d in DS:
        att = RUNS / d / "attacks"
        fr += [att / "history.csv"] + sorted(att.glob("history_fm_*.csv"))
        va = FM_ADAPT_RUNS / d / "attacks"
        fr += sorted(va.glob("history_lora_*.csv")) + sorted(va.glob("history_zs_*.csv"))
        fr += [TABFM_RUNS / d / "attacks" / f"history_tfm_{f}.csv" for f in TFMS]
    H = _read(fr)
    if H is None:
        return pd.DataFrame()
    H = H[H["model"].isin(ORDER) & H["attack"].str.startswith("best")]
    return H.drop_duplicates(["dataset", "model", "k"])


def robust_all():
    """The score-minimizing attacker's ranking metrics at eps 0.25, every detector, U and C."""
    fr = []
    for d in DS:
        fr += sorted((RUNS / d / "attacks").glob("robust_auc*.csv"))
        fr += sorted((FM_ADAPT_RUNS / d / "attacks").glob("robust_auc_*.csv"))
        fr += sorted((TABFM_RUNS / d / "attacks").glob("robust_auc_rauc_*.csv"))
    R = _read(fr)
    if R is None:
        return pd.DataFrame()
    R = R[R["model"].isin(ORDER) & np.isclose(R["eps"], EPS)]
    return R.drop_duplicates(["dataset", "model", "mode"], keep="last")


def grid_k():
    """Every K grid row of every detector on the K datasets."""
    fr = []
    for d in K_DATASETS:
        fr += sorted((RUNS_CONSISTENT / d / "attacks").glob("results_consistent_*.csv"))
        fr += [p for k_dir in fm_adapt_consistent_dirs(d) for p in sorted(k_dir.glob("results_consistent_*.csv"))]
        fr += [TABFM_RUNS_CONSISTENT / d / "attacks" / f"results_{f}.csv" for f in TFMS]
    K = _read(fr)
    if K is None:
        return pd.DataFrame()
    K = K[K["model"].isin(ORDER) & (K["mode"] == "consistent")]
    return K.drop_duplicates(["dataset", "model", "attack", "eps"])


def history_k():
    """History injection with repaired (realizable) warm-up records, on the K datasets."""
    fr = []
    for d in K_DATASETS:
        fr += sorted((RUNS_CONSISTENT / d / "attacks").glob("history_consistent*.csv"))
        fr += [p for k_dir in fm_adapt_consistent_dirs(d) for p in sorted(k_dir.glob("history_consistent_fm_*.csv"))]
        fr += [TABFM_RUNS_CONSISTENT / d / "attacks" / f"history_consistent_tfm_{f}.csv" for f in TFMS]
    H = _read(fr)
    if H is None:
        return pd.DataFrame()
    H = H[H["model"].isin(ORDER) & H["attack"].str.startswith("best")]
    return H.drop_duplicates(["dataset", "model", "k"])


def robust_k():
    """The score-minimizing consistent attacker's ranking metrics at eps 0.25."""
    fr = []
    for d in K_DATASETS:
        fr += sorted((RUNS_CONSISTENT / d / "attacks").glob("robust_auc_consistent*.csv"))
        fr += [p for k_dir in fm_adapt_consistent_dirs(d) for p in sorted(k_dir.glob("robust_auc_consistent_*.csv"))]
        fr += sorted((TABFM_RUNS_CONSISTENT / d / "attacks").glob("robust_auc_rauc_*.csv"))
    R = _read(fr)
    if R is None:
        return pd.DataFrame()
    R = R[R["model"].isin(ORDER) & np.isclose(R["eps"], EPS) & (R["mode"] == "consistent")]
    return R.drop_duplicates(["dataset", "model"], keep="last")


def defenses_ck():
    """Worst case at eps 0.25 of every defended detector on the K datasets: C and K rows."""
    fr = [defenses_study().assign(mode="constrained"), defenses_consistent().assign(mode="consistent")]
    for d in K_DATASETS:
        c = _read(sorted((FM_ADAPT_RUNS / d / "defenses").glob("results*.csv")))
        if c is not None:
            fr.append(c[c["mode"] == "constrained"])
        k = _read(sorted((FM_ADAPT_CONSISTENT / d / "defenses").glob("results_consistent*.csv")))
        if k is not None:
            fr.append(k[k["mode"] == "consistent"])
    t = TABFM_REPORT / "defenses.csv"
    if t.exists():
        T = pd.read_csv(t)
        T = T[T["model"].isin(TFMS) & T["m"].isin(["C", "K"])]
        fr.append(T.assign(mode=T["m"].map({"C": "constrained", "K": "consistent"})))
    D = pd.concat([f for f in fr if len(f)], ignore_index=True)
    D = D[(D["attack"] == WORST) & np.isclose(D["eps"], EPS) & D["dataset"].isin(K_DATASETS) & D["model"].isin(ORDER)]
    return D.drop_duplicates(["dataset", "model", "defense", "mode"], keep="last")


# ---------------------------------------------------------------- U and C tables

def survey_full(G, eps_list=(0.1, 0.25, 0.5)):
    """Table S-XVIII: mean ASR (and dollar-weighted ASR) over the datasets each detector ran on, by attack, detector,
    setting and budget. A dataset where the detector flags no fraud is left out of its mean. The paper prints the
    dollar-weighted column at eps 0.25 only."""
    S = G[G["eps"].isin(eps_list) & (G["n_detected"].fillna(1) > 0)]
    M = S.groupby(["mode", "attack", "model", "eps"]).agg(asr=("asr", "mean"), asr_usd=("asr_usd", "mean"),
                                                          n_datasets=("dataset", "nunique")).reset_index()
    M = M[M["attack"].isin(ATTACK_ORDER)]
    M = M.assign(attack_short=M["attack"].map(ATTACK_SHORT), detector=M["model"].map(NAME))
    M = _sorted(M, ["mode", "attack", "model", "eps"])
    M = M.sort_values("mode", key=lambda s: s.map({"unconstrained": 0, "constrained": 1}), kind="stable")
    return _write(M[["mode", "attack", "attack_short", "model", "detector", "eps", "asr", "asr_usd", "n_datasets"]],
                  "survey_full_all.csv")


def perdataset(G):
    """Tables S-VI to S-XVII: one table per dataset and setting, every attack, detector and budget, with the robust AUC
    and KS of the minimum-effort attack (the paper prints them at eps 0.25)."""
    g = G[G["eps"].isin(EPS_GRID) & G["attack"].isin(ATTACK_ORDER)].copy()
    g["note"] = g["n_detected"].map(detection_note)
    g = g.assign(attack_short=g["attack"].map(ATTACK_SHORT), detector=g["model"].map(NAME))
    cols = ["dataset", "mode", "attack", "attack_short", "model", "detector", "eps", "asr", "n_detected", "note",
            "robust_auc"] + (["robust_ks"] if "robust_ks" in g else [])
    g = _sorted(g[cols], ["dataset", "attack", "model", "eps"])
    g = g.sort_values(["dataset", "mode"], key=lambda s: s.map({d: i for i, d in enumerate(DS)}) if s.name == "dataset"
                      else s.map({"unconstrained": 0, "constrained": 1}), kind="stable")
    return _write(g, "perdataset_all.csv")


def history(H):
    """Table S-XIX: ASR on detected frauds after k innocuous same-card transactions, best of four candidate amounts.
    ULB and BAF have no entity history to inject into."""
    if H.empty:
        return H
    H = H[H["k"].isin([1, 2, 4, 8])].copy()
    H["note"] = H["n_detected"].map(detection_note)
    H = H.assign(detector=H["model"].map(NAME))
    return _write(_sorted(H[["dataset", "model", "detector", "k", "asr", "n_detected", "note"]],
                          ["dataset", "model", "k"]), "history_all.csv")


def _joined(G, R):
    """The score-minimizing attacker's rows (R) with the minimum-effort worst case of the same detector and setting."""
    W = G[(G["attack"] == WORST) & np.isclose(G["eps"], EPS)]
    W = W.assign(dauc_min_effort=W["robust_auc"] - W["clean_auc"],
                 dks_min_effort=(W["robust_ks"] - W["clean_ks"]) if "robust_ks" in W else np.nan)
    W = W[["dataset", "model", "mode", "asr", "n_detected", "dauc_min_effort", "dks_min_effort"]]
    J = R.merge(W, on=["dataset", "model", "mode"], how="left")
    return J.assign(dauc=J["robust_auc"] - J["clean_auc"], dauc_usd=J["robust_auc_usd"] - J["clean_auc_usd"],
                    dks=J["robust_ks"] - J["clean_ks"], dks_usd=J["robust_ks_usd"] - J["clean_ks_usd"],
                    detector=J["model"].map(NAME))


def robust_tables(G, R):
    """Table S-XLVII (constrained, mean over datasets: change in AUC and KS under the minimum-effort and the
    score-minimizing attacker, with the minimum-effort ASR) and Tables S-XLVIII/S-XLIX (per dataset and setting)."""
    if R.empty:
        return
    J = _joined(G, R)
    C = J[J["mode"] == "constrained"]
    rows = []
    for f in _models(C):
        g = C[C["model"] == f]
        rows.append(dict(model=f, detector=NAME[f], asr=g.loc[g["n_detected"].fillna(1) > 0, "asr"].mean(),
                         dauc_min_effort=g["dauc_min_effort"].mean(), dauc=g["dauc"].mean(),
                         dauc_usd=g["dauc_usd"].mean(), dks_min_effort=g["dks_min_effort"].mean(),
                         dks=g["dks"].mean(), dks_usd=g["dks_usd"].mean(), n_datasets=g["dataset"].nunique()))
    _write(pd.DataFrame(rows), "robustauc_all.csv")
    J = J.assign(note=J["n_detected"].map(detection_note))
    full = J[["dataset", "model", "detector", "mode", "clean_auc", "clean_ks", "asr", "n_detected", "note", "dauc",
              "dauc_usd", "dks", "dks_usd"]]
    full = _sorted(full, ["dataset", "model"])
    full = full.sort_values(["dataset", "model", "mode"], kind="stable",
                            key=lambda s: s.map({d: i for i, d in enumerate(DS)}) if s.name == "dataset"
                            else s.map({f: i for i, f in enumerate(ORDER)}) if s.name == "model"
                            else s.map({"constrained": 0, "unconstrained": 1}))
    _write(full, "robustaucfull_all.csv")


# ---------------------------------------------------------------- the consistent attacker (K)

def cons_summary(G, K):
    """Table S-XXI: mean ASR at eps 0.25 over the detectors each attack applies to, C beside K on each K dataset;
    history injection at k = 8 with the study's (C column) and repaired (K column) records; best defense: each
    detector's lowest defended worst case, averaged."""
    A = pd.concat([G[G["mode"] == "constrained"], K], ignore_index=True)
    A = A[A["dataset"].isin(K_DATASETS) & np.isclose(A["eps"], EPS) & (A["n_detected"].fillna(1) > 0)]
    S, H = history_all(), history_k()
    D = defenses_ck()
    D = D[D["defense"] != "none"]
    rows = []
    for d in K_DATASETS:
        for m in ("constrained", "consistent"):
            for atk in ATTACK_ORDER:
                v = A[(A["dataset"] == d) & (A["mode"] == m) & (A["attack"] == atk)]["asr"]
                rows.append(dict(row=ATTACK_SHORT[atk], dataset=d, attacker=LETTER[m], asr=v.mean() if len(v) else np.nan,
                                 n_detectors=len(v)))
            X = S if m == "constrained" else H
            v = X[(X["dataset"] == d) & (X["k"] == 8)]["asr"] if len(X) else pd.Series(dtype=float)
            rows.append(dict(row="History, k=8", dataset=d, attacker=LETTER[m], asr=v.mean() if len(v) else np.nan,
                             n_detectors=len(v)))
            v = D[(D["dataset"] == d) & (D["mode"] == m)].groupby("model")["asr"].min()
            rows.append(dict(row="Best defense", dataset=d, attacker=LETTER[m], asr=v.mean() if len(v) else np.nan,
                             n_detectors=len(v)))
    T = pd.DataFrame(rows)
    keep = T.groupby("row")["asr"].transform(lambda s: s.notna().any())
    order = [ATTACK_SHORT[a] for a in ATTACK_ORDER] + ["History, k=8", "Best defense"]
    T = T[keep].sort_values("row", key=lambda s: s.map(order.index), kind="stable")
    return _write(T.reset_index(drop=True), "cons_summary_all.csv")


def cons_perdataset(G, K):
    """Tables S-XXII to S-XXIV: every attack, detector and budget on the K datasets, C beside K, with the robust AUC
    and KS of the minimum-effort attack. Only detectors that ran under K are listed."""
    A = pd.concat([G[G["dataset"].isin(K_DATASETS) & (G["mode"] == "constrained")], K], ignore_index=True)
    A = A[A["eps"].isin(EPS_GRID) & A["attack"].isin(ATTACK_ORDER)]
    ran = K[["dataset", "attack", "model"]].drop_duplicates()
    A = A.merge(ran, on=["dataset", "attack", "model"])
    A = A.assign(attacker=A["mode"].map(LETTER), attack_short=A["attack"].map(ATTACK_SHORT),
                 detector=A["model"].map(NAME), note=A["n_detected"].map(detection_note))
    cols = ["dataset", "attack", "attack_short", "model", "detector", "attacker", "eps", "asr", "n_detected", "note",
            "robust_auc"] + (["robust_ks"] if "robust_ks" in A else [])
    A = _sorted(A[cols].sort_values(["attacker", "eps"]), ["dataset", "attack", "model"])
    return _write(A, "cons_perdataset_all.csv")


def cons_history():
    """Table S-XXVI: history injection as in Table S-XIX with the study's records (S) and with every injected record
    repaired (K); repaired = frauds whose warm-up needed a repair at k = 8."""
    S, H = history_all(), history_k()
    if H.empty:
        return H
    rows = []
    for d in K_DATASETS:
        h = H[H["dataset"] == d]
        s = S[S["dataset"] == d] if len(S) else S
        for f in _models(h):
            for rec, X in (("S", s), ("K", h)):
                x = X[X["model"] == f] if len(X) else X
                for r in x[x["k"].isin([1, 2, 4, 8])].itertuples():
                    rows.append(dict(dataset=d, model=f, detector=NAME[f], records=rec, k=r.k, asr=r.asr,
                                     n_detected=r.n_detected, note=detection_note(r.n_detected),
                                     repaired=getattr(r, "repaired", np.nan) if rec == "K" and r.k == 8 else np.nan))
    return _write(pd.DataFrame(rows), "cons_history_all.csv")


def cons_robustauc(Rc):
    """Table S-XXV: change in AUC and KS (unit- and dollar-weighted) under the score-minimizing attacker at eps 0.25,
    C beside K, on the same fraud subsets. Only detectors that ran under K are listed."""
    Rk = robust_k()
    if Rk.empty:
        return Rk
    R = pd.concat([Rc[Rc["dataset"].isin(K_DATASETS) & (Rc["mode"] == "constrained")], Rk], ignore_index=True)
    R = R.merge(Rk[["dataset", "model"]].drop_duplicates(), on=["dataset", "model"])
    R = R.assign(attacker=R["mode"].map(LETTER), detector=R["model"].map(NAME),
                 dauc=R["robust_auc"] - R["clean_auc"], dauc_usd=R["robust_auc_usd"] - R["clean_auc_usd"],
                 dks=R["robust_ks"] - R["clean_ks"], dks_usd=R["robust_ks_usd"] - R["clean_ks_usd"])
    R = _sorted(R[["dataset", "model", "detector", "attacker", "dauc", "dauc_usd", "dks", "dks_usd"]]
                .sort_values("attacker"), ["dataset", "model"])
    return _write(R, "cons_robustauc_all.csv")


# ---------------------------------------------------------------- Figures S1 and S2

# class colours (trees, deep tabular, graph, time-series FMs, tabular FMs); marker and dash: member within the class;
# for the foundation models: frozen / untrained solid, LoRA dashed, zero-shot dotted
CLASS_COLOR = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
STYLE = {"xgboost": ("o", "-"), "catboost": ("s", "--"), "mlp": ("o", "-"), "ft_transformer": ("s", "--"),
         "ivis": ("^", ":"), "hgnn": ("o", "-"), "hgt": ("s", "--"),
         "chronos2": ("o", "-"), "chronos2_lora": ("o", "--"), "chronos2_zs": ("o", ":"),
         "timesfm": ("s", "-"), "timesfm_lora": ("s", "--"), "timesfm_zs": ("s", ":"),
         "tabicl": ("D", "-"), "tabicl_lora": ("D", "--"), "tabpfn": ("v", "-"), "tabpfn_lora": ("v", "--")}
LEGEND = {**NAME, "timesfm": "TimesFM", "timesfm_lora": "TimesFM LoRA", "timesfm_zs": "TimesFM zero-shot"}


def fig_curves(G, mode):
    """Figure S1 (constrained) and S2 (unconstrained): worst-case ASR against eps, one panel per dataset, one line per
    detector: reports/fig_robust_curves_all_<mode>.{pdf,png}. Points where a detector flags no fraud are left out."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter, NullLocator

    from fraudadv.report.make_report import _style
    _style(plt)
    g = G[(G["mode"] == mode) & (G["attack"] == WORST) & (G["n_detected"].fillna(1) > 0)]
    ds = [d for d in DS if d in set(g["dataset"])]
    cols, rows = 3, int(np.ceil(len(ds) / 3))
    fig, axes = plt.subplots(rows, cols, figsize=(7.16, 2.15 * rows + 0.9), squeeze=False, sharey=True)
    shown = []
    for k, d in enumerate(ds):
        ax = axes[k // cols][k % cols]
        for f in ORDER:
            c = g[(g["dataset"] == d) & (g["model"] == f)].sort_values("eps")
            if c.empty:
                continue
            m, ls = STYLE[f]
            ax.plot(c["eps"], c["asr"], color=CLASS_COLOR[CLASS[f]], marker=m, linestyle=ls, markersize=3.2,
                    linewidth=1.2, markerfacecolor="white" if ls == ":" else CLASS_COLOR[CLASS[f]])
            if f not in shown:
                shown.append(f)
        ax.set_xscale("log")
        ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1.0], ["0.05", "0.1", "0.25", "0.5", "1"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.6)
        ax.set_title(DS_NAME[d], fontsize=8.5, loc="left")
        if k // cols == rows - 1:
            ax.set_xlabel("ε (L∞, feature s.d.)", fontsize=8)
        if k % cols == 0:
            ax.set_ylabel("attack success rate", fontsize=8)
        ax.tick_params(labelsize=7)
    for k in range(len(ds), rows * cols):
        axes[k // cols][k % cols].axis("off")
    # one legend column per group (trees, deep tabular, graph, Chronos-2, TimesFM, tabular foundation models), padded
    # with blank entries because matplotlib fills legend columns top to bottom
    groups = [["xgboost", "catboost"], ["mlp", "ft_transformer", "ivis"], ["hgnn", "hgt"],
              ["chronos2", "chronos2_lora", "chronos2_zs"], ["timesfm", "timesfm_lora", "timesfm_zs"], TFMS]
    groups = [[f for f in grp if f in shown] for grp in groups]
    groups = [grp for grp in groups if grp]
    nrow = max(len(grp) for grp in groups)
    handles, labels = [], []
    for grp in groups:
        for f in grp:
            handles.append(Line2D([], [], color=CLASS_COLOR[CLASS[f]], marker=STYLE[f][0], linestyle=STYLE[f][1],
                                  markersize=3.5, linewidth=1.2,
                                  markerfacecolor="white" if STYLE[f][1] == ":" else CLASS_COLOR[CLASS[f]]))
            labels.append(LEGEND[f])
        for _ in range(nrow - len(grp)):
            handles.append(Line2D([], [], linestyle="none"))
            labels.append("")
    fig.legend(handles, labels, loc="lower center", ncol=len(groups), fontsize=6.5, frameon=False, handlelength=2.6,
               columnspacing=1.0, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.15 if rows > 1 else 0.25, 1, 1))
    REPORTS.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(REPORTS / f"fig_robust_curves_all_{mode}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main():
    G = grid_uc()
    fig_curves(G, "constrained")                 # Figure S1
    fig_curves(G, "unconstrained")               # Figure S2
    survey_full(G)                               # Table S-XVIII
    perdataset(G)                                # Tables S-VI to S-XVII
    history(history_all())                       # Table S-XIX
    R = robust_all()
    robust_tables(G, R)                          # Tables S-XLVII to S-XLIX
    K = grid_k()
    if not K.empty:
        cons_summary(G, K)                       # Table S-XXI
        cons_perdataset(G, K)                    # Tables S-XXII to S-XXIV
        cons_history()                           # Table S-XXVI
        cons_robustauc(R)                        # Table S-XXV
    print("wrote survey_full_all, perdataset_all, history_all, robustauc_all, robustaucfull_all and cons_*_all to",
          REPORTS / "tables", "and fig_robust_curves_all_* to", REPORTS)


if __name__ == "__main__":
    main()
