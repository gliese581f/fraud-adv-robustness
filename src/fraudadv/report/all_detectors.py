"""Every detector side by side in the main tables: the nine study families, the LoRA-tuned and zero-shot versions of
Chronos-2 and TimesFM 2.5, and the tabular foundation models TabICLv2 and TabPFN-3.5 (untrained and LoRA-tuned).

Inputs
  - the nine families: the study's grid, its consistent arm and its defenses (fraudadv.report.consistent_tables)
  - LoRA and zero-shot Chronos-2 / TimesFM (FM_ADAPT_RUNS, FM_ADAPT_CONSISTENT, FM_ADAPT_MODELS; fraudadv.paths):
    <d>/attacks/results_full_{lora_<backbone>,zs}_{u,c}.csv (U and C), results_consistent_{lora_<backbone>,zs}.csv
    (K, on the K datasets), <d>/defenses/results*.csv, and the trained models' metrics
  - TabICLv2 and TabPFN-3.5: the tabular-foundation-model report TABFM_REPORT/{worst,by_attack_eps025,defenses,
    transfer,clean}.csv (python -m tabfm.report; the study models' rows in those files are not used)
  On ULB, TabFormer and BAF the consistent attacker equals the constrained one (K = C), as for the study families.

Outputs (reports/tables/ unless noted; rates are shares in [0, 1])
  worst_all.csv          Table III: worst case at eps 0.25 under U, C and K, per dataset and detector, with the number
                         of detected frauds (a rate over fewer than 10 is printed in parentheses, none: no rate) and
                         whether it is the lowest of its column
  worst_rank_all.csv     Table III, column Rank: mean normalized rank over the six K (or C) columns
  survey_all.csv         Table IV: mean ASR at eps 0.25 by attack group, detector and setting, over the n datasets
  defenses_all.csv       Table VI: per detector and dataset, undefended, best defense that changes training, squeezing
  defenses_ctx_all.csv   Table S-XLVI: every defense of the graph and time-series foundation models, C (U on ULB), K
                         where it differs, and the defended model's clean AUC
  clean_all.csv          Table S-IV: clean test metrics, mean and sample sd over seeds, every detector and dataset
  variant_numbers.csv    worst-case ASR (and dollar-weighted) of the variants and tabular FMs quoted in the text
  reports/fig_transfer_all{,_u,_k}.{pdf,png} and *_pairs.csv
                         Figure 1, Figures S3 and S4: transfer at eps 0.5 between every pair of detectors
  The full defense table of the tabular families (Table S-XLV) is reports/table7_defenses_by_dataset.csv
  (fraudadv.report.make_report).

  python -m fraudadv.report.all_detectors
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from fraudadv.paths import (FM_ADAPT_CONSISTENT, FM_ADAPT_MODELS, FM_ADAPT_RUNS, REPORTS, RUNS, RUNS_CONSISTENT,
                            TABFM_REPORT, fm_adapt_consistent_dirs)
from fraudadv.report.consistent_tables import EPS, K_DATASETS, LETTER, WORST, attackers_of, grid_three_attackers
from fraudadv.report.make_report import DS, DS_NAME

OUT = REPORTS / "tables"
ORDER = ["xgboost", "catboost", "mlp", "ft_transformer", "ivis", "hgnn", "hgt",
         "chronos2", "chronos2_lora", "chronos2_zs", "timesfm", "timesfm_lora", "timesfm_zs",
         "tabicl", "tabicl_lora", "tabpfn", "tabpfn_lora"]
NAME = {"xgboost": "XGBoost", "catboost": "CatBoost", "mlp": "MLP", "ft_transformer": "FT-Transformer",
        "ivis": "Triplet NN", "hgnn": "HGNN", "hgt": "HGT", "chronos2": "Chronos-2", "chronos2_lora": "Chronos-2 LoRA",
        "chronos2_zs": "Chronos-2 zero-shot", "timesfm": "TimesFM 2.5", "timesfm_lora": "TimesFM LoRA",
        "timesfm_zs": "TimesFM zero-shot", "tabicl": "TabICLv2", "tabicl_lora": "TabICLv2 LoRA",
        "tabpfn": "TabPFN-3.5", "tabpfn_lora": "TabPFN-3.5 LoRA"}
# model class, for the order of rows and the class lines in the figures: trees, neural, graph, time-series FMs, tabular FMs
CLASS = {"xgboost": 0, "catboost": 0, "mlp": 1, "ft_transformer": 1, "ivis": 1, "hgnn": 2, "hgt": 2,
         "chronos2": 3, "chronos2_lora": 3, "chronos2_zs": 3, "timesfm": 3, "timesfm_lora": 3, "timesfm_zs": 3,
         "tabicl": 4, "tabicl_lora": 4, "tabpfn": 4, "tabpfn_lora": 4}
VARIANTS = ["chronos2_lora", "chronos2_zs", "timesfm_lora", "timesfm_zs"]
TFMS = ["tabicl", "tabicl_lora", "tabpfn", "tabpfn_lora"]
TAG = {"chronos2_lora": "lora_chronos2", "timesfm_lora": "lora_timesfm", "chronos2_zs": "zs", "timesfm_zs": "zs"}
MODE = {"U": "unconstrained", "C": "constrained", "K": "consistent"}
# every detector is near AUC 1 on these, so their clean accuracy ranks nothing (marked as easy in the tables)
EASY = {"ulb", "sparkov", "paysim"}
FEW = 10     # a worst-case rate over fewer detected frauds is printed in parentheses and never marked lowest


def _write(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=False)
    return df


def detection_note(n_detected):
    """'none' when the detector flags no fraud at its threshold (no rate), 'few' below FEW detections, else ''."""
    if n_detected is None or pd.isna(n_detected):
        return ""
    return "none" if float(n_detected) == 0 else "few" if float(n_detected) < FEW else ""


# ---------------------------------------------------------------- reading

def _csvs(paths):
    """The non-empty CSVs among paths in one frame (None if there are none). A rate over zero detected frauds is
    undefined: the run files store 0 there, the tables leave it empty (printed as the empty-set sign)."""
    fr = [pd.read_csv(p) for p in paths if p.exists() and p.stat().st_size > 1]
    fr = [f for f in fr if len(f)]
    if not fr:
        return None
    D = pd.concat(fr, ignore_index=True)
    if "n_detected" in D:
        D.loc[D["n_detected"] == 0, [c for c in ("asr", "asr_usd") if c in D]] = np.nan
    return D


def variants_grid():
    """U, C and K grid rows of the LoRA and zero-shot Chronos-2 / TimesFM models (study columns)."""
    rows = []
    for d in DS:
        att = FM_ADAPT_RUNS / d / "attacks"
        for f in VARIANTS:
            g = _csvs([att / f"results_full_{TAG[f]}_{m}.csv" for m in ("u", "c")])
            if g is None:
                continue
            g = g[g["model"] == f]
            rows.append(g)
            if d in K_DATASETS:
                k = _csvs([k_dir / f"results_consistent_{TAG[f]}.csv" for k_dir in fm_adapt_consistent_dirs(d)])
                if k is not None:
                    rows.append(k[k["model"] == f])
            else:
                rows.append(g[g["mode"] == "constrained"].assign(mode="consistent"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def tfm_grid():
    """TabICLv2 / TabPFN-3.5 rows: the worst case at every budget (worst.csv) and each attack at eps 0.25
    (by_attack_eps025.csv), in the study's columns. K = C on ULB, TabFormer and BAF."""
    out = []
    w = TABFM_REPORT / "worst.csv"
    if w.exists():
        W = pd.read_csv(w)
        W = W[W["model"].isin(TFMS)]
        W = W.assign(mode=W["m"].map(MODE), attack=WORST)[["dataset", "model", "mode", "attack", "eps", "n", "n_detected",
                                                            "asr", "asr_usd", "clean_auc", "robust_auc"]]
        same = W[(W["mode"] == "constrained") & ~W["dataset"].isin(K_DATASETS)].assign(mode="consistent")
        out += [W, same]
    b = TABFM_REPORT / "by_attack_eps025.csv"
    if b.exists():
        B = pd.read_csv(b)
        B = B[B["model"].isin(TFMS)]
        B = B.melt(id_vars=["dataset", "model", "mode"], var_name="attack", value_name="asr").dropna(subset=["asr"])
        B = B[B["attack"] != WORST].assign(eps=EPS)
        out.append(B)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def grid_all():
    """Every grid row of every detector: dataset, model, mode, attack, eps, asr, asr_usd, n_detected, ..."""
    return pd.concat([grid_three_attackers(), variants_grid(), tfm_grid()], ignore_index=True)

# ---------------------------------------------------------------- Table III: worst case under U, C and K

def worst_case(G):
    """Table III. One row per dataset, detector and attacker; the rank file has the Rank column."""
    W = G[(G["attack"] == WORST) & np.isclose(G["eps"], EPS)].drop_duplicates(["dataset", "model", "mode"])
    rows, ranks = [], {}
    for d in [d for d in DS if d in set(W["dataset"])]:
        for mode in attackers_of(d):
            col = W[(W["dataset"] == d) & (W["mode"] == mode)]
            # the lowest rate of the column, among detectors with at least FEW detected frauds
            lowest = col[col["n_detected"].fillna(FEW) >= FEW]["asr"].min()
            for r in col.itertuples():
                if r.model not in ORDER:
                    continue
                note = detection_note(r.n_detected)
                rows.append(dict(dataset=d, attacker=LETTER[mode], model=r.model, detector=NAME[r.model], asr=r.asr,
                                 asr_usd=getattr(r, "asr_usd", np.nan), n_detected=r.n_detected, note=note,
                                 lowest_in_column=bool(not note and np.isclose(r.asr, lowest))))
        # Rank: each detector's rank in the consistent column of every dataset (K, or C where they coincide)
        k = W[(W["dataset"] == d) & (W["mode"] == "consistent")]
        for fam, r in k.set_index("model")["asr"].rank(method="average").items():
            ranks.setdefault(fam, []).append(r / len(k))
    T = pd.DataFrame(rows)
    T = T.assign(o=T["model"].map(ORDER.index)).sort_values(["o", "dataset", "attacker"]).drop(columns="o")
    _write(T, "worst_all.csv")
    R = pd.DataFrame([dict(model=f, detector=NAME[f], mean_normalized_rank=np.mean(ranks[f]), n_columns=len(ranks[f]))
                      for f in ORDER if f in ranks])
    _write(R, "worst_rank_all.csv")
    return T


# ---------------------------------------------------------------- Table IV: the attack survey

WHITE_BOX = ["white-box (AATS + exact MILP)", "white-box (PGD)", "white-box (AATS)"]
SURVEY_GROUPS = [("white-box", WHITE_BOX, "asr"), ("Square", ["score black-box (Square)"], "asr"),
                 ("HopSkipJump", ["decision black-box (HopSkipJump)"], "asr"), ("worst case", [WORST], "asr"),
                 ("worst case, dollar-weighted", [WORST], "asr_usd")]


def survey(G):
    """Table IV: mean over the datasets each detector ran on, at eps 0.25, unconstrained and constrained. White-box is
    AATS with the MILP for the trees (AATS alone where the MILP did not run) and APGD for the other models."""
    S = G[np.isclose(G["eps"], EPS) & G["mode"].isin(["unconstrained", "constrained"])]
    S = S.drop_duplicates(["dataset", "model", "mode", "attack"])
    S = S[S["n_detected"].fillna(1) > 0]       # a detector that flags no fraud has no rate (ULB Chronos-2 zero-shot)
    rows = []
    for f in [f for f in ORDER if f in set(S["model"])]:
        for mode in ("unconstrained", "constrained"):
            for group, attacks, col in SURVEY_GROUPS:
                g = S[(S["model"] == f) & (S["mode"] == mode) & S["attack"].isin(attacks)]
                # one row per dataset: the first attack of the list that ran there
                g = g.sort_values("attack", key=lambda a: a.map({x: i for i, x in enumerate(attacks)})).drop_duplicates("dataset")
                rows.append(dict(model=f, detector=NAME[f], setting=mode, attack=group,
                                 asr=float(g[col].mean()) if len(g) else np.nan, n_datasets=g["dataset"].nunique()))
    return _write(pd.DataFrame(rows), "survey_all.csv")


# ---------------------------------------------------------------- Table VI: defenses

TRAINING_DEFENSES = ["pgd_at", "trades", "adv_boost", "adv_aug", "monotone"]


def defenses_all():
    """Worst-case rows at eps 0.25 of every defense of every detector, in the study's threat model per dataset
    (constrained; unconstrained on ULB)."""
    fr = []
    for d in DS:
        for root in (RUNS / d / "defenses", FM_ADAPT_RUNS / d / "defenses"):
            g = _csvs(sorted(root.glob("results*.csv"))) if root.exists() else None
            if g is not None:
                fr.append(g)
    t = TABFM_REPORT / "defenses.csv"
    if t.exists():
        T = pd.read_csv(t)
        fr.append(T[T["model"].isin(TFMS)])
    D = pd.concat(fr, ignore_index=True)
    D = D[(D["attack"] == WORST) & np.isclose(D["eps"], EPS)]
    want = np.where(D["dataset"] == "ulb", "unconstrained", "constrained")
    return D[D["mode"] == want].drop_duplicates(["dataset", "model", "defense"], keep="last")


def defenses(D):
    """Table VI: per detector and dataset, the undefended worst case, the best of the defenses that change training
    (PGD-AT, TRADES, adversarial boosting, adversarial augmentation, monotone constraints) and feature squeezing."""
    rows = []
    for f in [f for f in ORDER if f in set(D["model"])]:
        for d in [d for d in DS if d in set(D["dataset"])]:
            g = D[(D["dataset"] == d) & (D["model"] == f)].set_index("defense")
            if g.empty:
                continue
            row = dict(model=f, detector=NAME[f], dataset=d, threat_model="U" if d == "ulb" else "C")
            for key, x in (("undefended", "none"), ("squeeze", "squeeze")):
                row[f"{key}_asr"] = g["asr"].get(x, np.nan)
                row[f"{key}_n_detected"] = g["n_detected"].get(x, np.nan)
            at = g[g.index.isin(TRAINING_DEFENSES)]
            if len(at):
                k = at["asr"].idxmin()
                row.update(best_training_defense=k, best_training_asr=at["asr"][k], best_training_n_detected=at["n_detected"][k])
            rows.append(row)
    return _write(pd.DataFrame(rows), "defenses_all.csv")


CTX_FAMS = ["hgnn", "hgt", "chronos2", "chronos2_lora", "chronos2_zs", "timesfm", "timesfm_lora", "timesfm_zs"]
CTX_DEFENSES = ["none", "pgd_at", "trades", "squeeze"]


def defenses_consistent_all():
    """K rows (eps 0.25, worst case) of every defense on the K datasets: the study's and the variants'."""
    fr = []
    for d in K_DATASETS:
        for root in (RUNS_CONSISTENT / d / "defenses", FM_ADAPT_CONSISTENT / d / "defenses"):
            g = _csvs(sorted(root.glob("results_consistent*.csv"))) if root.exists() else None
            if g is not None:
                fr.append(g)
    if not fr:
        return pd.DataFrame(columns=["dataset", "model", "defense", "asr"])
    K = pd.concat(fr, ignore_index=True)
    K = K[(K["attack"] == WORST) & np.isclose(K["eps"], EPS) & (K["mode"] == "consistent")]
    return K.drop_duplicates(["dataset", "model", "defense"], keep="last")


def defenses_context(D):
    """Table S-XLVI: every defense of the graph and time-series foundation models (frozen, LoRA-tuned, zero-shot):
    worst-case ASR at eps 0.25 in the study's threat model (C; U on ULB), K on the K datasets, and the defended
    model's clean AUC."""
    K = defenses_consistent_all()
    D = D[D["model"].isin(CTX_FAMS)]
    rows = []
    for fam in [f for f in CTX_FAMS if f in set(D["model"])]:
        g = D[D["model"] == fam]
        for x in [x for x in CTX_DEFENSES if x in set(g["defense"])]:
            for d in [d for d in DS if d in set(D["dataset"])]:
                r = g[(g["dataset"] == d) & (g["defense"] == x)]
                k = K[(K["dataset"] == d) & (K["model"] == fam) & (K["defense"] == x)]
                if r.empty and k.empty:
                    continue
                rows.append(dict(model=fam, detector=NAME[fam], defense=x, dataset=d, threat_model="U" if d == "ulb" else "C",
                                 asr=r["asr"].iloc[0] if len(r) else np.nan,
                                 n_detected=r["n_detected"].iloc[0] if len(r) and "n_detected" in r else np.nan,
                                 asr_k=k["asr"].iloc[0] if len(k) else np.nan,
                                 n_detected_k=k["n_detected"].iloc[0] if len(k) and "n_detected" in k else np.nan,
                                 clean_auc=r["clean_auc"].iloc[0] if len(r) else np.nan))
    return _write(pd.DataFrame(rows), "defenses_ctx_all.csv")


# ---------------------------------------------------------------- Table S-IV: clean performance

CLEAN_METRICS = ["auc", "auc_usd", "ks", "ks_usd", "auprc", "recall@1%fpr"]


def clean_all():
    """Clean test metrics (mean, sample sd over seeds) of every detector on every dataset: every family with a
    metrics.json (the study's runs, FM_ADAPT_MODELS: per-seed metrics_seed<k>.json or a list in metrics.json), and the
    tabular foundation models from TABFM_REPORT/clean.csv (whose population sd is rescaled to the sample sd)."""
    rows = []
    for d in DS:
        for f in [f for f in ORDER if f not in TFMS]:
            for root in (RUNS, FM_ADAPT_MODELS):
                fd = root / d / f
                seeds = sorted(fd.glob("metrics_seed*.json")) if root == FM_ADAPT_MODELS else []
                if seeds:
                    M = pd.DataFrame([json.loads(x.read_text()) for x in seeds])
                elif (fd / "metrics.json").exists():
                    m = json.loads((fd / "metrics.json").read_text())
                    M = pd.DataFrame(m if isinstance(m, list) else [m])
                else:
                    continue
                rows.append({"dataset": d, "model": f, "detector": NAME[f], "seeds": len(M),
                             **{k: M[k].mean() for k in CLEAN_METRICS},
                             **{k + "_sd": (M[k].std(ddof=1) if len(M) > 1 else np.nan) for k in CLEAN_METRICS}})
                break
    p = TABFM_REPORT / "clean.csv"
    if p.exists():
        C = pd.read_csv(p)
        for r in C[C["model"].isin(TFMS)].to_dict("records"):
            n = r["seeds"]
            k_ = np.sqrt(n / (n - 1)) if n > 1 else np.nan
            rows.append({"dataset": r["dataset"], "model": r["model"], "detector": NAME[r["model"]], "seeds": n,
                         **{k: r[k] for k in CLEAN_METRICS},
                         **{k + "_sd": r.get(k + "_sd", np.nan) * k_ for k in CLEAN_METRICS}})
    C = pd.DataFrame(rows)
    if len(C):
        C["easy_dataset"] = C["dataset"].isin(EASY)
        C = C.assign(o=C["model"].map(ORDER.index), d=C["dataset"].map(DS.index)).sort_values(["d", "o"]).drop(columns=["o", "d"])
    return C


def clean(C):
    """Table S-IV. best_<metric>: the highest mean of the dataset, marked only where clean accuracy separates the
    detectors (not on the easy datasets)."""
    if C.empty:
        return C
    for k in CLEAN_METRICS:
        best = C.groupby("dataset")[k].transform("max")
        C[f"best_{k}"] = ~C["easy_dataset"] & np.isclose(C[k], best)
    return _write(C, "clean_all.csv")


# ---------------------------------------------------------------- numbers for the text

def numbers(G):
    """Worst-case ASR at eps 0.25 (and dollar-weighted) of the variants and tabular FMs under U, C and K."""
    W = G[(G["attack"] == WORST) & np.isclose(G["eps"], EPS) & G["model"].isin(VARIANTS + TFMS)]
    W = W.drop_duplicates(["dataset", "model", "mode"])
    cols = [c for c in ("dataset", "model", "mode", "asr", "asr_usd", "n_detected") if c in W]
    return _write(W[cols].assign(attacker=W["mode"].map(LETTER)), "variant_numbers.csv")


# ---------------------------------------------------------------- Figure 1, Figures S3 and S4: transfer

def transfer_pairs(mode="constrained"):
    """(dataset, source, target, T, N) for every pair with a stored transfer rate at eps 0.5: the study's
    transfer_<mode>.npz (including foundation-model variants run with it) and the tabular-foundation-model report."""
    rows = []
    for d in DS:
        roots = ((RUNS_CONSISTENT / d / "attacks", *fm_adapt_consistent_dirs(d)) if mode == "consistent"
                 else (RUNS / d / "attacks", FM_ADAPT_RUNS / d / "attacks"))
        for root in roots:
            for p in sorted(root.glob(f"transfer_{mode}*.npz")) if root.exists() else []:
                z = np.load(p, allow_pickle=True)
                fams = list(z["families"])
                N = z["N"] if "N" in z else np.full(z["T"].shape, 99.0)
                for i, s in enumerate(fams):
                    for j, t in enumerate(fams):
                        if i != j and not np.isnan(z["T"][i, j]):
                            rows.append((d, s, t, float(z["T"][i, j]), float(N[i, j])))
    p = TABFM_REPORT / "transfer.csv"
    if p.exists():
        T = pd.read_csv(p)
        T = T[(T["mode"] == mode) & (T["pair"] != "study->study")]
        rows += [(r.dataset, r.source, r.target, float(r.T), float(r.N)) for r in T.itertuples()]
    R = pd.DataFrame(rows, columns=["dataset", "source", "target", "T", "N"])
    return R.drop_duplicates(["dataset", "source", "target"], keep="last")


def _transfer_matrix(R, fams):
    """N-weighted mean transfer rate per (source, target) over the rows of R; NaN where no pair was measured."""
    idx = {f: i for i, f in enumerate(fams)}
    num, den = np.zeros((len(fams),) * 2), np.zeros((len(fams),) * 2)
    for r in R.itertuples():
        if r.source in idx and r.target in idx:
            num[idx[r.source], idx[r.target]] += r.T * r.N
            den[idx[r.source], idx[r.target]] += r.N
    with np.errstate(all="ignore"):
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)


# ---------------------------------------------------------------- figure

def figure_transfer(min_n=5, mode="constrained", name="fig_transfer_all"):
    """Figure 1 (constrained), Figure S3 (unconstrained) and Figure S4 (consistent; IEEE-CIS, Sparkov, PaySim).
    Left: every detector, datasets pooled (weighted by the number of replayed evasions), with the rates printed.
    Right: the same matrix per dataset, same order and colors, without numbers. Hatched: fewer than min_n source
    evasions, or a model not run on the dataset. Thin white lines separate the model classes. The pairs behind the
    figure are written next to it (<name>_pairs.csv)."""
    ds = [d for d in DS if d in K_DATASETS] if mode == "consistent" else list(DS)
    nc = 3 if len(ds) > 4 else 2
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from fraudadv.report.make_report import BLUES, _style

    R = transfer_pairs(mode)
    if R.empty:
        return
    R = R[R["N"] >= min_n]
    fams = [f for f in ORDER if f in set(R["source"]) | set(R["target"])]
    n = len(fams)
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    breaks = [i for i in range(1, n) if CLASS[fams[i]] != CLASS[fams[i - 1]]]
    _style(plt)

    def draw(ax, M, numbers):
        ax.imshow(M, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if np.isnan(M[i, j]):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////" if numbers else "///",
                                               edgecolor="#c9c8c2", linewidth=0))
                elif numbers:
                    ax.text(j, i, "1" if M[i, j] >= 0.995 else f"{M[i, j]:.2f}"[1:], ha="center", va="center",
                            fontsize=4.6, color="white" if M[i, j] > 0.55 else "#0b0b0b")
        for b in breaks:
            ax.axhline(b - 0.5, color="white", linewidth=1.2)
            ax.axvline(b - 0.5, color="white", linewidth=1.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)

    fig = plt.figure(figsize=(7.16, 3.6))
    gs = fig.add_gridspec(3, 2 + nc, width_ratios=[2.25, 0.3] + [3 / nc] * nc, height_ratios=[1, 1, 0.09], wspace=0.08,
                          hspace=0.3, left=0.115, right=0.982, bottom=0.2, top=0.94)
    ax = fig.add_subplot(gs[:, 0])
    draw(ax, _transfer_matrix(R, fams), True)
    labels = [NAME[f] for f in fams]
    ax.set_xticks(range(n), labels, rotation=55, ha="right", rotation_mode="anchor", fontsize=5.4)
    ax.set_yticks(range(n), labels, fontsize=5.4)
    ax.set_xlabel("target (evasion replayed on)", fontsize=7)
    ax.set_ylabel("source (evasion crafted on)", fontsize=7)
    ax.set_title("All datasets pooled" if len(ds) > 3 else f"{len(ds)} datasets pooled", fontsize=7.5, loc="left")
    for k, d in enumerate(ds):
        a = fig.add_subplot(gs[k // nc, 2 + k % nc])
        draw(a, _transfer_matrix(R[R["dataset"] == d], fams), False)
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(DS_NAME[d] + (" (easy)" if d in EASY else ""), fontsize=6.5, loc="left", pad=2)
        if nc == 2:
            a.set_anchor("W")
    cax = fig.add_subplot(gs[2, 2:])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.set_label("transfer rate (same order as left; hatched: not measured)", fontsize=6)
    out = REPORTS
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    R.to_csv(out / f"{name}_pairs.csv", index=False)

def main():
    G = grid_all()
    worst_case(G)                                                         # Table III
    survey(G)                                                             # Table IV
    D = defenses_all()
    defenses(D)                                                           # Table VI
    defenses_context(D)                                                   # Table S-XLVI
    clean(clean_all())                                                    # Table S-IV
    numbers(G)
    figure_transfer()                                                     # Figure 1  (constrained)
    figure_transfer(mode="unconstrained", name="fig_transfer_all_u")     # Figure S3
    figure_transfer(mode="consistent", name="fig_transfer_all_k")        # Figure S4
    print("wrote worst_all, worst_rank_all, survey_all, defenses_all, defenses_ctx_all, clean_all and variant_numbers "
          "to", OUT, "and fig_transfer_all{,_u,_k} to", REPORTS)


if __name__ == "__main__":
    main()
