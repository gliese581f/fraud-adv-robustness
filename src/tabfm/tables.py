"""The tabular-foundation-model tables of the paper's supplement (Section S-XVII), as CSV files.

Reads the tabfm.report output in TABFM_REPORT (clean.csv, worst.csv, lora.csv, defenses.csv, transfer.csv,
paired_eps025.csv from tabfm.paired), the TFM history-injection rows (TABFM_RUNS[_CONSISTENT]/<d>/attacks/
history_tfm*.csv, history_consistent_tfm*.csv) and the study's history rows (RUNS/<d>/attacks/history.csv,
RUNS_CONSISTENT/<d>/attacks/history_consistent.csv). A family without rows is left out of every table.

Writes reports/tables/ (rates are shares in [0, 1]):
  tfm_full.csv       Table S-XL     every TFM metric per dataset: clean AUC, AUPRC, recall at 1% FPR, detected frauds,
                                    worst-case ASR at eps 0.25 U / C / K and dollar-weighted C, history injection
                                    (k = 8), robust AUC (constrained)
  tfm_paired.csv     Table S-XLI    paired McNemar verdicts against the nine study families (Holm per block)
  tfm_lora.csv       Table S-XLII   LoRA fine-tuning: validation AUC of the pretrained and the selected epoch,
                                    selected epoch, epochs run, seconds
  tfm_defenses.csv   Table S-XLIII  defenses (none, adversarial prompt augmentation, squeezing): ASR C (U on ULB),
                                    K, clean AUC
  tfm_transfer.csv   Table S-XLIV   pooled transfer into and out of each TFM family by model group (constrained)
  tfm_numbers.csv    the numbers the text quotes (key, value), e.g. how many datasets prompt augmentation helps on

  python -m tabfm.tables
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fraudadv.paths import REPORTS, RUNS, RUNS_CONSISTENT, TABFM_REPORT, TABFM_RUNS, TABFM_RUNS_CONSISTENT

DS = ["ulb", "paysim", "tabformer", "baf", "sparkov", "ieee_cis"]          # the order of the tables
TFM = ["tabicl", "tabicl_lora", "tabpfn", "tabpfn_lora"]
NAME = {"xgboost": "XGBoost", "catboost": "CatBoost", "mlp": "MLP", "ft_transformer": "FT-Transformer",
        "ivis": "Triplet NN", "hgnn": "HGNN", "hgt": "HGT", "chronos2": "Chronos-2", "timesfm": "TimesFM 2.5",
        "tabicl": "TabICLv2", "tabicl_lora": "TabICLv2 LoRA", "tabpfn": "TabPFN-3.5", "tabpfn_lora": "TabPFN-3.5 LoRA"}
STUDY = ["xgboost", "catboost", "mlp", "ft_transformer", "ivis", "hgnn", "hgt", "chronos2", "timesfm"]
K_DS = ("ieee_cis", "paysim", "sparkov")
EPS = 0.25
OUT = REPORTS / "tables"
DEFENSES = ["none", "adv_aug", "squeeze"]          # adv_aug: adversarial prompt augmentation (tabfm.defend)
GROUPS = {"trees": ["xgboost", "catboost"], "neural": ["mlp", "ft_transformer", "ivis"], "graph": ["hgnn", "hgt"],
          "TS-FM": ["chronos2", "timesfm"]}


def _csv(p):
    p = Path(p)
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 2 else pd.DataFrame()


class Data:
    """Everything the tables read, with lookups by dataset, family and threat model (U, C, K)."""

    def __init__(self, report=TABFM_REPORT):
        R = Path(report)
        self.clean = _csv(R / "clean.csv")
        self.worst = _csv(R / "worst.csv")
        self.lora = _csv(R / "lora.csv")
        self.defenses = _csv(R / "defenses.csv")
        self.transfer = _csv(R / "transfer.csv")
        self.paired = _csv(R / "paired_eps025.csv")
        self.tfm = [f for f in TFM if f in set(self.worst.get("model", []))]
        self.hist = self._history()

    def _history(self):
        """History injection at k = 8, best of four amounts: m = C (study records) or K (repaired records)."""
        rows = []
        for d in DS:
            for m, base, name in (("C", TABFM_RUNS, "history_tfm.csv"), ("K", TABFM_RUNS_CONSISTENT, "history_consistent_tfm.csv"),
                                  ("C", RUNS, "history.csv"), ("K", RUNS_CONSISTENT, "history_consistent.csv")):
                # TabPFN-3.5 was scored later, into history_tfm_pfn.csv / history_consistent_tfm_pfn.csv
                for f in (base / d / "attacks" / name, base / d / "attacks" / name.replace(".csv", "_pfn.csv")):
                    if f.exists():
                        rows.append(pd.read_csv(f).assign(m=m))
        if not rows:
            return pd.DataFrame(columns=["dataset", "model", "m", "asr"])
        H = pd.concat(rows, ignore_index=True)
        return H[(H["k"] == 8) & H["attack"].str.startswith("best")]

    def clean_v(self, d, f, col):
        x = self.clean[(self.clean["dataset"] == d) & (self.clean["model"] == f)]
        return float(x[col].iloc[0]) if len(x) and col in x else np.nan

    def _worst(self, d, f, m, eps=EPS):
        W = self.worst
        return W[(W["dataset"] == d) & (W["model"] == f) & (W["m"] == m) & np.isclose(W["eps"], eps)]

    def asr(self, d, f, m, eps=EPS, col="asr"):
        x = self._worst(d, f, m, eps)
        return float(x[col].iloc[0]) if len(x) else np.nan

    def ndet(self, d, f, m="C"):
        x = self._worst(d, f, m)
        return int(x["n_detected"].iloc[0]) if len(x) else np.nan

    def histv(self, d, f, m="C"):
        x = self.hist[(self.hist["dataset"] == d) & (self.hist["model"] == f) & (self.hist["m"] == m)]
        return float(x["asr"].iloc[0]) if len(x) else np.nan

    def rauc(self, d, f, m="C"):
        x = self._worst(d, f, m)
        return float(x["robust_auc"].iloc[0]) if len(x) and "robust_auc" in x else np.nan

    def defense(self, d, f, x, m):
        """(ASR, clean AUC) of defense x at eps 0.25; m = 'C' is the study's defense threat model (U on ULB)."""
        D = self.defenses
        g = D[(D["dataset"] == d) & (D["model"] == f) & (D["defense"] == x) & np.isclose(D["eps"], EPS)]
        g = g[g["m"].isin(["C", "U"])].sort_values("m") if m == "C" else g[g["m"] == m]
        return (float(g["asr"].iloc[0]), float(g["clean_auc"].iloc[0])) if len(g) else (np.nan, np.nan)

    def transfer_v(self, d, m, sources, targets):
        """Transfer rate pooled over the (source, target) pairs, weighted by N, and the pooled N."""
        T = self.transfer
        X = T[(T["dataset"] == d) & (T["m"] == m) & T["source"].isin(sources) & T["target"].isin(targets)]
        n = int(X["N"].sum()) if len(X) else 0
        return (float((X["T"] * X["N"]).sum() / n) if n else np.nan), n


def _write(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=False)
    return df


def tfm_full(D):
    rows = []
    for d in DS:
        for f in D.tfm:
            rows.append(dict(dataset=d, model=f, detector=NAME[f], auc=D.clean_v(d, f, "auc"),
                             auprc=D.clean_v(d, f, "auprc"), recall=D.clean_v(d, f, "recall@1%fpr"),
                             n_detected_c=D.ndet(d, f), asr_u=D.asr(d, f, "U"), asr_c=D.asr(d, f, "C"),
                             asr_k=D.asr(d, f, "K") if d in K_DS else np.nan, asr_usd_c=D.asr(d, f, "C", col="asr_usd"),
                             asr_history_k8=D.histv(d, f, "C"), robust_auc_c=D.rauc(d, f, "C")))
    return _write(pd.DataFrame(rows), "tfm_full.csv")


def tfm_paired(D):
    """One row per TFM family, threat model, study family and dataset: verdict tfm_less_robust (evaded more often),
    tfm_more_robust or n.s., with the counts and Holm-adjusted p-value behind it."""
    if D.paired.empty:
        return D.paired
    P = D.paired[np.isclose(D.paired["eps"], EPS) & D.paired["tfm"].isin(D.tfm)].copy()
    P = P.assign(o_t=P["tfm"].map(TFM.index), o_m=P["m"].map("UCK".index), o_s=P["other"].map(STUDY.index),
                 o_d=P["dataset"].map(DS.index)).sort_values(["o_t", "o_m", "o_s", "o_d"])
    return _write(P.drop(columns=["o_t", "o_m", "o_s", "o_d"]), "tfm_paired.csv")


def tfm_lora(D):
    if D.lora.empty:
        return D.lora
    cols = ["model", "dataset", "seed", "val_baseline", "val_selected", "selected_epoch", "epochs_run", "ft_chunk_rows",
            "ft_seconds"]
    return _write(D.lora.sort_values(["model", "dataset", "seed"])[cols], "tfm_lora.csv")


def tfm_defenses(D):
    if D.defenses.empty:
        return D.defenses
    rows = []
    for f in [f for f in D.tfm if f in set(D.defenses["model"])]:
        for x in [x for x in DEFENSES if x in set(D.defenses[D.defenses["model"] == f]["defense"])]:
            for d in [d for d in DS if d in set(D.defenses["dataset"])]:
                a, auc = D.defense(d, f, x, "C")
                rows.append(dict(model=f, detector=NAME[f], defense=x, dataset=d, threat_model="U" if d == "ulb" else "C",
                                 asr=a, asr_k=D.defense(d, f, x, "K")[0] if d in K_DS else np.nan, clean_auc=auc))
    return _write(pd.DataFrame(rows), "tfm_defenses.csv")


def tfm_transfer(D):
    """Constrained transfer at eps 0.5: from each model group into the TFM family, from the TFM family into each group,
    and between a zero-shot family and its LoRA twin."""
    if D.transfer.empty:
        return D.transfer
    fams = [f for f in D.tfm if f in set(D.transfer["source"]) | set(D.transfer["target"])]
    rows = []
    for f in fams:
        pairs = [(f"from {g}", GROUPS[g], [f]) for g in GROUPS] + [(f"into {g}", [f], GROUPS[g]) for g in GROUPS]
        twin = f[:-5] if f.endswith("_lora") else f + "_lora"
        if twin in fams:
            pairs.append((f"from {'zero-shot' if f.endswith('_lora') else 'LoRA'}", [twin], [f]))
        for lab, src, tgt in pairs:
            for d in DS:
                v, n = D.transfer_v(d, "C", src, tgt)
                if n:
                    rows.append(dict(model=f, detector=NAME[f], pair=lab, dataset=d, transfer=v, n=n))
    return _write(pd.DataFrame(rows), "tfm_transfer.csv")


def numbers(D):
    """The numbers of the text, one key per value (the same keys as the paper's macros)."""
    out = []

    def put(k, v):
        out.append(dict(key=k, value=v))

    for d in DS:
        for f in D.tfm + ["xgboost", "mlp"]:
            for m in ("U", "C", "K"):
                v = D.asr(d, f, m)
                if np.isfinite(v):
                    put(f"asr-{d}-{f}-{m.lower()}", v)
            v = D.clean_v(d, f, "auprc")
            if np.isfinite(v):
                put(f"auprc-{d}-{f}", v)
            v = D.histv(d, f)
            if np.isfinite(v):
                put(f"hist-{d}-{f}", v)
    if not D.defenses.empty:
        for f in D.tfm:
            cuts, aucs = [], []
            for d in DS:
                for x in DEFENSES:
                    for m in ("C", "K"):
                        v, _ = D.defense(d, f, x, m)
                        if np.isfinite(v):
                            put(f"def-{d}-{f}-{x}-{m.lower()}", v)
                a0, u0 = D.defense(d, f, "none", "C")
                a1, u1 = D.defense(d, f, "adv_aug", "C")
                if np.isfinite(a0) and np.isfinite(a1):
                    cuts.append(round(100 * a0) - round(100 * a1))      # in percentage points, as printed
                    aucs.append(u0 - u1)
            down = [c for c in cuts if c > 2]                           # datasets where augmentation cuts ASR
            if down:
                put(f"defaug-{f}-n", len(down))
                put(f"defaug-{f}-min", min(down))
                put(f"defaug-{f}-max", max(down))
                put(f"defaug-{f}-auc", max(0.0, max(aucs)))             # largest clean-AUC cost
    if not D.transfer.empty:
        nine = [f for g in GROUPS.values() for f in g]
        for t in D.tfm + nine:                                          # pooled transfer into t from the nine families
            for d in DS:
                v, n = D.transfer_v(d, "C", [x for x in nine if x != t], [t])
                if n:
                    put(f"xferin-{d}-{t}", v)
    if not D.paired.empty:
        P = D.paired[np.isclose(D.paired["eps"], EPS)]
        for f in D.tfm:
            for m in ("U", "C", "K"):
                x = P[(P["tfm"] == f) & (P["m"] == m)]
                put(f"pairs-{f}-{m.lower()}", len(x))
                put(f"less-{f}-{m.lower()}", int((x["verdict"] == "tfm_less_robust").sum()))
                put(f"more-{f}-{m.lower()}", int((x["verdict"] == "tfm_more_robust").sum()))
                put(f"ns-{f}-{m.lower()}", int((x["verdict"] == "n.s.").sum()))
    return _write(pd.DataFrame(out, columns=["key", "value"]), "tfm_numbers.csv")


def main():
    D = Data()
    for fn in (tfm_full, tfm_paired, tfm_lora, tfm_defenses, tfm_transfer, numbers):
        T = fn(D)
        print(fn.__name__, len(T), "rows")


if __name__ == "__main__":
    main()
