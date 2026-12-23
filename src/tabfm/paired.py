"""Paired comparison of the tabular foundation models with the study's nine families on the same frauds.

For each dataset, threat model (U, C; K on IEEE-CIS / PaySim / Sparkov) and eps, every TFM family is compared with every
study family by fraudadv.stats.inference.pairwise_mcnemar: frauds matched by test row, kept only if BOTH detect them
clean, worst-case evasion (all attacks) compared by the exact McNemar test; Holm over the TFM-vs-study pairs of one
(dataset, threat model, eps). The TFMs were attacked on 240 random frauds of the sample (all on Sparkov), the study's
tabular models on the whole sample, so each pair rests on the TFM's frauds.

Reads per_example*.npz of the study (RUNS, RUNS_CONSISTENT) and of the TFMs (TABFM_RUNS, TABFM_RUNS_CONSISTENT).
Writes TABFM_REPORT/paired_eps025.csv by default: Table S-XLI (fraudadv paper) and the pair counts quoted in the text.

usage: python -m tabfm.paired [--out <csv>] [--eps 0.25]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fraudadv.paths import RUNS as STUDY, RUNS_CONSISTENT as CONS, TABFM_REPORT, TABFM_RUNS, TABFM_RUNS_CONSISTENT

OLD = ["xgboost", "catboost", "mlp", "ft_transformer", "ivis", "hgnn", "hgt", "chronos2", "timesfm"]
TFM = ["tabicl", "tabicl_lora", "tabpfn", "tabpfn_lora"]
DS = ["ulb", "paysim", "tabformer", "baf", "sparkov", "ieee_cis"]
MODES = {"unconstrained": "U", "constrained": "C", "consistent": "K"}


def _merged(files):
    out = {}
    for f in files:
        z = np.load(f)
        out.update({k: z[k] for k in z.files})
    return out


def per_example(dataset, consistent):
    """Per-fraud outcomes {family|mode|eps: rows (test row, detected, evaded, amount)} of the study and of the TFMs."""
    if consistent:
        old = sorted((CONS / dataset / "attacks").glob("per_example*.npz"))
        new = sorted((TABFM_RUNS_CONSISTENT / dataset / "attacks").glob("per_example_*.npz"))
    else:
        old = sorted((STUDY / dataset / "attacks").glob("per_example*.npz"))
        new = sorted((TABFM_RUNS / dataset / "attacks").glob("per_example_*.npz"))
    return _merged(old), _merged(new)


def main(out, eps_list):
    from fraudadv.stats.inference import holm, mcnemar

    rows = []
    for d in DS:
        for mode, m in MODES.items():
            if mode == "consistent" and d not in ("ieee_cis", "paysim", "sparkov"):
                continue
            old, new = per_example(d, mode == "consistent")
            for eps in eps_list:
                block = []
                for t in TFM:
                    kt = f"{t}|{mode}|{eps}"
                    if kt not in new:
                        continue
                    A = new[kt]
                    for o in OLD:
                        ko = f"{o}|{mode}|{eps}"
                        if ko not in old:
                            continue
                        B = old[ko]
                        _, ia, ib = np.intersect1d(A[:, 0], B[:, 0], return_indices=True)
                        both = (A[ia, 1] == 1) & (B[ib, 1] == 1)
                        ea, eb = A[ia, 2][both] == 1, B[ib, 2][both] == 1
                        block.append(dict(dataset=d, m=m, eps=eps, tfm=t, other=o, n=int(both.sum()),
                                          asr_tfm=float(ea.mean()) if both.any() else np.nan,
                                          asr_other=float(eb.mean()) if both.any() else np.nan,
                                          tfm_only=int((ea & ~eb).sum()), other_only=int((~ea & eb).sum()),
                                          p=mcnemar(~ea, ~eb) if both.any() else np.nan))
                if block:
                    ok = [i for i, r in enumerate(block) if np.isfinite(r["p"])]
                    adj = holm([block[i]["p"] for i in ok]) if ok else []
                    for i, q in zip(ok, adj):
                        block[i]["p_holm"] = float(q)
                    rows += block
    df = pd.DataFrame(rows)
    df["verdict"] = np.where(df.p_holm < 0.05, np.where(df.asr_tfm > df.asr_other, "tfm_less_robust", "tfm_more_robust"),
                             "n.s.")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(TABFM_REPORT / "paired_eps025.csv"))
    ap.add_argument("--eps", default="0.25")
    o = ap.parse_args()
    df = main(o.out, [float(e) for e in o.eps.split(",")])
    print(df.groupby(["tfm", "m", "verdict"]).size().unstack(fill_value=0).to_string())
