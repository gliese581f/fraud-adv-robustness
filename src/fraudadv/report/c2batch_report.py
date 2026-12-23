"""The Chronos-2 batch-dependence study: Tables S-XXXVIII and S-XXXIX (supplement Section S-XVI).

Chronos-2 lets rows of one scoring batch attend to each other through padded group positions, so a row's score depends
on the other rows of its batch. scripts/foundation_variants/c2batch.py rescored every evaluation row five ways and
c2attack.py measured an attacker who controls the other rows of a fraud's batch.

Inputs  C2BATCH_RUNS/<d>/c2batch/{chronos2,chronos2_lora,chronos2_zs}_s<seeds>.json  (c2batch.py, one file per job)
        C2BATCH_RUNS/<d>/c2batch/attack_<family>.json                                  (c2attack.py)
Outputs reports/tables/c2batch.csv   Table S-XXXVIII  the same rows scored as reported (stored), recomputed in the
                                                      reported batches (mixed), per customer, alone (single, batch
                                                      size 1) and with the strict mask, AUC means over seeds; largest
                                                      logit change alone vs reported; decisions that change; the saved
                                                      PGD examples re-scored alone (ASR U / C)
        reports/tables/c2attack.csv  Table S-XXXIX    share of targets whose decision flips: random batch companions,
                                                      and B-1 copies of the most harmful companion at batch size B
        reports/c2batch_rows.csv     every setting, seed and dataset as read (the long form behind both tables)

The zero-shot model reads the stored forecast cache, so its settings are not recomputed; its forecast token is never
fully padded, so it does not depend on the batch and Table S-XXXVIII leaves it out.

  python -m fraudadv.report.c2batch_report
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from fraudadv.paths import C2BATCH_RUNS, REPORTS
from fraudadv.report.all_detectors import _write
from fraudadv.report.make_report import DS

FAMS = [("chronos2", "frozen + head"), ("chronos2_lora", "LoRA + head"), ("chronos2_zs", "zero-shot")]
SETTINGS = ["stored", "mixed", "customer", "single", "strict"]
BATCH_SIZES = [2, 8, 32, 128, 512]


def load_batch():
    """One row per dataset, model, seed and setting of c2batch.py; the attack re-scores have setting attack_<mode>."""
    rows = []
    for d in DS:
        for f, fname in FAMS:
            for p in sorted((C2BATCH_RUNS / d / "c2batch").glob(f"{f}_s*.json")):
                r = json.loads(p.read_text())
                if r["family"] != f:
                    continue
                for sk, row in r["settings"].items():
                    base = dict(dataset=d, model=f, adaptation=fname, seed=int(sk[4:]), rows=r["rows"],
                                frauds=r["frauds"], short=r["short_share"], short_frauds=r["short_share_frauds"],
                                customers=r["customers"] if r.get("customer_setting") == "ok" else np.nan,
                                single_vs_strict=row.get("single_vs_strict_max_abs"),
                                customer_vs_single=row.get("customer_vs_single_max_abs"))
                    for s in SETTINGS:
                        x = row.get(s)
                        if x is not None:
                            rows.append({**base, "setting": s, **x})
                for mode, a in r.get("attack", {}).items():
                    rows.append(dict(dataset=d, model=f, adaptation=fname, seed=0, setting=f"attack_{mode}", **a))
    return pd.DataFrame(rows)


def load_attack():
    """One row per dataset, model and direction (evade: flagged frauds; flag: cleared legitimate rows) of c2attack.py."""
    rows = []
    for d in DS:
        for f, fname in FAMS:
            p = C2BATCH_RUNS / d / "c2batch" / f"attack_{f}.json"
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            for direction in ("evade", "flag"):
                rows.append(dict(dataset=d, model=f, adaptation=fname, direction=direction, tau=r["tau"],
                                 sample_short=r["sample_short_share"], detected_alone=r["sample_detected_alone"],
                                 **r[direction]))
    return pd.DataFrame(rows)


def table_batch(B):
    """Table S-XXXVIII. short: share of rows with 16 or fewer history points (the rows the batch reaches); max_abs:
    largest change of a logit, alone against reported; flags changed: frauds (legitimate rows) whose decision at the
    reported threshold changes when scored alone, mean over seeds; asr_*: worst case at eps 0.25 of the saved PGD
    examples of the attacked seed, reported (stored) and re-scored alone (single)."""
    B = B[B["model"] != "chronos2_zs"]
    S = B[~B["setting"].str.startswith("attack_")]
    A = B[B["setting"].str.startswith("attack_")]
    out = []
    for d in DS:
        g = S[S["dataset"] == d]
        for f, fname in [x for x in FAMS if x[0] in set(g["model"])]:
            h = g[g["model"] == f]
            m = h.groupby("setting").mean(numeric_only=True)

            def get(s, k):
                return m.loc[s, k] if s in m.index and k in m.columns else np.nan
            single = h[h["setting"] == "single"]
            a = A[(A["dataset"] == d) & (A["model"] == f)]

            def asr(mode, key):
                x = a[a["setting"] == f"attack_{mode}"]
                return x[key].iloc[0] if len(x) and key in x and not pd.isna(x[key].iloc[0]) else np.nan
            out.append(dict(dataset=d, model=f, adaptation=fname, short=h["short"].iloc[0],
                            max_abs=single["max_abs"].max() if len(single) else np.nan,
                            **{f"auc_{s}": get(s, "auc") for s in SETTINGS},
                            fraud_flags_changed=single.groupby("seed")["fraud_flags_changed"].sum().mean() if len(single) else np.nan,
                            legit_flags_changed=single.groupby("seed")["legit_flags_changed"].sum().mean() if len(single) else np.nan,
                            asr_u_reported=asr("unconstrained", "asr_stored"), asr_c_reported=asr("constrained", "asr_stored"),
                            asr_u_alone=asr("unconstrained", "asr_single"), asr_c_alone=asr("constrained", "asr_single"),
                            single_vs_strict=h["single_vs_strict"].max(), customer_vs_single=h["customer_vs_single"].max(),
                            seconds_single=h.loc[h["setting"] == "single", "seconds"].max(),
                            seconds_mixed=h.loc[h["setting"] == "mixed", "seconds"].max(), seeds=h["seed"].nunique()))
    return _write(pd.DataFrame(out), "c2batch.csv")


def table_attack(T):
    """Table S-XXXIX: targets (at most 80 per direction), the share of three random batches per target that flip its
    decision, and the share of targets flipped by B-1 copies of the most harmful companion at batch size B."""
    keep = ["dataset", "model", "adaptation", "direction", "n", "random_share_batches_flipped"] + \
           [f"companion_B{b}_share_flipped" for b in BATCH_SIZES]
    T = T.reindex(columns=keep + [c for c in T.columns if c not in keep])
    return _write(T, "c2attack.csv")


def main():
    B = load_batch()
    if len(B):
        B.to_csv(REPORTS / "c2batch_rows.csv", index=False)
        print(table_batch(B).round(4).to_string())
    T = load_attack()
    if len(T):
        print(table_attack(T).round(3).to_string())


if __name__ == "__main__":
    main()
