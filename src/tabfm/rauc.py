"""fraudadv.attacks.robust_auc (ranking metrics under a score-minimising attacker, tab:robustauc / tab:robustauck) for
the tabular foundation models: the same run, with the finite-difference gradient restricted to the attacker's
controllable features of each threat model (as fraudadv.attacks.run_attacks does for these models).

usage: python -m tabfm.rauc <dataset> tabicl,tabicl_lora --tag _rauc_tabicl [--modes consistent --eps 0.25]
"""
from __future__ import annotations

import argparse

import fraudadv.attacks.blackwhite as B

_apgd = B.apgd


def apgd(m, X, tau, e, cons, *a, **k):
    if hasattr(m, "grad_mask"):
        m.grad_mask = cons.mask.copy()
    return _apgd(m, X, tau, e, cons, *a, **k)


B.apgd = apgd

if __name__ == "__main__":
    from fraudadv.attacks.robust_auc import EPS_R, run

    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("families")
    ap.add_argument("--tag", default="")
    ap.add_argument("--modes", default="unconstrained,constrained")
    ap.add_argument("--eps", default=",".join(str(e) for e in EPS_R))
    o = ap.parse_args()
    run(o.dataset, o.families.split(","), o.tag, tuple(o.modes.split(",")), [float(e) for e in o.eps.split(",")])
