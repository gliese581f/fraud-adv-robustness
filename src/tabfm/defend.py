"""The study's defenses on the tabular foundation models (Table VII / tab:defenses-ctx rows for TabICLv2, TabPFN-3.5).

Runs fraudadv.defenses.run_defenses_consistent.run_both (train once, attack with the study's threat model and, on
IEEE-CIS / PaySim / Sparkov, with the consistent attacker too) after registering the four TFM families:

  none      the grid's detector (seed 0: zero-shot prompt, or the LoRA-merged checkpoint), re-evaluated the same way
  squeeze   the study's feature-squeezing detector (run_defenses.Squeezed), calibrated on the fm_subset validation
            rows to 1% FPR; attacked end to end by Square (not differentiable)
  adv_aug   adversarial augmentation, the in-context analogue of adversarial training and the defense the study
            gives ivis: two rounds of APGD (eps_train 0.25, the defense's threat model, the foundation-model APGD
            budget 20 x 2) on up to 500 random prompt frauds of the current detector; the evasions join the prompt
            as frauds and the prompt is refitted. The LoRA families keep their fine-tuned weights (prompt only, no
            re-fine-tuning). PGD-AT and TRADES do not apply to a zero-shot in-context model, which has no training
            loss; for the LoRA families they would need a differentiable-input fine-tuning loop (not run; say so).

Thresholds and clean metrics use the grid's fm_subset validation / test rows (as the attack grid does) instead of
run_defenses' whole splits; frauds attacked: the grid's 240 random frauds of the sample (FM protocol).
usage: python -m tabfm.defend <dataset> --families tabicl,tabicl_lora [--tag _tabicl]
writes runs/<d>/defenses/results<tag>.csv and runs_consistent/<d>/defenses/results_consistent<tag>.csv
"""
from __future__ import annotations

import argparse

import numpy as np

import fraudadv.defenses.run_defenses as D
import fraudadv.defenses.run_defenses_consistent as DC
from fraudadv.attacks.blackwhite import APGD_BUDGET, apgd
from fraudadv.eval.metrics import threshold_at_fpr
from fraudadv.hpo.train_context import fm_subset
from tabfm.tabular_fm import FAMS, TabularFM
from tabfm.train import CKPT, build

TFM_DEFENSES = ["none", "adv_aug", "squeeze"]
TabularFM.differentiable = True           # run_defenses.evaluate runs APGD only on models that say so
for _f in FAMS:
    D.DEFENSES[_f] = TFM_DEFENSES

_split_rows, _train_defended, _evaluate = D.split_rows, D.train_defended, D.evaluate


def split_rows(dataset, fam, a):
    if fam not in FAMS:
        return _split_rows(dataset, fam, a)
    return fm_subset(a, "val"), fm_subset(a, "test"), None, None


def prompt_augmentation(dataset, fam, a, cons, rounds=2, n_attacked=500):
    m = build(dataset, fam, 0, a)
    itr, _ = fm_subset(a, "train")
    X, y = a["X_train"][itr], a["y_train"][itr]
    iv, wv = fm_subset(a, "val")
    rng = np.random.default_rng(0)
    path = CKPT / dataset / fam / "lora_seed0.ckpt" if FAMS[fam][1] else None
    for r in range(rounds):
        m.grad_mask = cons.mask.copy()
        tau = threshold_at_fpr(a["y_val"][iv], m.logit(a["X_val"][iv]), wv, 0.01)
        frauds = np.flatnonzero(y == 1)
        pick = rng.choice(frauds, size=min(n_attacked, len(frauds)), replace=False)
        Xa, la = apgd(m, X[pick], tau, D.EPS_TRAIN, cons, *APGD_BUDGET["fm"])
        ev = la < tau
        X, y = np.vstack([X, Xa[ev]]), np.r_[y, np.ones(ev.sum(), y.dtype)]
        print(dataset, fam, f"adv_aug round {r}: {int(ev.sum())} of {len(pick)} prompt frauds evaded; prompt now",
              len(y), flush=True)
        m = TabularFM(fam, 0, model_path=path).fit(X, y)
    return m


def train_defended(dataset, fam, defense, a, meta, cons):
    if fam not in FAMS:
        return _train_defended(dataset, fam, defense, a, meta, cons)
    if defense == "none":
        return build(dataset, fam, 0, a)
    if defense == "squeeze":
        (iv, wv), _, _, _ = split_rows(dataset, fam, a)
        return D.Squeezed(build(dataset, fam, 0, a), cons).calibrate(a["X_val"][iv], a["y_val"][iv], wv)
    if defense == "adv_aug":
        return prompt_augmentation(dataset, fam, a, cons)
    raise ValueError(defense)


def evaluate(dataset, fam, defense, m, a, cons, **kw):
    base = getattr(m, "base", m)
    if hasattr(base, "grad_mask"):
        base.grad_mask = cons.mask.copy()     # differentiate only along this attacker's features
    return _evaluate(dataset, fam, defense, m, a, cons, **kw)


D.split_rows, D.train_defended, D.evaluate = split_rows, train_defended, evaluate

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--families", required=True)
    ap.add_argument("--defenses", default="")
    ap.add_argument("--eps", default="0.25")
    ap.add_argument("--tag", default="")
    o = ap.parse_args()
    DC.run_both(o.dataset, o.families.split(","), o.tag, set(o.defenses.split(",")) - {""},
                tuple(float(e) for e in o.eps.split(",")))
