"""Fit (and for *_lora fine-tune) the tabular-FM detectors of one dataset and write their clean metrics in the
study's layout: runs/<dataset>/<family>/metrics_seed<k>.json, metrics.json (list over seeds), spec.json,
test_scores_seed<k>.npy and val_scores_seed<k>.npy on the fm_subset rows (test_subset.npy, val_subset.npy).
LoRA: merged checkpoint lora_seed<k>.ckpt (kept on the pod / PC, not in the project folder) and adapters_seed<k>.pt.

usage: python -m tabfm.train <dataset> --families tabicl,tabpfn,tabicl_lora,tabpfn_lora --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from fraudadv.data.load import load
from fraudadv.eval.metrics import all_metrics, threshold_at_fpr
from fraudadv.hpo.train_context import fm_subset
from fraudadv.paths import RUNS
from tabfm.tabular_fm import FAMS, TabularFM, finetune

CKPT = Path(os.environ.get("TFM_CKPT", "ckpt"))


# Prompt rule for a dataset whose positives are not rare (none of the six study datasets; e.g. a loan-default table
# with 159,320 positives in train, 35%): "all frauds" would make a 179k-row prompt that is 89% positive. Positives above PROMPT_POS_CAP are subsampled (seed 0)
# to that cap, the fraud count of the IEEE-CIS prompt (the largest of the fraud datasets), so the prompt is at most
# 34,538 rows as on IEEE-CIS. No fraud dataset has more frauds than the cap, so their prompts are unchanged
# (identical row indices). Validation and test rows stay fm_subset (all positives + 10,000 / 20,000 legitimate).
PROMPT_POS_CAP = 14_538
AUG = "_aug"                    # <family>_aug: that detector with its adversarially augmented prompt (augprompt.py)


def rows(a):
    itr, _ = fm_subset(a, "train")
    y = a["y_train"][itr]
    if int(y.sum()) > PROMPT_POS_CAP:
        pos = itr[y == 1]
        keep = np.random.default_rng(0).choice(pos, size=PROMPT_POS_CAP, replace=False)
        itr = np.sort(np.r_[itr[y == 0], keep])
    return itr, fm_subset(a, "val"), fm_subset(a, "test")


def base_family(fam):
    return fam[:-len(AUG)] if fam.endswith(AUG) else fam


def build(dataset, fam, seed, a=None, log=print):
    """The fitted detector of (dataset, family, seed); LoRA families load their merged checkpoint. <family>_aug loads
    the base family's checkpoint and appends the saved adversarial prompt rows (runs/<d>/<family>_aug/)."""
    a = a if a is not None else load(dataset)[0]
    itr, _, _ = rows(a)
    if fam.endswith(AUG):
        base = base_family(fam)
        z = np.load(RUNS / dataset / fam / f"aug_prompt_seed{seed}.npz")
        if not np.array_equal(z["base_rows"], itr):
            raise RuntimeError(f"{dataset} {fam}: saved prompt was built on other base rows")
        path = CKPT / dataset / base / f"lora_seed{seed}.ckpt" if FAMS[base][1] else None
        if path is not None and not path.exists():
            raise FileNotFoundError(f"{path}: no fine-tuned checkpoint (fine-tuning failed or not run)")
        X = np.vstack([a["X_train"][itr], z["X_add"].astype(a["X_train"].dtype)])
        y = np.r_[a["y_train"][itr], np.ones(len(z["X_add"]), a["y_train"].dtype)]
        m = TabularFM(base, seed, model_path=path).fit(X, y)
        m.family = fam
        return m
    path = CKPT / dataset / fam / f"lora_seed{seed}.ckpt" if FAMS[fam][1] else None
    if path is not None and not path.exists():   # never let the vendor download the base weights to this path
        raise FileNotFoundError(f"{path}: no fine-tuned checkpoint (fine-tuning failed or not run)")
    m = TabularFM(fam, seed, model_path=path)
    return m.fit(a["X_train"][itr], a["y_train"][itr])


def run(dataset, families, seeds, epochs=None):
    a, meta = load(dataset)
    itr, (iv, wv), (it, wt) = rows(a)
    print(dataset, "prompt rows", len(itr), "frauds", int(a["y_train"][itr].sum()), "val", len(iv), "test", len(it), flush=True)
    for fam in families:
        out = RUNS / dataset / fam
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "test_subset.npy", it)
        np.save(out / "val_subset.npy", iv)
        backend, is_lora = FAMS[fam]
        mets = []
        for seed in seeds:
            ms = out / f"metrics_seed{seed}.json"
            if ms.exists():
                mets.append(json.loads(ms.read_text()))
                continue
            info = {}
            if is_lora:
                ck = CKPT / dataset / fam / f"lora_seed{seed}.ckpt"
                ck.parent.mkdir(parents=True, exist_ok=True)
                if not ck.exists():
                    kw = {"epochs": epochs} if epochs else {}
                    info = finetune(backend, a["X_train"][itr], a["y_train"][itr], a["X_val"][iv], a["y_val"][iv],
                                    seed, ck, **kw)
                    torch.save(info.pop("adapters"), out / f"adapters_seed{seed}.pt")
            t = time.time()
            m = build(dataset, fam, seed, a)
            lv = m.logit(a["X_val"][iv])
            t_val = time.time() - t - m.fit_s
            t = time.time()
            lt = m.logit(a["X_test"][it])
            t_test = time.time() - t
            thr = threshold_at_fpr(a["y_val"][iv], lv, wv, 0.01)
            r = all_metrics(a["y_test"][it], lt, wt, a["amt_test"][it].astype(float), thr)
            r.update(seed=seed, threshold=float(thr), eval_rows=int(len(it)), prompt_rows=int(len(itr)),
                     fit_s=m.fit_s, val_rows_per_s=len(iv) / max(t_val, 1e-9), test_rows_per_s=len(it) / max(t_test, 1e-9),
                     **{k: v for k, v in info.items() if isinstance(v, (int, float, list))})
            np.save(out / f"test_scores_seed{seed}.npy", lt.astype(np.float32))
            np.save(out / f"val_scores_seed{seed}.npy", lv.astype(np.float32))
            ms.write_text(json.dumps(r))
            print(dataset, fam, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            mets.append(r)
            del m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        (out / "metrics.json").write_text(json.dumps(mets, indent=1))
        (out / "spec.json").write_text(json.dumps({"family": fam, "backend": backend, "lora": is_lora,
                                                   "prompt": "fm_subset(train): all frauds + 20,000 legitimate rows (seed 0)",
                                                   "eval": "fm_subset(val/test)", "seeds": seeds}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--families", default="tabicl,tabpfn,tabicl_lora,tabpfn_lora")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=None)
    o = ap.parse_args()
    run(o.dataset, o.families.split(","), [int(s) for s in o.seeds.split(",")], o.epochs)
