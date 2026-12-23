"""GPU diagnostics for one dataset and backend: prompt fit time, scoring speed by batch size, batch-composition
dependence of the score, finite-difference gradient stability (step size, precision), peak GPU memory.
usage: python -m tabfm.diag <dataset> <tabicl|tabpfn> [--ctx N]"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from fraudadv.data.load import load
from fraudadv.hpo.train_context import fm_subset
from tabfm import tabular_fm as T


def cos(A, B):
    """Mean cosine similarity of the rows of A and B (two gradient estimates)."""
    return float(np.mean(np.sum(A * B, 1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)))


def main(o):
    a, meta = load(o.dataset)
    itr, _ = fm_subset(a, "train")
    if o.ctx:
        itr = np.sort(np.random.default_rng(0).choice(itr, min(o.ctx, len(itr)), replace=False))
    iv, _ = fm_subset(a, "val")
    res = {"dataset": o.dataset, "backend": o.backend, "n_ctx": int(len(itr)), "d": int(a["X_train"].shape[1])}
    torch.cuda.reset_peak_memory_stats()
    m = T.TabularFM(o.backend).fit(a["X_train"][itr], a["y_train"][itr])
    res["fit_s"] = m.fit_s
    Xv = a["X_val"][iv]
    for bs in (64, 1024, 8192):
        x = Xv[:bs]
        m.logit(x)
        torch.cuda.synchronize(); t = time.time(); m.logit(x); torch.cuda.synchronize()
        res[f"rows_per_s_b{bs}"] = bs / (time.time() - t)
    res["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    big = m.logit(Xv[:4096])
    alone = np.concatenate([m.logit(Xv[i:i + 8]) for i in range(0, 64, 8)])
    res["batch_dep_max_abs_logit"] = float(np.abs(big[:64] - alone).max())
    res["repeat_max_abs_logit"] = float(np.abs(m.logit(Xv[:4096]) - big).max())
    fr = np.flatnonzero(a["y_val"][iv] == 1)[:32]
    m.grad_mask = np.ones(Xv.shape[1], bool)
    G = {}
    for h in (0.003, 0.01, 0.03):
        T.FD_H = h
        G[h] = m.grad(Xv[fr])
    res["fd_cos_003_01"], res["fd_cos_01_03"] = cos(G[0.003], G[0.01]), cos(G[0.01], G[0.03])
    res["fd_sign_agree_01_03"] = float(np.mean(np.sign(G[0.01]) == np.sign(G[0.03])))
    res["grad_norm_01"] = float(np.median(np.linalg.norm(G[0.01], axis=1)))
    T.FD_H = 0.01
    t = time.time(); m.grad(Xv[fr]); res["grad_s_32rows_alld"] = time.time() - t
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("backend")
    ap.add_argument("--ctx", type=int, default=0)
    main(ap.parse_args())
