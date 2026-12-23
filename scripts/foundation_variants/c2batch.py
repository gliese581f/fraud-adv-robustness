"""Chronos-2 batch-composition study: Table S-XXXVIII and supplement Section S-XVI (batch size 1, per-customer batches).

Chronos-2's group attention masks a fully padded patch's keys with finfo.min instead of -inf, so a transaction with
16 or fewer history points attends uniformly over every row of its batch at that patch, and mean pooling carries
the batch average into its embedding. This script scores every evaluation row of one dataset and one Chronos-2
family (all seeds) five ways:
  stored    the scores the paper reports
  mixed     recomputed as reported: stock mask, rows in fixed chunks (512 frozen, 1024 LoRA and zero-shot)
  customer  stock mask, each customer's evaluation rows in a batch of their own (adaptive batch size; customers
            are the connected history chains of the context; none for ULB, whose context is one global chain)
  single    stock mask, batch size 1: every transaction scored alone (the production setting)
  strict    strict group mask (keys of other transactions -inf), chunks as reported: the batch-invariant fix
and, for seed 0, re-scores the attack run's saved examples (adv_<mode>_<family>.npz: clean and PGD-perturbed rows
of the fraud sample) alone (single) and with the strict mask.
Models and their stored scores are read from FRAUDADV_RUNS/<dataset>/<family>/ (the study's runs for chronos2; set
FRAUDADV_RUNS to FM_ADAPT_RUNS for chronos2_lora and chronos2_zs, as scripts/foundation_variants.sh does).
Output C2BATCH_RUNS/<dataset>/c2batch/<family>_s<seeds>.json, read by fraudadv.report.c2batch_report. Nothing else
is written (the zero-shot disk cache is not touched).

  python3 scripts/foundation_variants/c2batch.py <dataset> <family> [seeds, default 0,1,2]
  family: chronos2 | chronos2_lora | chronos2_zs"""
import json
import os
import sys
import time

import numpy as np
import torch
from einops import rearrange

import fraudadv.models.foundation as F
from fraudadv.attacks.run_attacks import context_ids
from fraudadv.data.load import PROC, load
from fraudadv.eval.metrics import all_metrics
from fraudadv.hpo.train_context import load_context_model
from fraudadv.paths import C2BATCH_RUNS, FM_ADAPT_RUNS, RUNS

ds, fam = sys.argv[1], sys.argv[2]
seeds = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]
CH = 512 if fam == "chronos2" else 1024
t0 = time.time()
torch.set_num_threads(int(os.environ.get("FRAUDADV_THREADS", "4")))

a, meta = load(ds)
keep = context_ids(ds)
z = np.load(PROC / ds / "ctx.npz")
nb0 = z["nbr1"][:, 0].astype(np.int64)
root = np.where(nb0 >= 0, nb0, np.arange(len(nb0)))
while True:                                       # customer = root of the history chain (pointer jumping)
    r2 = root[root]
    if np.array_equal(r2, root):
        break
    root = r2

enc_cls = type(F.backbone("chronos2").model.encoder)
STOCK = enc_cls._construct_and_invert_group_time_mask


def strict(group_ids, attention_mask, floating_type):
    mm = STOCK(group_ids, attention_mask, floating_type)
    other = ~(group_ids[:, None] == group_ids[None, :])
    return mm.masked_fill(rearrange(other, "q b -> 1 1 q b"), float("-inf"))


def set_mask(fn):
    enc_cls._construct_and_invert_group_time_mask = staticmethod(fn)


def clear(m):
    F._EMB_CACHE.clear()
    if "_cache" in m.__dict__:
        m._cache = {}


def score(m, X, ids, batches, keep_cache=False):
    if not keep_cache:
        clear(m)
    out = np.zeros(len(X), np.float32)
    with torch.no_grad():
        for b in batches:
            out[b] = np.asarray(m.logit(X[b], ids[b]))
    return out


def chunks(n, size):
    return [np.arange(s, min(s + size, n)) for s in range(0, n, size)]


res = dict(dataset=ds, family=fam, seeds=seeds, settings={}, attack={})
models = {}
for k in seeds:
    m = load_context_model(ds, fam, k)
    if fam == "chronos2_zs":
        m._save_disk = lambda: None               # keep the stored forecast cache as it is
        m._disk()
    models[k] = m
out = RUNS / ds / fam
ite = np.load(out / "test_subset.npy")
NCAP = int(os.environ.get("C2B_N", "0"))            # smoke tests only: the first N evaluation rows
if NCAP:
    ite = ite[:NCAP]
X, y, ids = a["X_test"][ite].astype(np.float32), a["y_test"][ite], keep["test"][ite]
w, amt = a["w_test"][ite], a["amt_test"][ite]
nobs = models[seeds[0]]._series(torch.tensor(X), torch.tensor(ids))[2].numpy().sum(1)
short = nobs <= 16
cust = root[ids]
_, inv, cnt = np.unique(cust, return_inverse=True, return_counts=True)
order = np.argsort(inv, kind="stable")
cut = np.cumsum(cnt)[:-1]
cust_batches = [g for grp in np.split(order, cut) for g in [grp[i:i + CH] for i in range(0, len(grp), CH)]]
no_customers = cnt.max() > 0.2 * len(ite)          # ULB: the context is one global chain, not customers
res.update(rows=int(len(ite)), frauds=int(y.sum()), short_share=float(short.mean()),
           short_share_frauds=float(short[y == 1].mean()), customers=int(len(cnt)), max_customer_rows=int(cnt.max()),
           mean_customer_rows=float(cnt.mean()), customer_setting="n/a (no customer id)" if no_customers else "ok")
print(ds, fam, "rows", len(ite), "short", round(short.mean(), 3), "customers", len(cnt), "max", cnt.max(), flush=True)

plan = [("mixed", STOCK, chunks(len(ite), CH)), ("single", STOCK, [np.array([i]) for i in range(len(ite))]),
        ("strict", strict, chunks(len(ite), CH))]
if not no_customers:
    plan.insert(1, ("customer", STOCK, cust_batches))
scores = {}
for k in seeds:
    m = models[k]
    met0 = json.loads((out / f"metrics_seed{k}.json").read_text())
    thr = float(met0["threshold"])
    stored = np.load(out / f"test_scores_seed{k}.npy").astype(np.float32)[: len(ite)]
    row, raw = {}, {}
    mt = all_metrics(y, stored, w, amt, thr)
    row["stored"] = dict(auc=mt["auc"], auprc=mt["auprc"], recall=mt["recall@1%fpr"])
    for name, fn, batches in plan:
        ts = time.time()
        set_mask(fn)
        # frozen family: the encoder does not depend on the seed, so later seeds reuse the first seed's embeddings
        # of the same setting (the cache holds only embeddings computed in that setting's batches)
        reuse = fam == "chronos2" and k != seeds[0]
        if reuse:
            F._EMB_CACHE.clear()
            F._EMB_CACHE.update(scores[name])
            s = score(m, X, ids, [np.arange(len(ite))], keep_cache=True)
        else:
            s = score(m, X, ids, batches)
            if fam == "chronos2":
                scores[name] = {kk: dict(v) for kk, v in F._EMB_CACHE.items()}
        set_mask(STOCK)
        raw[name] = s
        mt = all_metrics(y, s, w, amt, thr)
        d = np.abs(s - stored)
        f0, f1 = (stored > thr) & (y == 1), (s > thr) & (y == 1)
        l0, l1 = (stored > thr) & (y == 0), (s > thr) & (y == 0)
        row[name] = dict(auc=mt["auc"], auprc=mt["auprc"], recall=mt["recall@1%fpr"], max_abs=float(d.max()),
                         mean_abs_short=float(d[short].mean()) if short.any() else 0.0,
                         mean_abs_long=float(d[~short].mean()) if (~short).any() else 0.0,
                         fraud_flags=int(f1.sum()), fraud_flags_changed=int((f0 != f1).sum()),
                         legit_flags=int(l1.sum()), legit_flags_changed=int((l0 != l1).sum()),
                         batches=len(batches), seconds=round(time.time() - ts))
        print(ds, fam, "seed", k, name, {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row[name].items()},
              flush=True)
    row["single_vs_strict_max_abs"] = float(np.abs(raw["single"] - raw["strict"]).max())
    if "customer" in raw:
        row["customer_vs_single_max_abs"] = float(np.abs(raw["customer"] - raw["single"]).max())
    res["settings"][f"seed{k}"] = row

# attack examples of the seed-0 attack run, re-scored alone and with the strict mask
m = models[0] if 0 in models else None
for mode in ("unconstrained", "constrained") if m is not None else ():
    p = RUNS / ds / "attacks" / f"adv_{mode}_{fam}.npz"
    if not p.exists():
        p = FM_ADAPT_RUNS / ds / "attacks" / f"adv_{mode}_{fam}.npz"     # the LoRA / zero-shot runs keep them apart
        if not p.exists():
            continue
    zz = dict(np.load(p))
    if NCAP:
        zz = {kk: (v[:NCAP] if np.ndim(v) else v) for kk, v in zz.items()}
    sid = keep["test"][zz["S"]]
    tau = float(zz["tau"])
    det, ok = zz["det"].astype(bool), zz["ok"].astype(bool)
    X0, Xa = zz["X0"].astype(np.float32), zz["Xadv"].astype(np.float32)
    sh = m._series(torch.tensor(X0), torch.tensor(sid))[2].numpy().sum(1) <= 16
    r = dict(n=int(len(det)), short_share=float(sh.mean()), det_stored=int(det.sum()),
             asr_stored=float(ok[det].mean()) if det.any() else None)
    for name, fn, mk in (("single", STOCK, lambda n: [np.array([i]) for i in range(n)]), ("strict", strict, lambda n: chunks(n, CH))):
        set_mask(fn)
        c0 = score(m, X0, sid, mk(len(X0)))
        c1 = score(m, Xa, sid, mk(len(Xa)))
        set_mask(STOCK)
        d1 = c0 > tau
        ev = d1 & (c1 <= tau)
        r[f"det_{name}"], r[f"det_changed_{name}"] = int(d1.sum()), int((d1 != det).sum())
        r[f"asr_{name}"] = float(ev[d1].mean()) if d1.any() else None
    res["attack"][mode] = r
    print(ds, fam, "attack", mode, r, flush=True)

res["seconds"] = round(time.time() - t0)
o = C2BATCH_RUNS / ds / "c2batch"
o.mkdir(parents=True, exist_ok=True)
(o / f"{fam}_s{''.join(map(str, seeds))}.json").write_text(json.dumps(res, indent=1))
print("C2BATCH DONE", ds, fam, seeds, res["seconds"], "s", flush=True)
