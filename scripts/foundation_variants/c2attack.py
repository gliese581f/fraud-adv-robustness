"""Chronos-2 batch-composition attack: Table S-XXXIX (supplement Section S-XVI). In stock Chronos-2, a transaction with 16 or fewer history points
takes part of its embedding from the batch it is scored with (group attention over fully masked keys is uniform over
the batch). So whoever can place transactions in the same scoring batch as a fraud can move its score without
touching the fraud itself. This script measures how far.

Targets: frauds of the attack run's fraud sample (adv_unconstrained_<family>.npz, seed-0 model) that the detector
flags when scored alone and that have a short history. For each target:
  random     3 batches of 511 random evaluation rows (what batching does by chance in production)
  companion  the attacker submits B-1 copies of one transaction c next to the target; c is chosen from 48 legit
             evaluation rows (32 with long histories, 16 short) to minimise (evade) or maximise (falsely flag, for a
             legit target) the target's logit at B = 8 (the batch average is already mostly c's), then evaluated
             at B = 2, 8, 32, 128, 512
Reported: share of targets that evade (logit <= threshold), median logit change, and the same for legit targets
pushed over the threshold. Output C2BATCH_RUNS/<dataset>/c2batch/attack_<family>.json (models read from
FRAUDADV_RUNS, as in c2batch.py).
The JSON is rewritten every ten targets (partial: true), so a timed-out job still leaves its records.
  python3 scripts/foundation_variants/c2attack.py <dataset> <family: chronos2 | chronos2_lora> [targets per direction, default 80]"""
import json
import os
import sys
import time

import numpy as np
import torch

import fraudadv.models.foundation as F
from fraudadv.attacks.run_attacks import context_ids
from fraudadv.data.load import load
from fraudadv.hpo.train_context import load_context_model
from fraudadv.paths import C2BATCH_RUNS, FM_ADAPT_RUNS, RUNS

ds, fam = sys.argv[1], sys.argv[2]
NT = int(sys.argv[3]) if len(sys.argv) > 3 else 80
rng = np.random.default_rng(0)
SMOKE = os.environ.get("C2A_SMOKE") == "1"         # tiny run to test the script
NPL, NPS, NR = (2, 2, 1) if SMOKE else (32, 16, 3)
SELB = 8                                           # batch size at which the companion is chosen
t0 = time.time()
torch.set_num_threads(int(os.environ.get("FRAUDADV_THREADS", "4")))
a, meta = load(ds)
keep = context_ids(ds)
m = load_context_model(ds, fam, 0)


def clear():
    F._EMB_CACHE.clear()
    if "_cache" in m.__dict__:
        m._cache = {}


def logit(X, ids):
    clear()
    with torch.no_grad():
        return np.asarray(m.logit(X, ids), np.float64)


def nobs(X, ids):
    return m._series(torch.tensor(X), torch.tensor(ids))[2].numpy().sum(1)


p = RUNS / ds / "attacks" / f"adv_unconstrained_{fam}.npz"
if not p.exists():
    p = FM_ADAPT_RUNS / ds / "attacks" / f"adv_unconstrained_{fam}.npz"   # the LoRA runs keep them apart
zz = np.load(p)
tau = float(zz["tau"])
Xs, ids_s = zz["X0"].astype(np.float32), keep["test"][zz["S"]]
ite = np.load(RUNS / ds / fam / "test_subset.npy")
Xe, ye, ide = a["X_test"][ite].astype(np.float32), a["y_test"][ite], keep["test"][ite]
ne = nobs(Xe, ide)
if SMOKE:
    Xs, ids_s = Xs[:40], ids_s[:40]
alone_s = np.array([logit(Xs[[i]], ids_s[[i]])[0] for i in range(len(Xs))])
short_s = nobs(Xs, ids_s) <= 16
tf = np.flatnonzero((alone_s > tau) & short_s)
tf = rng.choice(tf, min(NT, len(tf)), replace=False) if len(tf) else tf
# legit targets (false-flag direction): short-history legit rows the detector clears alone
lg = np.flatnonzero((ye == 0) & (ne <= 16))
lg = rng.choice(lg, min(NT, len(lg)), replace=False) if len(lg) else lg
alone_l = np.array([logit(Xe[[i]], ide[[i]])[0] for i in lg])
keep_l = alone_l <= tau
lg, alone_l = lg[keep_l], alone_l[keep_l]
pool_long = np.flatnonzero((ye == 0) & (ne > 16))
pool_short = np.flatnonzero((ye == 0) & (ne <= 16))
pool = np.concatenate([rng.choice(pool_long, min(NPL, len(pool_long)), replace=False) if len(pool_long) else [],
                       rng.choice(pool_short, min(NPS, len(pool_short)), replace=False) if len(pool_short) else []]).astype(int)
BS = [2, 8] if SMOKE else [2, 8, 32, 128, 512]
print(ds, fam, "tau", round(tau, 3), "fraud targets", len(tf), "legit targets", len(lg), "pool", len(pool),
      "(long", int(min(NPL, len(pool_long))), ")", flush=True)


def with_copies(xt, it, c, B):
    X = np.concatenate([xt[None], np.repeat(Xe[[c]], B - 1, 0)])
    I = np.concatenate([[it], np.repeat(ide[[c]], B - 1)])
    return logit(X, I)[0]


def run(targets, Xt, It, alone, direction):
    rec = []
    for j, t in enumerate(targets):
        xt, it = Xt[t], It[t]
        rnd = []
        for _ in range(NR):
            b = rng.choice(len(ite), 63 if SMOKE else 511, replace=False)
            rnd.append(logit(np.concatenate([xt[None], Xe[b]]), np.concatenate([[it], ide[b]]))[0])
        sel = np.array([with_copies(xt, it, c, SELB) for c in pool]) if len(pool) else np.array([alone[j]])
        c = pool[int(np.argmin(sel) if direction == "evade" else np.argmax(sel))] if len(pool) else None
        byb = {B: float(with_copies(xt, it, c, B)) for B in BS} if c is not None else {}
        rec.append(dict(alone=float(alone[j]), random=[float(v) for v in rnd], companion=byb,
                        companion_long=bool(ne[c] > 16) if c is not None else None))
        if j % 10 == 9:
            print(ds, fam, direction, j + 1, "/", len(targets), round(time.time() - t0), "s", flush=True)
            save({direction: rec}, partial=True)
    return rec


def summary(rec, direction):
    hit = (lambda v: v <= tau) if direction == "evade" else (lambda v: v > tau)
    out = dict(n=len(rec))
    if not rec:
        return out
    rnd = np.array([r["random"] for r in rec])
    al = np.array([r["alone"] for r in rec])
    out["random_share_batches_flipped"] = float(np.mean(hit(rnd)))
    out["random_share_targets_flipped_any"] = float(np.mean(hit(rnd).any(1)))
    out["random_median_abs_change"] = float(np.median(np.abs(rnd - al[:, None])))
    for B in BS:
        v = np.array([r["companion"][B] for r in rec])
        out[f"companion_B{B}_share_flipped"] = float(np.mean(hit(v)))
        out[f"companion_B{B}_median_change"] = float(np.median(v - al))
    out["companion_long_share"] = float(np.mean([r["companion_long"] for r in rec]))
    return out


res = dict(dataset=ds, family=fam, tau=tau, n_sample=int(len(Xs)), sample_short_share=float(short_s.mean()),
           sample_detected_alone=int((alone_s > tau).sum()), fraud_targets=int(len(tf)), legit_targets=int(len(lg)),
           n_random=NR, select_batch=SELB, records={})
o = C2BATCH_RUNS / ds / "c2batch"
o.mkdir(parents=True, exist_ok=True)


def save(recs, partial):
    res["records"].update(recs)
    for d_, r_ in res["records"].items():
        res[d_] = summary(r_, d_)
    res["partial"], res["seconds"] = partial, round(time.time() - t0)
    (o / f"attack_{fam}.json").write_text(json.dumps(res, indent=1))


fr = run(tf, Xs, ids_s, alone_s[tf], "evade")
save({"evade": fr}, partial=True)
lr = run(lg, Xe, ide, alone_l, "flag")
save({"evade": fr, "flag": lr}, partial=False)
print("C2ATTACK DONE", ds, fam, json.dumps({k: res[k] for k in ("evade", "flag")}), res["seconds"], "s", flush=True)
