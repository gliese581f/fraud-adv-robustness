"""Transfer matrices with the tabular foundation models, built in two halves because the models live in two places
(TabPFN-3.5 / TabICLv2 on the GPU pod, the study's nine families with the study's CPU environment).

    tfm    <dataset>   TFM targets for every source with a saved transfer example set adv_<mode>_<src>.npz
                        (the study's nine families and the TFM families)            -> xfer_tfm_<mode>.npz
    old    <dataset>   the study's nine families as targets for the TFM sources     -> xfer_old_<mode>.npz
    merge  <dataset>   the study's transfer_<mode>.npz (nine x nine) + both halves  -> transfer_<mode>_tfm.npz

Same definition as fraudadv.attacks.transfer: T[s, t] = among frauds the source s detects whose eps-0.5 transfer
example ends below s's threshold, and that the target t detects on the clean point, the share that also evade t;
N[s, t] = how many. The source condition is read from the saved flags (det, ok) of adv_<mode>_<s>.npz instead of
re-scoring the source, so each half needs only its own targets; for the study's sources this reproduces
transfer_<mode>.npz (checked on the old x old block by --check). No KAPPA-margin variant.

usage: python -m tabfm.transfer_x tfm ieee_cis --modes unconstrained,constrained,consistent
       python -m tabfm.transfer_x old ieee_cis --sources tabicl,tabicl_lora,tabpfn,tabpfn_lora   (all: + old sources)
       python -m tabfm.transfer_x merge ieee_cis [--halves DIR] [--check]
"""
from __future__ import annotations

import argparse
import gc
import json

from pathlib import Path

import numpy as np

OLD = ["xgboost", "catboost", "mlp", "ft_transformer", "ivis", "hgnn", "hgt", "chronos2", "timesfm"]
TFM = ["tabicl", "tabicl_lora", "tabpfn", "tabpfn_lora"]
MODES = ("unconstrained", "constrained", "consistent")


def _dir(dataset, mode):
    from fraudadv.paths import attack_dir

    return attack_dir(dataset, mode == "consistent")


def _sources(out, mode, only=None):
    fams = [f for f in OLD + TFM if (out / f"adv_{mode}_{f}.npz").exists()]
    return [f for f in fams if only is None or f in only]


def half(dataset, mode, targets, sources=None, seed=0):
    """T, N (sources x targets) for one mode; targets are loaded one at a time and freed (GPU memory)."""
    from fraudadv.attacks.run_attacks import context_ids, load_model
    from fraudadv.paths import attack_dir

    out = _dir(dataset, mode)
    tau = json.loads((attack_dir(dataset) / "tau.json").read_text())
    srcs = _sources(out, mode, sources)
    tg = [t for t in targets if t in tau]
    if not srcs or not tg:
        return None
    Z = {s: np.load(out / f"adv_{mode}_{s}.npz") for s in srcs}
    S, X0 = Z[srcs[0]]["S"], Z[srcs[0]]["X0"]
    for s in srcs:
        assert np.array_equal(Z[s]["S"], S) and np.allclose(Z[s]["X0"], X0), f"{s}: attack sample differs"
    ctx0 = context_ids(dataset)["test"][S]
    if any(t.startswith(("chronos2", "timesfm")) for t in tg):
        import chronos  # noqa: F401  must be imported before TensorFlow (ivis): the reverse order aborts
    src_ok = {s: Z[s]["det"].astype(bool) & Z[s]["ok"].astype(bool) for s in srcs}
    T = np.full((len(srcs), len(tg)), np.nan)
    N = np.zeros_like(T)
    for j, t in enumerate(tg):
        m = load_model(dataset, t, seed)
        det_t = m.logit(X0, ctx0) > tau[t]
        for i, s in enumerate(srcs):
            base = src_ok[s] & det_t
            N[i, j] = base.sum()
            if base.any():
                T[i, j] = float(np.mean(m.logit(Z[s]["Xadv"][base], ctx0[base]) < tau[t]))
        print(dataset, mode, "target", t, "detects", int(det_t.sum()), "of", len(S), flush=True)
        del m
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
    return T, N, srcs, tg


def run_half(side, dataset, modes, fams, seed=0, srcs_only=None, tag=""):
    for mode in modes:
        if side == "tfm":
            r = half(dataset, mode, fams or TFM, srcs_only, seed)
        else:
            r = half(dataset, mode, OLD, None if fams == ["all"] else (fams or TFM), seed)
        if r is None:
            print(dataset, mode, "nothing to do", flush=True)
            continue
        T, N, srcs, tg = r
        np.savez(_dir(dataset, mode) / f"xfer_{side}{tag}_{mode}.npz", T=T, N=N, sources=np.array(srcs), targets=np.array(tg))
        print(dataset, mode, side, "sources", srcs, "targets", tg, "\n", np.round(T, 2), flush=True)


def merge(dataset, modes=MODES, halves=None, check=False):
    """Full (old + TFM) x (old + TFM) matrix per mode, old families first. halves: a folder holding
    <dataset>/xfer_<side>_<mode>.npz (default: the mode's attack folder)."""
    res = {}
    for mode in modes:
        out = _dir(dataset, mode)
        d = Path(halves) / dataset if halves else out
        parts = {p.name: p for k in ("tfm", "old") for p in sorted(d.glob(f"xfer_{k}*_{mode}.npz"))}
        base = out / f"transfer_{mode}.npz"
        if not base.exists() or not any(p.exists() for p in parts.values()):
            continue
        B = np.load(base)
        bf = [str(f) for f in B["families"]]
        fams = bf + [f for f in TFM if any(p.exists() and f in [str(x) for x in np.load(p)["sources"]] +
                                               [str(x) for x in np.load(p)["targets"]] for p in parts.values())]
        ix = {f: k for k, f in enumerate(fams)}
        T = np.full((len(fams), len(fams)), np.nan)
        N = np.zeros_like(T)
        T[:len(bf), :len(bf)], N[:len(bf), :len(bf)] = B["T"], B["N"]
        for k, p in parts.items():
            if not p.exists():
                continue
            H = np.load(p)
            for i, s in enumerate(str(x) for x in H["sources"]):
                for j, t in enumerate(str(x) for x in H["targets"]):
                    if k.startswith("xfer_old") and s in bf:
                        if check and not np.isnan(H["T"][i, j]):
                            assert abs(H["T"][i, j] - T[ix[s], ix[t]]) < 0.02, (mode, s, t, H["T"][i, j], T[ix[s], ix[t]])
                        continue
                    T[ix[s], ix[t]], N[ix[s], ix[t]] = H["T"][i, j], H["N"][i, j]
        np.savez(out / f"transfer_{mode}_tfm.npz", T=T, N=N, families=np.array(fams))
        res[mode] = (T, N, fams)
        print(dataset, mode, fams, "\n", np.round(T, 2), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("side", choices=["tfm", "old", "merge"])
    ap.add_argument("dataset")
    ap.add_argument("--modes", default=None, help="default: U,C everywhere, K on ieee_cis, paysim, sparkov")
    ap.add_argument("--targets", default=None, help="tfm side: TFM targets (default all four)")
    ap.add_argument("--sources", default=None, help="old side: TFM sources (default all four); tfm side: restrict the "
                    "sources (default every family with an adv set)")
    ap.add_argument("--tag", default="", help="tfm/old side: output xfer_<side><tag>_<mode>.npz (e.g. _pfn), so halves "
                    "computed on different pods don't overwrite each other; merge reads every xfer_<side>*_<mode>.npz")
    ap.add_argument("--check", action="store_true", help="merge: compare old-side cells with the study's matrix (old side run with --sources all)")
    ap.add_argument("--halves", default=None, help="merge: folder with <dataset>/xfer_<side>_<mode>.npz")
    a = ap.parse_args()
    modes = tuple(a.modes.split(",")) if a.modes else (
        MODES if a.dataset in ("ieee_cis", "paysim", "sparkov") else MODES[:2])
    if a.side == "merge":
        merge(a.dataset, modes, a.halves, check=a.check)
    else:
        sel = a.targets if a.side == "tfm" else a.sources
        only = a.sources.split(",") if (a.side == "tfm" and a.sources) else None
        run_half(a.side, a.dataset, modes, sel.split(",") if sel else None, srcs_only=only, tag=a.tag)
