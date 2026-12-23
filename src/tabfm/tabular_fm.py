"""TabPFN-3.5 and TabICLv2 as fraud detectors, used like the study's time-series foundation models.

Families (key -> backend, adaptation):
  tabpfn       TabPFN-3.5, zero-shot in-context learning: no trained parameter; the training rows are the prompt.
  tabicl       TabICLv2, zero-shot in-context learning.
  tabpfn_lora  TabPFN-3.5 with LoRA adapters (rank 8, alpha 16) on every attention projection, fine-tuned on the
               fraud labels with the vendor's episodic fine-tuning loop; then the same in-context prediction.
  tabicl_lora  TabICLv2, same.

Rows: the same rows the Chronos-2 / TimesFM detectors train on (fraudadv.hpo.train_context.fm_subset: all
training frauds + 20,000 random legitimate rows) are the in-context prompt and the fine-tuning data; thresholds
and metrics use fm_subset of validation and test, as for those models. Inputs are the study's standardized feature
rows; the model's own preprocessing runs on top.

Score: logit(X) = log p(fraud) - log p(legit) of the model's predict_proba (both columns kept, so it does not
saturate). grad(X): central finite differences of that score, only along the features in `grad_mask` (the
attack sets it to the threat model's controllable features), step FD_H standard deviations.
"""
from __future__ import annotations

import os
import time

import numpy as np

FAMS = {"tabpfn": ("tabpfn", False), "tabicl": ("tabicl", False),
        "tabpfn_lora": ("tabpfn", True), "tabicl_lora": ("tabicl", True)}
FD_H = float(os.environ.get("TFM_FD_H", "0.03"))          # 0.01 sits in the GPU bf16 noise (diag fd_cos, ULB 0.29)
CHUNK = int(os.environ.get("TFM_CHUNK", "8192"))          # rows per predict call
LORA_LR, LORA_EPOCHS, LORA_PATIENCE = 2e-4, 12, 3          # as the study's Chronos-2 / TimesFM LoRA families
# Both vendor loops evaluate the pretrained weights first and keep them unless a fine-tuned epoch beats them on
# validation ("never worse than the pretrained baseline"). With FORCE_FT the pretrained evaluation is recorded but
# cannot be selected, so a LoRA family is always a fine-tuned model (best fine-tuned epoch on validation).
FORCE_FT = os.environ.get("TFM_FORCE_FT", "1") == "1"
# Rows per fine-tuning episode (context + query). The vendor defaults (TabICL 10,000; TabPFN 50,000) make an epoch
# 1-4 optimizer steps on these 20-35k-row training sets, so 12 epochs barely move rank-8 adapters from zero; 4,096-row
# episodes give 5-9 steps per epoch, an epoch being one pass over the rows as for the time-series LoRA. Smaller
# episodes are tried after a CUDA out-of-memory error.
_ch = os.environ.get("TFM_FT_CHUNKS")
FT_CHUNKS = {b: tuple(int(c) for c in _ch.split(",")) if _ch else (4096, 2048, 1024) for b in ("tabicl", "tabpfn")}
TABPFN_VERSION = os.environ.get("TFM_TABPFN_VERSION", "v3.5")


_BIG_LOCK = []


def big_prompt_lock(n_rows, n_cols):
    """Two backends share one GPU: a process whose prompt has more than TFM_LOCK_CELLS cells (only IEEE-CIS,
    34.5k x 97, peaks at 33 GB on TabICL) waits for an exclusive file lock, held until the process exits."""
    if _BIG_LOCK or n_rows * n_cols <= float(os.environ.get("TFM_LOCK_CELLS", "2e6")):
        return
    import fcntl
    path = os.environ.get("TFM_LOCK_FILE") or os.path.join(os.environ.get("JOB", "/tmp"), ".gpu_big_prompt.lock")
    f = open(path, "a")
    t = time.time()
    fcntl.flock(f, fcntl.LOCK_EX)
    _BIG_LOCK.append(f)
    if time.time() - t > 1:
        print(f"[tabfm] waited {time.time() - t:.0f}s for the big-prompt GPU lock", flush=True)


def _device():
    import torch
    return os.environ.get("FRAUDADV_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


# TabPFN's memory_saving_mode="auto" (tabpfn.memory.should_save_peak_mem) switches to chunked computation when
# (rows x features) exceeds 6e6 x free GPU memory / 80 GB. The prompt-cache build of IEEE-CIS (34,538 x 98 = 3.4e6
# cells) crosses that line at about 45 GB free, so the zero-shot IEEE-CIS detector is a slightly different fit
# (up to 0.12 logits) on a busy GPU than on an empty one; predict calls of 8,192 rows cross it below ~11 GB free.
# TABPFN_MEMORY_SAVING (opt-in, 2026-11-22; unset = the vendor default, unchanged):
#   auto   vendor default, each decision logged
#   build  memory saving on while the prompt cache is built, off at predict: the busy-GPU fit, on any GPU
#   1 / 0  forced on / off throughout
def pfn_memsave():
    v = os.environ.get("TABPFN_MEMORY_SAVING", "").strip().lower()
    if v in ("", "none"):
        return None
    v = {"true": "1", "on": "1", "false": "0", "off": "0"}.get(v, v)
    if v not in ("auto", "build", "1", "0"):
        raise ValueError(f"TABPFN_MEMORY_SAVING={v!r}: use auto, build, 1 or 0")
    return v


MEMSAVE_LOG = []


def _log_memsave():
    """Log TabPFN's memory-saving decisions: every prompt build, and each change of the predict-time decision."""
    import tabpfn.inference as ti
    if getattr(ti.should_save_peak_mem, "_tfm_wrapped", False):
        return
    orig = ti.should_save_peak_mem

    def wrapped(**kw):
        r = orig(**kw)
        phase = "build" if kw["X_test_shape"][0] == 0 else "predict"
        try:
            from tabpfn.memory import _get_free_cuda_memory_bytes
            free = min(_get_free_cuda_memory_bytes(d) for d in kw["devices"] if d.type == "cuda") / 1e9
        except Exception:
            free = float("nan")
        cells = (kw["X_train_shape"][0] + kw["X_test_shape"][0]) * kw["X_train_shape"][1]
        rec = (phase, kw["memory_saving_mode"], bool(r))
        if phase == "build" or not MEMSAVE_LOG or MEMSAVE_LOG[-1][:3] != rec:
            print(f"[tabfm] tabpfn memory saving at {phase}: {bool(r)} (mode {kw['memory_saving_mode']}, "
                  f"{cells} cells, {free:.1f} GB free)", flush=True)
        MEMSAVE_LOG.append(rec + (cells, free))
        del MEMSAVE_LOG[:-1000]
        return r

    wrapped._tfm_wrapped = True
    ti.should_save_peak_mem = wrapped


def tabicl_offload_dir():
    """TFM_TABICL_OFFLOAD_DIR (opt-in; unset = unchanged): a directory TabICL's offload_mode="auto" may use for
    memory-mapped outputs when one fits neither the GPU nor the container's RAM. Without it, auto's last resort is host
    RAM, and on a wide table (8 members x 22,770 rows x 545 features x 128 dims, ~51 GB of column embeddings) the cgroup
    OOM-kills the fit. None of the six study datasets needs it. Storage only, in the tensors' own dtype, so scores do
    not change."""
    d = os.environ.get("TFM_TABICL_OFFLOAD_DIR", "").strip()
    if not d:
        return None
    os.makedirs(d, exist_ok=True)
    return d


def tabicl_batch():
    """TFM_TABICL_BATCH (opt-in; unset = the vendor's batch_size 8): ensemble members TabICL runs through one forward
    pass. Its 8 members come as 2 normalisations x 4, so the vendor default puts 4 members' column embeddings in one
    tensor (on the wide table above, 4 x 22,770 rows x 545 features x 128 dims, ~25 GB, written twice), which the
    cgroup OOM-killed next to anything else; 1 cuts each pass to a quarter. The members are independent, so only
    floating-point summation order changes (CPU check: max |logit difference| 4e-6)."""
    v = os.environ.get("TFM_TABICL_BATCH", "").strip()
    return int(v) if v else None


def make_icl(backend, seed=0, model_path=None, device=None, n_estimators=None):
    """An unfitted in-context classifier with a cached prompt (fit once, predict many times)."""
    device = device or _device()
    if backend == "tabpfn":
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        kw = dict(device=device, fit_mode="fit_with_cache", random_state=seed, ignore_pretraining_limits=True)
        if n_estimators:
            kw["n_estimators"] = n_estimators
        ms = pfn_memsave()
        if ms is not None:
            _log_memsave()
            if ms != "auto":
                kw["memory_saving_mode"] = ms in ("1", "build")
        if model_path:
            return TabPFNClassifier(model_path=str(model_path), **kw)
        return TabPFNClassifier.create_default_for_version(ModelVersion(TABPFN_VERSION), **kw)
    from tabicl import TabICLClassifier
    kw = dict(device=device, kv_cache=True, random_state=seed)
    if n_estimators:
        kw["n_estimators"] = n_estimators
    if model_path:
        kw["model_path"] = str(model_path)
    if tabicl_offload_dir():
        kw["disk_offload_dir"] = tabicl_offload_dir()
    if tabicl_batch():
        kw["batch_size"] = tabicl_batch()
    return TabICLClassifier(**kw)


class TabularFM:
    """A fitted tabular-FM detector with the study's model interface: logit(X, ctx), proba, grad."""

    def __init__(self, family, seed=0, model_path=None, n_estimators=None):
        self.family, self.seed = family, seed
        self.backend, self.lora = FAMS[family]
        self.model_path, self.n_estimators = model_path, n_estimators
        self.grad_mask = None
        self.clf = None
        self.n_calls = self.n_rows = 0

    # ---- prompt
    def fit(self, Xc, yc):
        big_prompt_lock(*np.shape(Xc))
        t = time.time()
        self.clf = make_icl(self.backend, self.seed, self.model_path, n_estimators=self.n_estimators)
        self.clf.fit(np.asarray(Xc, np.float32), np.asarray(yc).astype(int))
        if self.backend == "tabpfn" and pfn_memsave() == "build":
            self.clf.executor_.save_peak_mem = False         # predict as "auto" does when the GPU has room
        self.n_ctx, self.fit_s = len(yc), time.time() - t
        return self

    # ---- scores
    def logit(self, X, ctx=None):
        X = np.asarray(X, np.float32)
        out = np.empty(len(X))
        for i in range(0, len(X), CHUNK):
            p = np.asarray(self.clf.predict_proba(X[i:i + CHUNK]), np.float64)
            out[i:i + CHUNK] = np.log(np.maximum(p[:, 1], 1e-300)) - np.log(np.maximum(p[:, 0], 1e-300))
        self.n_calls += 1
        self.n_rows += len(X)
        return out

    def proba(self, X, ctx=None):
        return 1.0 / (1.0 + np.exp(-self.logit(X, ctx)))

    def grad(self, X, ctx=None):
        """Central finite differences along the attacker's features (grad_mask; all features if unset)."""
        X = np.asarray(X, np.float32)
        n, d = X.shape
        cols = np.flatnonzero(self.grad_mask) if self.grad_mask is not None else np.arange(d)
        G = np.zeros((n, d))
        if not len(cols) or not n:
            return G
        k = len(cols)
        P = np.repeat(X[None], 2 * k, 0)                      # (2k, n, d)
        for j, c in enumerate(cols):
            P[2 * j, :, c] += FD_H
            P[2 * j + 1, :, c] -= FD_H
        L = self.logit(P.reshape(-1, d)).reshape(2 * k, n)
        G[:, cols] = ((L[0::2] - L[1::2]) / (2 * FD_H)).T
        return G


# ---------------------------------------------------------------- LoRA fine-tuning
def finetune(backend, Xc, yc, Xv, yv, seed, out_ckpt, epochs=LORA_EPOCHS, lr=LORA_LR, patience=LORA_PATIENCE,
             device=None, time_limit=None, log=print):
    """LoRA fine-tuning with the vendor's episodic loop; writes a merged checkpoint usable as model_path and
    returns a dict of training facts (and the adapters, small)."""
    import torch

    device = device or _device()
    big_prompt_lock(*np.shape(Xc))
    Xc, Xv = np.asarray(Xc, np.float32), np.asarray(Xv, np.float32)
    yc, yv = np.asarray(yc).astype(int), np.asarray(yv).astype(int)
    t0 = time.time()
    info = {}
    for chunk in FT_CHUNKS[backend]:
        info.clear()
        try:
            _finetune_once(backend, Xc, yc, Xv, yv, seed, out_ckpt, epochs, lr, patience, device, time_limit, chunk, info)
            break
        except Exception as e:                      # CUDA OOM (also raised as RuntimeError by some code paths)
            if not ("out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError") or chunk == FT_CHUNKS[backend][-1]:
                raise
            log(f"finetune {backend} seed {seed}: CUDA out of memory with {chunk} rows per episode; retrying smaller")
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    info["ft_chunk_rows"] = chunk
    info["ft_seconds"] = time.time() - t0
    log(f"finetune {backend} seed {seed}: {info.get('n_lora_params')} adapter params of {info.get('n_params')}, "
        f"{info['ft_seconds']:.0f} s, val {info.get('val_baseline')} -> {info.get('val_best')} (epoch {info.get('best_epoch')})")
    return info


def _curve_info(info, curve):
    """Validation curve facts: curve[0] is the pretrained model, curve[k] fine-tuned epoch k."""
    info["val_curve"] = [float(v) for v in curve]
    info["val_baseline"] = float(curve[0]) if curve else float("nan")
    if len(curve) > 1:
        k = int(np.argmax(curve[1:])) + 1
        info["best_epoch"], info["val_best"] = k, float(curve[k])
    info["force_ft"] = int(FORCE_FT)


def _finetune_once(backend, Xc, yc, Xv, yv, seed, out_ckpt, epochs, lr, patience, device, time_limit, chunk, info):
    import dataclasses

    import torch

    from tabfm import lora

    curve = []
    if backend == "tabicl":
        from tabicl import FinetunedTabICLClassifier

        import gc

        # With TFM_TABICL_OFFLOAD_DIR (wide tables only), the end-of-epoch validation estimator writes its column embeddings
        # (2 members x 33k rows x 545 features x 128 dims, ~19 GB) to disk instead of host RAM, which grew across
        # validations until the cgroup killed the fine-tune. Storage only: the same numbers.
        off = tabicl_offload_dir()

        class LoRATabICL(FinetunedTabICLClassifier):
            def _apply_freezing(self, model):
                info["n_lora_params"] = lora.inject(model)
                info["n_params"] = sum(p.numel() for p in model.parameters())
                return True

            def _validate_current_model(self, *a, **k):
                if off:                                   # wide tables: free the previous pass before the next one
                    gc.collect()
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                r = super()._validate_current_model(*a, **k)
                if off:
                    gc.collect()
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                curve.append(float(r.primary))
                if FORCE_FT and len(curve) == 1:          # the pretrained weights: recorded, never selected
                    return dataclasses.replace(r, primary=self._initial_best_metric())
                return r

        # With TFM_TABICL_BATCH (one member per pass, ~9 GB on the wide table) offload_mode stays "auto", which keeps the
        # validation's column embeddings on the GPU or in RAM, with the offload dir only as its fallback; forcing "disk"
        # there made the fine-tune I/O-bound (GPU ~25% busy). Storage only, so the numbers are the same.
        ekw = {}
        if off:
            ekw["disk_offload_dir"] = off
            if not tabicl_batch():
                ekw["offload_mode"] = "disk"
        if tabicl_batch():
            ekw["batch_size"] = tabicl_batch()
        ft = LoRATabICL(epochs=epochs, learning_rate=lr, patience=patience, device=device, random_state=seed,
                        time_limit=time_limit, verbose=True, max_data_size=chunk, extra_classifier_kwargs=ekw or None)
        ft.fit(Xc, yc, X_val=Xv, y_val=yv)
        model = ft.model_
        info["adapters"] = lora.adapter_state(model)
        lora.merge(model)
        torch.save({"config": ft.model_config_, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
                   out_ckpt)
    else:
        import tabpfn.finetuning.finetuned_base as fb
        from tabpfn.constants import ModelVersion
        from tabpfn.finetuning import FinetunedTabPFNClassifier
        from tabpfn.model_loading import clear_built_model_cache, save_tabpfn_model

        clear_built_model_cache()
        orig = fb._parameters_unused_by_task

        def patched(model, task_type):
            unused = list(orig(model, task_type))
            info["n_lora_params"] = lora.inject(model)
            info["n_params"] = sum(p.numel() for p in model.parameters())
            return unused

        class LoRATabPFN(FinetunedTabPFNClassifier):
            def _evaluate_model(self, *a, **k):
                r = super()._evaluate_model(*a, **k)
                curve.append(float(r.primary))
                if FORCE_FT and len(curve) == 1:
                    return dataclasses.replace(r, primary=self._get_initial_best_metric())
                return r

        fb._parameters_unused_by_task = patched
        try:
            ft = LoRATabPFN(device=device, epochs=epochs, learning_rate=lr, early_stopping_patience=patience,
                            random_state=seed, time_limit=time_limit, model_version=ModelVersion(TABPFN_VERSION),
                            n_finetune_ctx_plus_query_samples=chunk)
            ft.fit(Xc, yc, X_val=Xv, y_val=yv)
        finally:
            fb._parameters_unused_by_task = orig
        inf = ft.finetuned_inference_classifier_
        mods = inf.models_
        info["adapters"] = lora.adapter_state(mods[0])
        for m in mods:
            lora.merge(m)
        save_tabpfn_model(inf, out_ckpt)
        clear_built_model_cache()
    _curve_info(info, curve)
