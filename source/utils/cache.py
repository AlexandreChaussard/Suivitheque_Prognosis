import numpy as np
import torch
import hashlib
import joblib
import json
import os

def _sha1_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()

def _sha1_jsonable(obj) -> str:
    def _default(o):
        # make numpy/scikit objects jsonable
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
        return str(o)
    js = json.dumps(obj, sort_keys=True, default=_default).encode("utf-8")
    return hashlib.sha1(js).hexdigest()

def _pipeline_params_fingerprint(pipe) -> str:
    try:
        params = pipe.get_params(deep=True)
    except Exception as e:
        print(f"Falling back to shallow params due to: {e}")
        params = pipe.get_params(deep=False)
    return _sha1_jsonable(params)

def _train_index_fingerprint(idx: np.ndarray) -> str:
    return _sha1_bytes(np.asarray(idx, dtype=np.int64).tobytes(order="C"))

def _ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def _torch_steps_in(pipe):
    if hasattr(pipe, "named_steps"):
        for name, step in pipe.named_steps.items():
            if hasattr(step, "model_"):
                yield name, step

def _move_torch_estimators(pipe, device_str: str):
    device = torch.device(device_str)
    for _, step in _torch_steps_in(pipe):
        try:
            step.model_.to(device)
            if hasattr(step, "device_"):
                step.device_ = device
        except Exception as e:
            print(f"Could not move step '{type(step).__name__}' to {device_str}: {e}")

def _save_pipeline_cached(pipe, path_model: str):
    # move to CPU for cross-computer compatibility
    _move_torch_estimators(pipe, "cpu")
    joblib.dump(pipe, path_model)
    # restore to original device for continued use in this process
    if torch.cuda.is_available():
        _move_torch_estimators(pipe, "cuda")
    else:
        _move_torch_estimators(pipe, "cpu")

def _load_pipeline_cached(path_model: str):
    pipe = joblib.load(path_model)
    if torch.cuda.is_available():
        _move_torch_estimators(pipe, "cuda")
    return pipe


def hash_dataset(X: np.ndarray, y: np.ndarray, taxa_names: list[str]) -> str:
    parts = [
        str(X.shape).encode(),
        X.tobytes(order="C"),
        np.asarray(y, dtype=np.int64).tobytes(order="C"),
        ("|".join(map(str, taxa_names))).encode(),
    ]
    h = hashlib.sha1()
    for p in parts: h.update(p)
    return h.hexdigest()

def create_cache(cfg):
    cov = "microbiome" if cfg.covariates is None else "covariates"
    cache_dir = os.path.join(cfg.artifacts_dir, cfg.model, cfg.transform, cov)
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir

def hash_split(cfg, hashed_dataset, split_id, train_indices, pipe):
    split_key = {
        "data_fp": hashed_dataset,
        "model_name": cfg.model,
        "transform": cfg.transform,
        "cv_folds": cfg.cv_folds,
        "cv_repeats": cfg.cv_repeats,
        "random_state": cfg.random_state,
        "split_id": split_id,
        "train_idx_fp": _train_index_fingerprint(train_indices),
        "pipeline_params_fp": _pipeline_params_fingerprint(pipe),
    }
    key_hash = _sha1_jsonable(split_key)
    return key_hash

def load_or_fit_split(cfg, Xtr, ytr, hashed_dataset, split_id, train_indices, pipe, pbar=None):
    cache_root = create_cache(cfg)
    split_fp = hash_split(cfg, hashed_dataset, split_id, train_indices, pipe)
    model_path = os.path.join(cache_root, f"split_{split_id:03d}_{split_fp}.joblib")
    if os.path.exists(model_path):
        if pbar is not None:
            pbar.set_description("Loading")
            pbar.refresh()
        try:
            pipe = _load_pipeline_cached(model_path)
        except Exception as e:
            pbar.set_description(f"Training {split_id}")
            print(f"Failed to load cached model for split {split_id} ({e}); refitting.")
            pipe.fit(Xtr, ytr)
            _save_pipeline_cached(pipe, model_path)
    else:
        if pbar is not None:
            pbar.set_description(f"Training {split_id}")
            pbar.refresh()
        pipe.fit(Xtr, ytr)
        _save_pipeline_cached(pipe, model_path)
    return pipe