# Imports, cache helpers and global constants
import os, sys, json, hashlib, pickle, warnings
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.manifold import MDS

# model classes are imported in load_data() once MODELS_DIR is known

try:
    from tqdm.notebook import tqdm
except Exception:
    try:
        from tqdm.auto import tqdm
    except Exception:
        tqdm = None

warnings.filterwarnings("ignore", category=FutureWarning)

# numpy pickle compatibility shim (old/new numpy)
try:
    import numpy.core as _nc
    import numpy.core.multiarray as _ncm
    import numpy.core.numeric as _ncn
    import numpy.core.numerictypes as _nct
    sys.modules.setdefault('numpy._core', _nc)
    sys.modules.setdefault('numpy._core.multiarray', _ncm)
    sys.modules.setdefault('numpy._core.numeric', _ncn)
    sys.modules.setdefault('numpy._core.numerictypes', _nct)
except Exception:
    pass

GLOBAL_SEED = 42
rng = np.random.default_rng(GLOBAL_SEED)

# Data structure: 3 origin dissimilarity matrices (views), 2D each.
N_BLOCKS = 3
DIMS = 2
b_slice = [slice(b * DIMS, (b + 1) * DIMS) for b in range(N_BLOCKS)]

# Cache configuration
# CACHE_ROOT is set in load_data(): <repo>/cache/m3glvq_cache_v3/<spec>_<signature>.
# The signature and key logic are IDENTICAL to the original notebook, so an existing
# m3glvq_cache_v3 folder can simply be copied into <repo>/cache/ and will be reused.
CACHE_VERSION  = "cache_v3_toy"
FORCE_RECOMPUTE = False          # True -> recompute everything


def _json_default(obj):
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.ndarray):  return obj.tolist()
    if isinstance(obj, Path):        return str(obj)
    if isinstance(obj, (set, tuple)):return list(obj)
    raise TypeError(f"Object not JSON-serializable: {type(obj)}")


def stable_hash(obj, n=16):
    s = json.dumps(obj, sort_keys=True, default=_json_default, ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:n]


def array_digest(a, n=16):
    arr = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode()); h.update(str(arr.dtype).encode())
    h.update(arr.view(np.uint8))
    return h.hexdigest()[:n]


def safe_name(x):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(x))


CACHE_DIR = None


def _set_cache_dir(p):
    global CACHE_DIR
    CACHE_DIR = p


def cache_path(section, key_payload, suffix="pkl"):
    """Path of a cache entry; uses the module-level CACHE_DIR."""
    section_dir = CACHE_DIR / section
    section_dir.mkdir(parents=True, exist_ok=True)
    key = stable_hash({"version": CACHE_VERSION, "payload": key_payload}, n=24)
    return section_dir / f"{key}.{suffix}"


def load_cache(section, key_payload):
    path = cache_path(section, key_payload)
    if FORCE_RECOMPUTE or not path.exists():
        return None, False, path
    with open(path, "rb") as f:
        return pickle.load(f), True, path


def save_cache(section, key_payload, value):
    path = cache_path(section, key_payload)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)          # atomic write
    return path


def cached_compute(section, key_payload, compute_fn, label=None, verbose=True):
    value, hit, path = load_cache(section, key_payload)
    if hit:
        if verbose: print(f"[CACHE HIT]  {label or section}: {path.name}")
        return value
    if verbose: print(f"[CACHE MISS] {label or section}: computing")
    value = compute_fn()
    save_cache(section, key_payload, value)
    return value


def show_cache_summary():
    if not CACHE_DIR.exists():
        print("No cache directory yet."); return
    files = list(CACHE_DIR.rglob("*.pkl"))
    total_mb = sum(p.stat().st_size for p in files) / 1024**2
    print(f"Cache: {len(files)} files, {total_mb:.2f} MB  @ {CACHE_DIR}")
    for section in sorted(p.name for p in CACHE_DIR.iterdir() if p.is_dir()):
        n = len(list((CACHE_DIR / section).glob("*.pkl")))
        print(f"  {section}: {n}")


# Helpers: metrics, MDS, CV/OOF routines
def metrics_dict(y_true, y_pred):
    return {
        'accuracy':    accuracy_score(y_true, y_pred),
        'balanced_acc':float(np.mean([(y_pred[y_true==c]==c).mean() for c in np.unique(y_true)])),
        'precision_0': precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        'precision_1': precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        'recall_0':    recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        'recall_1':    recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        'f1_macro':    f1_score(y_true, y_pred, average='macro', zero_division=0),
    }


def mds_embed(D, seed=0):
    try:
        m = MDS(n_components=2, dissimilarity='precomputed',
                random_state=seed, n_init=1, normalized_stress='auto')
    except TypeError:
        m = MDS(n_components=2, dissimilarity='precomputed',
                random_state=seed, n_init=1)
    return m.fit_transform(D)


def mds_embed_cached(D, name, seed=0):
    """Cached MDS embedding so figures are instant after a restart."""
    key_payload = {
        "data_signature": DATA_SIGNATURE,
        "name": name,
        "seed": seed,
        "D_digest": array_digest(D),
        "mds": {"n_components": 2, "dissimilarity": "precomputed", "n_init": 1},
    }
    return cached_compute(
        "mds_embeddings",
        key_payload,
        lambda: mds_embed(D, seed=seed),
        label=f"MDS {name}",
        verbose=False,
    )


def combine_D_blocks(D_blocks, weights):
    w = np.asarray(weights, float); w = w / (w.sum() + 1e-12)
    return sum(wi*D for wi, D in zip(w, D_blocks))


def cv_eval(D_blocks, y, make_model_fn, n_splits=5, seed=42, collect_weights=False):
    """K-fold CV. Aggregated metrics; with collect_weights=True also the per-fold
    learned (normalized) view weights under out['weight_runs']."""
    n = len(y); skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    test_accs, train_accs, weight_rows = [], [], []
    for fold, (tr, te) in enumerate(skf.split(np.zeros(n), y)):
        DLtr = [D[np.ix_(tr, tr)] for D in D_blocks]
        DLte = [D[np.ix_(te, tr)] for D in D_blocks]
        m = make_model_fn(); m.fit(DLtr, y[tr])
        pred_te = m.predict(DLte)
        test_accs.append(metrics_dict(y[te], pred_te))
        train_accs.append(metrics_dict(y[tr], m.predict(DLtr)))   # train performance (overfitting check)
        if collect_weights:
            ba_fold = float(np.mean([(pred_te[y[te]==c]==c).mean() for c in np.unique(y)]))
            vl = m.get_vweights()
            if isinstance(vl, dict) and 'a_sq' in vl:                 # global: single vector
                a = np.asarray(vl['a_sq'], float); a = a/(a.sum()+1e-12)
                weight_rows.append({'fold': fold, 'scope': 'global', 'balanced_acc': ba_fold,
                                    **{f'View{j+1}': float(a[j]) for j in range(len(a))}})
            else:                                                     # label: per class
                for lab in sorted(vl):
                    a = np.asarray(vl[lab]['a_sq'], float); a = a/(a.sum()+1e-12)
                    weight_rows.append({'fold': fold, 'scope': f'label_{lab}', 'balanced_acc': ba_fold,
                                        **{f'View{j+1}': float(a[j]) for j in range(len(a))}})
    keys = test_accs[0].keys()
    out = {k: float(np.mean([a[k] for a in test_accs])) for k in keys}
    out.update({'train_'+k: float(np.mean([a[k] for a in train_accs])) for k in keys})
    out['overfit_gap'] = out['train_balanced_acc'] - out['balanced_acc']   # >0 = train better than test
    if collect_weights:
        out['weight_runs'] = weight_rows
    return out


def oof_predict_and_freq(D_blocks, y, make_model_fn, n_splits=5, n_repeats=5,
                         base_seed=100, collect_weights=False):
    """Out-of-fold over n_repeats; per-point p_correct.
    With collect_weights=True also the per-fit learned view weights."""
    n = len(y)
    n_correct = np.zeros(n); n_runs = np.zeros(n)
    pred_collected = np.zeros((n_repeats, n), dtype=int)
    weight_rows = []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=base_seed + r)
        pred_full = np.full(n, -1)
        for fold, (tr, te) in enumerate(skf.split(np.zeros(n), y)):
            DLtr = [D[np.ix_(tr, tr)] for D in D_blocks]
            DLte = [D[np.ix_(te, tr)] for D in D_blocks]
            m = make_model_fn(); m.fit(DLtr, y[tr])
            pred_te = m.predict(DLte)
            pred_full[te] = pred_te
            if collect_weights:
                ba_fold = float(np.mean([(pred_te[y[te]==c]==c).mean() for c in np.unique(y)]))
                vl = m.get_vweights()
                if isinstance(vl, dict) and 'a_sq' in vl:                 # global
                    a = np.asarray(vl['a_sq'], float); a = a/(a.sum()+1e-12)
                    weight_rows.append({'repeat': r, 'fold': fold, 'scope': 'global',
                                        'balanced_acc': ba_fold,
                                        **{f'View{j+1}': float(a[j]) for j in range(len(a))}})
                else:                                                     # label
                    for lab in sorted(vl):
                        a = np.asarray(vl[lab]['a_sq'], float); a = a/(a.sum()+1e-12)
                        weight_rows.append({'repeat': r, 'fold': fold, 'scope': f'label_{lab}',
                                            'balanced_acc': ba_fold,
                                            **{f'View{j+1}': float(a[j]) for j in range(len(a))}})
        pred_collected[r] = pred_full
        n_correct += (pred_full == y); n_runs += 1
    p_correct = n_correct / n_runs
    per_repeat = [metrics_dict(y, pred_collected[r]) for r in range(n_repeats)]
    keys = per_repeat[0].keys()
    agg = {k+'_mean': float(np.mean([m[k] for m in per_repeat])) for k in keys}
    agg.update({k+'_std': float(np.std([m[k] for m in per_repeat])) for k in keys})
    return p_correct, agg, pred_collected, weight_rows


def cache_key_common(extra=None):
    """Shared cache context for all experiments (keys identical to the original)."""
    base = {
        "data_signature": DATA_SIGNATURE,
        "T_FIT": T_FIT,
        "N_SPLITS_CV": N_SPLITS_CV,
        "CV_SEED": CV_SEED,
        "OOF_N_SPLITS": OOF_N_SPLITS,
        "OOF_N_REPEATS": OOF_N_REPEATS,
        "OOF_BASE_SEED": OOF_BASE_SEED,
    }
    if extra:
        base.update(extra)
    return base




# ------------------------------------------------------------
# Grid / training configuration (defaults match the original notebook,
# so an existing cache is reused; override these from the notebook to re-tune).
# ------------------------------------------------------------
T_FIT            = 150
ETA_GRID         = (0.01, 0.03, 0.05, 0.08)
K_GRID_OFFSETS_0 = (-8, -6, -4, -2, 0, 2)
K_GRID_OFFSETS_1 = (-8, -6, -4, -2, 0, 2)
N_SPLITS_CV      = 5
CV_SEED          = 42
OOF_N_SPLITS     = 5
OOF_N_REPEATS    = 5
OOF_BASE_SEED    = 100

# Filled by load_data():
D_blocks = y = X = region = None
K_TRUE = SPEC_NAME = DATA_SIGNATURE = CACHE_ROOT = CACHE_DIR = None
K_GRID_0 = K_GRID_1 = None
M3GLVQ_Global = M3GLVQ_Label = M3GLVQ_Global_Alt = None


def build_kgrids():
    """Rebuild K_GRID_0/1 from K_TRUE and the offsets (call after changing offsets)."""
    global K_GRID_0, K_GRID_1
    K_GRID_0 = tuple(sorted({int(K_TRUE[0] + o) for o in K_GRID_OFFSETS_0 if K_TRUE[0] + o >= 1}))
    K_GRID_1 = tuple(sorted({int(K_TRUE[1] + o) for o in K_GRID_OFFSETS_1 if K_TRUE[1] + o >= 1}))
    return K_GRID_0, K_GRID_1


def load_data(pkl_path, repo_root, models_dir=None, force_recompute=False):
    """Load the dataset, import the models, and set up the self-contained, copy-compatible cache.

    The cache lands in <repo_root>/cache/m3glvq_cache_v3/<spec>_<DATA_SIGNATURE>/. The
    DATA_SIGNATURE and per-entry keys are computed exactly as in the original notebook,
    so copying an old m3glvq_cache_v3 folder into <repo_root>/cache/ reuses it.
    """
    global D_blocks, y, X, region, K_TRUE, SPEC_NAME, DATA_SIGNATURE
    global CACHE_ROOT, CACHE_DIR, FORCE_RECOMPUTE
    global M3GLVQ_Global, M3GLVQ_Label, M3GLVQ_Global_Alt

    repo_root = Path(repo_root)
    models_dir = Path(models_dir) if models_dir else (repo_root / "models")
    if str(models_dir) not in sys.path:
        sys.path.insert(0, str(models_dir))
    from M3GLVQ_global import M3GLVQ_Global as _G
    from M3GLVQ_label import M3GLVQ_Label as _L
    from M3GLVQ_global_alt_nostab import M3GLVQ_Global as _A
    M3GLVQ_Global, M3GLVQ_Label, M3GLVQ_Global_Alt = _G, _L, _A

    FORCE_RECOMPUTE = bool(force_recompute)

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    if "D_blocks" not in data or "y" not in data:
        raise KeyError("The pickle must contain 'D_blocks' and 'y'.")
    D_blocks = [np.asarray(D, dtype=float) for D in data["D_blocks"]]
    y        = np.asarray(data["y"], dtype=int)
    X        = np.asarray(data["X"]) if data.get("X") is not None else None
    region   = np.asarray(data["region"]) if data.get("region") is not None else None

    if data.get("K") is not None:
        K_TRUE = {int(l): int(k) for l, k in data["K"].items()}
    elif data.get("specs") is not None:
        K_TRUE = {int(l): len(v) for l, v in data["specs"].items()}
    else:
        K_TRUE = {0: 15, 1: 15}
    SPEC_NAME    = data.get("spec_name", "spec_15_15")
    LABEL_COUNTS = {int(l): int(c) for l, c in zip(*np.unique(y, return_counts=True))}

    # checks (identical to the original)
    assert len(D_blocks) == N_BLOCKS
    assert all(D.shape == D_blocks[0].shape for D in D_blocks)
    assert D_blocks[0].shape[0] == D_blocks[0].shape[1] == len(y)
    for D in D_blocks:
        assert np.allclose(D, D.T, atol=1e-8)
        assert np.allclose(np.diag(D), 0.0, atol=1e-8)

    # DATA_SIGNATURE -- identical formula to the original notebook
    DATA_SIGNATURE = stable_hash({
        "cache_version": CACHE_VERSION,
        "spec_name": SPEC_NAME,
        "K_TRUE": K_TRUE,
        "label_counts": LABEL_COUNTS,
        "y": array_digest(y),
        "D_blocks": [array_digest(D) for D in D_blocks],
    }, n=16)

    # CACHE in <repo>/cache/m3glvq_cache_v3/<spec>_<sig> (self-contained, copy-compatible)
    CACHE_ROOT = (repo_root / "cache" / "m3glvq_cache_v3")
    CACHE_DIR  = CACHE_ROOT / f"{safe_name(SPEC_NAME)}_{DATA_SIGNATURE}"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _set_cache_dir(CACHE_DIR)

    build_kgrids()
    print("Loaded:", Path(pkl_path).name, "| K_TRUE:", K_TRUE, "| spec:", SPEC_NAME)
    print("DATA_SIGNATURE:", DATA_SIGNATURE)
    print("CACHE_DIR     :", CACHE_DIR)
    return data
