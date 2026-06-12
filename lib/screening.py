"""
Round-robin screening helpers.

The notebook controls the grid (a small "dummy" grid for a quick run, or the full
paper grid) and the spec(s). Each candidate trains the class-wise model in stratified
CV and is scored by  quality = mean_bacc + 0.2*entropy - 0.2*dominance, accepting only
candidates that classify well AND learn mixed, non-degenerate weights. Per-candidate
results are cached under <repo>/cache/screening/ (resumable).
"""
import sys
import json
import hashlib
import pickle
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

from . import toy_data as td

_MODEL = None
_CACHE = None


def setup(repo_root, models_dir=None):
    """Import M3GLVQ_Label from models/ and create the screening cache dir."""
    global _MODEL, _CACHE
    repo_root = Path(repo_root)
    models_dir = Path(models_dir) if models_dir else (repo_root / "models")
    if str(models_dir) not in sys.path:
        sys.path.insert(0, str(models_dir))
    from M3GLVQ_label import M3GLVQ_Label
    _MODEL = M3GLVQ_Label
    _CACHE = repo_root / "cache" / "screening"
    _CACHE.mkdir(parents=True, exist_ok=True)
    return _CACHE


def _balanced_acc(y_true, pred):
    return float(np.mean([(pred[y_true == c] == c).mean() for c in np.unique(y_true)]))


def _entropy(p):
    p = np.asarray(p, float); p = p / (p.sum() + 1e-12)
    return float(-np.sum(p * np.log(p + 1e-12)) / np.log(len(p)))


def _key(spec_name, seed, sep, noise, eta, region_counts, n_splits, T, cv_seed):
    payload = {"v": "screen_v1", "spec": spec_name, "seed": int(seed), "sep": float(sep),
               "noise": float(noise), "eta": float(eta), "regions": region_counts,
               "n_splits": n_splits, "T": T, "cv_seed": cv_seed,
               "w0": td.w0.round(8).tolist(), "w1": td.w1.round(8).tolist()}
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def evaluate_candidate(spec_name, region_counts, seed, sep, noise, eta,
                       n_splits=3, T=200, cv_seed=42,
                       min_bacc=0.70, min_entropy=0.45, max_dom=0.80, force=False):
    """Evaluate one candidate (cached). Returns a result dict."""
    path = _CACHE / f"{_key(spec_name, seed, sep, noise, eta, region_counts, n_splits, T, cv_seed)}.pkl"
    if path.exists() and not force:
        obj = pickle.load(open(path, "rb")); obj["cache_hit"] = True
        return obj

    specs = td.make_balanced_specs_like(td.BASE_SPECS, {0: region_counts[0], 1: region_counts[1]})
    K = td.get_K_from_specs(specs)
    X, y, region = td.generate_mixed_data(seed=seed, sep=sep, noise_scale=noise, specs_local=specs)
    D_blocks = td.make_D_blocks_from_X(X)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
    baccs, f1s, ent, dom = [], [], {0: [], 1: []}, {0: [], 1: []}
    uniform = np.ones(td.N_BLOCKS) / td.N_BLOCKS
    for tr, te in skf.split(np.zeros(len(y)), y):
        DLtr = [D[np.ix_(tr, tr)] for D in D_blocks]
        DLte = [D[np.ix_(te, tr)] for D in D_blocks]
        m = _MODEL(K=K, T=T, eta=eta)
        m.v_init_per_label = {0: np.sqrt(uniform), 1: np.sqrt(uniform)}
        m.fit(DLtr, y[tr])
        pred = m.predict(DLte)
        baccs.append(_balanced_acc(y[te], pred))
        f1s.append(f1_score(y[te], pred, pos_label=1, zero_division=0))
        vl = m.get_vweights()
        for lab in (0, 1):
            p = np.asarray(vl[lab]["a_sq"], float)
            ent[lab].append(_entropy(p)); dom[lab].append(float((p / (p.sum() + 1e-12)).max()))

    bacc = float(np.mean(baccs))
    e0, e1 = float(np.mean(ent[0])), float(np.mean(ent[1]))
    d0, d1 = float(np.mean(dom[0])), float(np.mean(dom[1]))
    quality = bacc + 0.20 * (e0 + e1) / 2 - 0.20 * (d0 + d1) / 2
    accepted = (bacc >= min_bacc and e0 >= min_entropy and e1 >= min_entropy
                and d0 <= max_dom and d1 <= max_dom)
    obj = {"spec_name": spec_name, "seed": int(seed), "sep": float(sep),
           "noise_scale": float(noise), "eta": float(eta), "balanced_acc": bacc,
           "f1": float(np.mean(f1s)), "entropy_label0": e0, "entropy_label1": e1,
           "dominance_label0": d0, "dominance_label1": d1,
           "quality_score": float(quality), "accepted": bool(accepted), "cache_hit": False}
    pickle.dump(obj, open(path, "wb"))
    return obj


def run_screening(specs, seeds, seps, noises, etas, batch=5, progress=True, **kw):
    """Round-robin over the given specs and grid.

    specs: dict {spec_name: (n0, n1)}.  seeds/seps/noises/etas: iterables.
    Returns (df_all, df_accepted), both sorted by quality_score.
    """
    try:
        from tqdm.notebook import tqdm
    except Exception:
        tqdm = None

    combos = {s: list(product(list(seeds), list(seps), list(noises), list(etas))) for s in specs}
    total = sum(len(v) for v in combos.values())
    print(f"Round-robin screening | specs={list(specs)} | candidates={total} | cache={_CACHE}")

    rows, hits, new = [], 0, 0
    bar = tqdm(total=total, desc="screening") if (tqdm and progress) else None
    maxlen = max(len(v) for v in combos.values())
    for start in range(0, maxlen, batch):
        for spec, rc in specs.items():
            for (seed, sep, noise, eta) in combos[spec][start:start + batch]:
                obj = evaluate_candidate(spec, rc, seed, sep, noise, eta, **kw)
                hits += obj["cache_hit"]; new += (not obj["cache_hit"])
                rows.append({k: v for k, v in obj.items() if k != "cache_hit"})
                if bar:
                    bar.update(1); bar.set_postfix({"hit": hits, "new": new})
    if bar:
        bar.close()

    df = pd.DataFrame(rows).sort_values(["spec_name", "quality_score"],
                                        ascending=[True, False]).reset_index(drop=True)
    acc = df[df["accepted"]].copy()
    print(f"Done: {len(df)} candidates | cache hits {hits} | new {new} | accepted {len(acc)}")
    return df, acc
