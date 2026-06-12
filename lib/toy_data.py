"""
Synthetic data generator and dissimilarity matrices (WSOM toy benchmark).

Self-contained: ground-truth weights and base spec are module-level defaults that the
notebook may override (e.g. lib.toy_data.W0 = ...). Functions are unchanged in their
core logic from the original WSOM_Toy_Data notebook.
"""
import numpy as np
from scipy.spatial.distance import pdist, squareform

# Block structure: 3 views of 2 dimensions each -> 6D points
N_BLOCKS = 3
DIMS = 2
D_TOTAL = N_BLOCKS * DIMS
b_slice = [slice(b * DIMS, (b + 1) * DIMS) for b in range(N_BLOCKS)]

# Ground-truth per-view relevance per class (used for generation)
w0 = np.array([0.60, 0.30, 0.10], dtype=float); w0 = w0 / w0.sum()
w1 = np.array([0.10, 0.30, 0.60], dtype=float); w1 = w1 / w1.sum()

# Base spec: (mean within-region spread, point count) per region
BASE_SPECS = {
    0: [(0.4, 80), (0.9, 80), (0.6, 80), (0.2, 80)],   # class 0 -> 320 points
    1: [(0.5, 90), (1.1, 90), (0.8, 90)],              # class 1 -> 270 points
}



def make_balanced_specs_like(base_specs, n_regions_per_label, min_points_per_region=12):
    """Distribute each label's total point count evenly over k regions."""
    new_specs = {}
    for lab in sorted(base_specs):
        total_n = int(sum(n for sd, n in base_specs[lab]))
        mean_sd = float(np.mean([sd for sd, n in base_specs[lab]]))
        k = int(n_regions_per_label[lab])

        if total_n / k < min_points_per_region:
            raise ValueError(f"Too many regions for label {lab}: {k} for {total_n} points.")

        base_n = total_n // k
        rest = total_n % k

        new_specs[lab] = [
            (mean_sd, base_n + (1 if i < rest else 0))
            for i in range(k)
        ]
    return new_specs


def generate_mixed_data(seed=0, sep=5.0, noise_scale=1.0, specs_local=None):
    """
    Generate the synthetic data:
    - regions of unequal size (Dirichlet)
    - regions of unequal density (log-normal)
    - centers in random directions/radii (not along a line)
    - mild overlaps, local curvature
    - fully reproducible via seed
    """
    rng = np.random.default_rng(seed)

    X_parts, y_parts, region_parts = [], [], []
    region_offset = 0

    weights_by_label = {0: w0 / np.sum(w0), 1: w1 / np.sum(w1)}

    for lab in [0, 1]:
        w_lab = weights_by_label[lab]
        n_regions = len(specs_local[lab])

        total_n = int(sum(n for sd, n in specs_local[lab]))
        base_sd = float(np.mean([sd for sd, n in specs_local[lab]]))

        # irregular region sizes via Dirichlet (smaller alpha -> more unequal)
        alpha = np.ones(n_regions) * 1.4
        proportions = rng.dirichlet(alpha)
        counts = np.maximum(6, np.round(proportions * total_n).astype(int))

        # correct the sum to exactly total_n
        diff = total_n - counts.sum()
        while diff != 0:
            if diff > 0:
                idx = rng.integers(0, n_regions)
                counts[idx] += 1
                diff -= 1
            else:
                candidates = np.where(counts > 6)[0]
                if len(candidates) == 0:
                    break
                idx = rng.choice(candidates)
                counts[idx] -= 1
                diff += 1

        X_lab_parts, reg_lab, centers = [], [], []

        # random center per region and block
        for k in range(n_regions):
            center = np.zeros(D_TOTAL)
            for b in range(N_BLOCKS):
                sl = b_slice[b]

                direction = rng.normal(size=DIMS)
                direction = direction / (np.linalg.norm(direction) + 1e-12)

                # sep -> global extent, sqrt(w) -> view relevance
                radius = sep * np.sqrt(w_lab[b]) * rng.lognormal(mean=0.0, sigma=0.35)

                # small global label shift
                label_shift = (lab - 0.5) * sep * 0.25 * np.sqrt(w_lab[b])

                center[sl] = direction * radius + label_shift
            centers.append(center)

        # points: unequal density, slightly elliptical/curved
        for k in range(n_regions):
            n_k = int(counts[k])
            sd_k = base_sd * noise_scale * rng.lognormal(mean=0.0, sigma=0.30)

            pts_blocks = []
            for b in range(N_BLOCKS):
                sl = b_slice[b]

                # random rotation + moderate anisotropy
                A = rng.normal(size=(DIMS, DIMS))
                U, _, Vt = np.linalg.svd(A, full_matrices=False)
                R = U @ Vt

                scales = rng.lognormal(mean=0.0, sigma=0.25, size=DIMS)
                scales = np.clip(scales, 0.55, 1.80)

                transform = R @ np.diag(scales)
                noise = rng.normal(size=(n_k, DIMS)) @ transform.T
                block_pts = centers[k][sl] + sd_k * noise

                # slight local curvature
                if DIMS >= 2:
                    bend = 0.08 * sd_k * rng.normal(size=n_k)
                    block_pts[:, 1] += bend * np.tanh(block_pts[:, 0])

                pts_blocks.append(block_pts)

            pts = np.hstack(pts_blocks)
            X_lab_parts.append(pts)
            reg_lab += [k] * n_k

        X_lab = np.vstack(X_lab_parts)
        X_parts.append(X_lab)
        y_parts.append(np.full(len(X_lab), lab))
        region_parts.append(np.array(reg_lab) + region_offset)
        region_offset += n_regions

    X_new = np.vstack(X_parts)
    y_new = np.concatenate(y_parts)
    region_new = np.concatenate(region_parts)
    return X_new, y_new, region_new


def make_D_blocks_from_X(X):
    """One normalized Euclidean distance matrix per block."""
    D_blocks = []
    for b in range(N_BLOCKS):
        D = squareform(pdist(X[:, b_slice[b]]))
        D = D / (D.max() + 1e-12)
        D_blocks.append(D)
    return D_blocks


def get_K_from_specs(specs_local):
    return {0: len(specs_local[0]), 1: len(specs_local[1])}

def generate_selected(seed=0, sep=7.0, noise_scale=0.8, region_counts=(15, 15)):
    """Generate the hardcoded spec for reproducibility. Returns X, y, region, D_blocks, specs, K."""
    specs = make_balanced_specs_like(BASE_SPECS, {0: region_counts[0], 1: region_counts[1]})
    X, y, region = generate_mixed_data(seed=seed, sep=sep, noise_scale=noise_scale, specs_local=specs)
    D_blocks = make_D_blocks_from_X(X)
    return X, y, region, D_blocks, specs, get_K_from_specs(specs)
