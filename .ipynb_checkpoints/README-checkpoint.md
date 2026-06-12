# Stabilizing M³GLVQ and Localizing Dissimilarity Contributions

Code and synthetic benchmark for the WSOM paper *"Stabilizing M³GLVQ and
localizing dissimilarity contributions"* (Bader & Zühlke).

Many real-world problems describe objects through an ensemble of different feature
groups that must be integrated for a good representation. When the data is relational,
only pairwise dissimilarities are available and they need not satisfy all metric
conditions, which suggests *median* variants of Generalized Learning Vector
Quantization (GLVQ). This repository analyzes and enhances **M³GLVQ** — median GLVQ
over multiple dissimilarity matrices with learnable per-view weights — in two ways:

1. **Harmonized weighting (sM³GLVQ).** A squared-weight parametrization of the
   dissimilarity weights with a clean gradient step. The effective per-view weight is
   `a_v²`, which is non-negative by construction, so no projection onto the positive
   orthant is required — only a rescaling to `Σ_v a_v² = 1` (L2-normalization of `a`).
2. **Localized (class-wise) variant.** Instead of one weight vector shared across all
   classes, a separate weight vector `a^(l)` is learned per class, so that each class
   can emphasize the views that are discriminative *for it*.

Both contributions are validated on a synthetic benchmark constructed so that the
attainable performance is strictly ordered: single dissimilarity < global weighting <
class-wise weighting.

---

## Method

### Cost function

The method combines the simplified Median GLVQ of Paaßen [1] with the multi-view
dissimilarity weighting of Zühlke [2]:

```
CF = Σ_i  (d⁺_i − d⁻_i) / (d⁺_i + d⁻_i)
```

where `d⁺_i` and `d⁻_i` are the overall dissimilarities from training point `i` to the
closest prototype of the correct and the wrong class, aggregated over the `V` views
with squared weights:

```
d⁺_i = Σ_v (a⁺_v)² · d⁺_{i,v}        d⁻_i = Σ_v (a⁻_v)² · d⁻_{i,v}
```

### Weight update

The view weights are adapted by gradient descent on `CF`. Using the chain rule, the
derivatives with respect to the weight of the decisive view `v*` are

```
∂CF/∂a⁺_{v*} =  4 a⁺_{v*} d⁺_{i,v*} d⁻ / (d⁺ + d⁻)²
∂CF/∂a⁻_{v*} = −4 a⁻_{v*} d⁻_{i,v*} d⁺ / (d⁺ + d⁻)²
```

The harmonized scheme descends this gradient and renormalizes `a` to unit L2 norm
(so `Σ_v a_v² = 1`) without any simplex projection. The class-wise variant applies the
same update independently per class, collecting only the points of that class.

---

## Repository structure

```
.
├── README.md
├── requirements.txt
├── models/
│   ├── M3GLVQ_global.py        # harmonized global variant (sM³GLVQ)
│   ├── M3GLVQ_label.py         # class-wise / localized variant
│   └── M3GLVQ_global_alt.py    # previous projection-based update (baseline)
├── notebooks/
│   ├── 01_generate_toy_data.ipynb   # builds + saves the synthetic data set, then visualizes it
│   └── 02_evaluation.ipynb          # trains all variants, produces the results table and MDS panels
└── data/
    └── spec_15_15_3_matrizen_labels.pkl   # written by notebook 01, read by notebook 02
```

The two notebooks communicate through **one fixed file**: notebook 01 writes the
generated data set to `data/spec_15_15_3_matrizen_labels.pkl`, and notebook 02 reads
exactly that path. Running 01 once is therefore the only prerequisite for 02.

---

## Reproduction

```bash
pip install -r requirements.txt
```

1. **Generate the data:** run `notebooks/01_generate_toy_data.ipynb` end to end. It
   reconstructs the selected configuration (see below), builds the three dissimilarity
   matrices, saves them to `data/`, and shows the MDS visualization of the three views.
2. **Evaluate:** run `notebooks/02_evaluation.ipynb`. It loads the saved data set,
   performs a per-label prototype-count grid search for each variant, evaluates all
   variants out-of-fold, and produces the results table and the MDS panels.

Expensive steps in notebook 02 are cached next to the data file
(`data/m3glvq_cache_v3/…`), so re-runs load previous results instead of recomputing.

---

## The synthetic benchmark (detailed)

The paper describes the generator only briefly; this section documents it in full,
with the rationale and references for every building block.

### Design goal

Each sample is built from `V = 3` views (blocks) of two dimensions each and thus lives
in ℝ⁶; one Euclidean dissimilarity matrix `D^(v) ∈ [0,1]^{m×m}` is derived per block,
after which only the three matrices enter the model. The data set is constructed to
enforce the ordering

```
max_v P_single(v)  <  P_global  <  P_classwise
```

so that a correct implementation must reproduce it. The objective is this *ordering*,
not the exact numerical recovery of the generating weights: under noise, finite sample
size, and the non-identifiability induced by `Σ_v a_v² = 1`, the learned weights are
not expected to coincide with the ground truth.

### Ground-truth relevance

The class-specific relevance of the views is fixed a priori by two weight vectors on
the probability simplex:

```
w^(0) = (0.60, 0.30, 0.10)
w^(1) = (0.10, 0.30, 0.60)
```

The profiles are near-opposite: view 1 is the dominant discriminative source for
class 0, view 3 for class 1, while view 2 contributes moderately to both. No single
view separates both classes, which pushes every single-dissimilarity model below a
good global mixture; and the optimum for one class is suboptimal for the other, which
pushes any shared global weighting below a class-wise one.

### Base specification

Class 0 has 320 samples, class 1 has 270 (`m = 590`), a mild imbalance mirroring the
applied setting. Both classes share the mean within-region scale `s̄ = 0.65`. Each
class is split into **15 regions**, giving each class a genuinely multimodal structure
(rather than one compact cluster) without overpopulating the space.

### Generator building blocks

The generator produces, per class, a multimodal arrangement of local regions. Each
block has a specific purpose:

- **Region centers — multimodality.** Centers `μ_k^(v) ∈ ℝ²` act as the modes of a
  per-class Gaussian mixture [3], which is what makes each class multimodal and
  therefore requires several prototypes rather than one.

- **Random unit direction — irregular placement.** Each center is reached from the
  origin along a direction `u_k^(v)` drawn uniformly on the unit circle by normalizing
  an isotropic Gaussian vector [4, 5]. Decoupling direction from distance scatters the
  centers radially instead of along a line or grid, avoiding an artificially regular
  layout.

- **Relevance-scaled radius — encoding the ground truth.** The center is placed at
  radius `sep · √(w_c^(v)) · ε_k^(v)`, so the mean spread in a view is tied to that
  view's class relevance; an additive class shift `(c − ½)·0.25·sep·√(w_c^(v))` pushes
  the two classes apart precisely in the views relevant for the respective class.

- **Log-normal jitter — positive multiplicative noise.** The factors
  `ε_k^(v) ~ LogNormal(0, 0.35²)` (radius) and `η_k ~ LogNormal(0, 0.30²)`
  (within-region spread, `σ_k = s̄ · noise · η_k`) vary scales multiplicatively. The
  log-normal is the natural choice for a strictly positive scale factor with neutral
  median (= 1), so distances and densities vary irregularly without ever becoming
  negative [6].

- **Dirichlet region sizes — uneven, realistic regions.** The per-class point budget
  is distributed over its regions by a Dirichlet draw with concentration `α = 1.4`
  (plus a small per-region minimum). The Dirichlet is the canonical distribution over
  proportions on the simplex [3]; a concentration slightly above 1 yields moderately
  unequal region sizes, since equally large and equally dense regions would be
  unrealistically uniform and too easy to exploit.

- **Rotation, anisotropy, curvature — non-trivial region shape.** Within a region the
  samples are `x_i^(v) = μ_k^(v) + σ_k · T_k^(v) · z_i` with `z_i ~ N(0, I₂)` and
  `T_k^(v) = R_k^(v) · diag(a)`, a random rotation `R_k^(v)` and a moderate
  axis-dependent scaling with factors in `[0.55, 1.80]`, so regions are ellipsoidal
  rather than isotropic. A small `tanh`-shaped curvature on the second coordinate keeps
  local class boundaries from being perfectly linear.

- **Normalization.** Each view-wise distance matrix is normalized to `[0,1]` by its
  maximum, placing the three views on a comparable scale and preventing trivial weight
  preferences induced by magnitude differences alone.

### Controls and selection

The practical controls are `sep` (separation) and `noise` (within-region spread);
together with the random seed they fix one realization. They were chosen by a screening
search that, for each candidate, trained the class-wise model in stratified 3-fold CV
and scored it by

```
quality = mean_bacc + 0.2 · mean_entropy − 0.2 · mean_dominance
```

retaining only candidates with balanced accuracy ≥ 0.70 and, for both classes,
normalized weight entropy ≥ 0.45 and dominance ≤ 0.80. This favors data sets on which
the class-wise model classifies well *and* learns genuinely mixed, non-degenerate
weights. The screening optimizes only this criterion — **not** the target ordering,
which is verified independently in the evaluation. The reported configuration for 15
regions per class is `sep = 7.0`, `noise = 0.8`, `η = 0.01`, with a fixed seed.

---

## Results

Out-of-fold performance on the synthetic data set (`m = 590`); each configuration uses
its own grid-selected prototype counts `K₀/K₁`.

| Configuration | K₀/K₁ | balanced acc. | macro-F₁ |
|---|---|---|---|
| MGLVQ — view 1 | 13/15 | 0.863 ± 0.009 | 0.860 ± 0.009 |
| MGLVQ — view 2 | 13/9 | 0.838 ± 0.008 | 0.842 ± 0.008 |
| MGLVQ — view 3 | 7/13 | 0.855 ± 0.005 | 0.851 ± 0.005 |
| sM³GLVQ (global, harmonized) | 11/11 | 0.928 ± 0.017 | 0.929 ± 0.018 |
| M³GLVQ (global, prior update) | 11/7 | 0.925 ± 0.012 | 0.928 ± 0.012 |
| **sM³GLVQ (class-wise)** | 17/17 | **0.981 ± 0.004** | **0.983 ± 0.004** |

The ordering single < global < class-wise holds as designed. The two global variants
perform almost identically, showing that the harmonized, projection-free update matches
the previous projection-based scheme in accuracy while being simpler; the class-wise
variant improves clearly over both.

---

## References

1. B. Paaßen. Median Generalized Learning Vector Quantization (`proto-dist-ml`,
   `proto_dist_ml/mglvq.py`), GNU GPLv3.
   https://gitlab.ub.uni-bielefeld.de/bpaassen/proto-dist-ml
2. D. Zühlke. *Vector quantization based learning algorithms for mixed data types and
   their application in cognitive support systems for biomedical research.* PhD thesis,
   University of Groningen, 2012. ISBN 978-90-9027048-7.
3. C. M. Bishop. *Pattern Recognition and Machine Learning.* Springer, 2006.
4. M. E. Muller. A note on a method for generating points uniformly on n-dimensional
   spheres. *Communications of the ACM* 2(4), 19–20 (1959).
5. G. Marsaglia. Choosing a point from the surface of a sphere. *The Annals of
   Mathematical Statistics* 43(2), 645–646 (1972).
6. E. Limpert, W. A. Stahel, M. Abbt. Log-normal distributions across the sciences:
   keys and clues. *BioScience* 51(5), 341–352 (2001).

## Acknowledgements

Developed within the project PLan_CV. Within the funding programme FH-Personal, the
project PLan_CV (reference number 03FHP109) is funded by the German Federal Ministry of
Research, Technology and Space (BMFTR) and the Joint Science Conference (GWK).
