# Stabilizing M³GLVQ and Localizing Dissimilarity Contributions

Code and synthetic benchmark for the WSOM paper *"Stabilizing M³GLVQ and
localizing dissimilarity contributions"* (authors omitted for review).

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
   classes, a separate weight vector `a^(c)` is learned per class, so that each class
   can emphasize the views that are discriminative *for it*.

Both contributions are validated on a synthetic benchmark constructed so that the
attainable performance is ordered as single dissimilarity < global weighting <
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
├── lib/                              # generator, screening, evaluation, and plotting helpers
├── models/
│   ├── M3GLVQ_global.py             # harmonized global variant (sM³GLVQ)
│   ├── M3GLVQ_label.py             # class-wise / localized variant
│   ├── M3GLVQ_global_alt.py        # previous projection-based update (baseline)
│   └── M3GLVQ_global_alt_nostab.py # destabilized baseline (ablation)
├── notebooks/
│   ├── 01_generate_and_screening.ipynb  # screening, builds + saves the dataset, then visualizes it
│   └── 02_evaluation.ipynb              # trains all variants, produces the results table and MDS panels
├── data/
│   └── spec_15_15_3_matrizen_labels.pkl # written by notebook 01, read by notebook 02
├── cache/                           # cached intermediate results (see Reproduction)
└── figures/                         # generated figures
```

The two notebooks communicate through **one fixed file**: notebook 01 writes the
generated dataset to `data/spec_15_15_3_matrizen_labels.pkl`, and notebook 02 reads
exactly that path. Running 01 once is therefore the only prerequisite for 02.

The models require the `proto-dist-ml` package by Paaßen [1] for the underlying median
GLVQ implementation.

---

## Reproduction

```bash
pip install -r requirements.txt
```

1. **Generate the data:** run `notebooks/01_generate_and_screening.ipynb` end to end. It
   reconstructs the selected configuration (see below), builds the three dissimilarity
   matrices, saves them to `data/`, and shows the MDS visualization of the three views.
2. **Evaluate:** run `notebooks/02_evaluation.ipynb`. It loads the saved dataset,
   performs a per-class prototype-count grid search for each variant, evaluates all
   variants out-of-fold, and produces the results table and the MDS panels.

Expensive steps in notebook 02 are cached under `cache/m3glvq_cache_v3/`, so re-runs
load previous results instead of recomputing. The cache is keyed by a signature of the
generated dataset; if the dataset is regenerated, the signature changes and the steps
are recomputed. The cached results bundled here correspond to the numbers reported in
the paper; a fresh run may deviate by negligible amounts.

---

## The synthetic benchmark (detailed)

The paper describes the generator only briefly; this section documents it in full,
with the rationale and references for every building block.

### Design goal

Each sample is built from `V = 3` views (blocks) of two dimensions each and thus lives
in ℝ⁶; one Euclidean dissimilarity matrix `D^(v) ∈ [0,1]^{m×m}` is derived per block,
after which only the three matrices enter the model. The dataset is constructed to
target the ordering

```
max_v P_single(v)  <  P_global  <  P_classwise
```

The objective is this *ordering*, not the exact numerical recovery of the generating
weights: under noise, finite sample size, and the non-identifiability induced by
`Σ_v a_v² = 1`, the learned weights are not expected to coincide with the ground truth.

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
class is split into **15 regions**, giving each class a multimodal structure
(rather than one compact cluster) without overpopulating the space.

### Generator building blocks

The generator produces, per class, a multimodal arrangement of local regions. All
region-level quantities below implicitly depend on the class `c`. Each block has a
specific purpose:

- **Region centers — multimodality.** Centers `μ_{c,k}^(v) ∈ ℝ²` act as the modes of a
  per-class Gaussian mixture [3], which is what makes each class multimodal and
  therefore requires several prototypes rather than one.

- **Random unit direction — irregular placement.** Each center is reached from the
  origin along a direction `u_{c,k}^(v)` drawn uniformly on the unit circle by
  normalizing an isotropic Gaussian vector [4, 5]. Decoupling direction from distance
  scatters the centers radially instead of along a line or grid, avoiding an
  artificially regular layout.

- **Relevance-scaled radius — encoding the ground truth.** The center is placed at
  radius `sep · √(w_v^(c)) · ε_{c,k}^(v)`, so the mean spread in a view is tied to that
  view's class relevance; an additive class shift `(c − ½)·0.25·sep·√(w_v^(c))` pushes
  the two classes apart precisely in the views relevant for the respective class.

- **Log-normal jitter — positive multiplicative noise.** The factors
  `ε_{c,k}^(v) ~ LogNormal(0, 0.35²)` (radius) and `η_{c,k} ~ LogNormal(0, 0.30²)`
  (within-region spread, `σ_{c,k} = s̄ · noise · η_{c,k}`) vary scales
  multiplicatively. The log-normal is the natural choice for a strictly positive scale
  factor with neutral median (= 1), so distances and densities vary irregularly
  without ever becoming negative [6].

- **Dirichlet region sizes — uneven regions.** The per-class point budget
  is distributed over its regions by a Dirichlet draw with concentration `α = 1.4`
  (subject to a minimum of `n_min = 6` observations per region). The Dirichlet is the
  standard distribution over proportions on the simplex [3]; a concentration slightly
  above 1 yields moderately unequal region sizes, since equally large and equally dense
  regions would be unrealistically uniform and too easy to exploit.

- **Rotation, anisotropy, curvature — non-trivial region shape.** Within a region the
  samples are `x_{c,k,i}^(v) = μ_{c,k}^(v) + σ_{c,k} · T_{c,k}^(v) · z_{c,k,i}^(v)` with
  `z_{c,k,i}^(v) ~ N(0, I₂)`, drawn independently across observations, regions, classes,
  and views. The transform `T_{c,k}^(v) = R_{c,k}^(v) · diag(s_{c,k}^(v))` applies a
  random orthogonal matrix `R_{c,k}^(v)` and a moderate axis-dependent scaling, where
  each component of `s_{c,k}^(v)` is drawn from `LogNormal(0, 0.25²)` and clipped to
  `[0.55, 1.80]`, so regions are ellipsoidal rather than isotropic. The second
  coordinate is then bent by `x₂ ← x₂ + β_i · tanh(x₁)` with
  `β_i = 0.08 · σ_{c,k} · ζ_i` and `ζ_i ~ N(0, 1)`, drawn independently per point and
  view, so local class boundaries are not perfectly linear.

- **Normalization.** Each view-wise dissimilarity matrix is scaled to `[0,1]` by its
  global maximum. This scaling is unsupervised and shared across all views, placing the
  three views on a comparable scale and preventing weight preferences that would
  otherwise arise from magnitude differences alone.

### Controls and selection

The generator is controlled by `sep` (separation) and `noise` (within-region spread);
together with the random seed they fix one realization. The only model-side
hyperparameter at this stage is the weight learning rate `η`. They were chosen by a
screening search that, for each candidate, trained the class-wise model in stratified
3-fold CV (`T = 200` iterations) and ranked it by the heuristic score

```
quality = mean_bacc + 0.2 · mean_entropy − 0.2 · mean_dominance
```

retaining only candidates with balanced accuracy ≥ 0.70 and, for both classes,
normalized weight entropy ≥ 0.45 and dominance ≤ 0.80. The normalized entropy is
`H(p) = −(1/log V) · Σ_v p_v log p_v` with `p_v = (a_v^(c))²` and `0 log 0 ≡ 0`. This
favors datasets on which the class-wise model classifies well *and* learns genuinely
mixed, non-degenerate weights. The screening optimizes only this criterion — **not**
the target ordering, which is verified independently in the evaluation. The selected
realization for 15 regions per class is `sep = 7.0`, `noise = 0.8`, seed `0`; its best
screening score was obtained at `η = 0.01`. This screening learning rate is not carried
over to the comparison: the final evaluation tunes `η` separately for each model.

### Evaluation protocol

Each configuration is tuned on its own. For every configuration a grid search runs over
the prototype counts per class `(K₀, K₁) ∈ {7,9,11,13,15,17}²` (full cross product, so
the two classes may receive different counts) and the weight learning rate
`η ∈ {0.01, 0.03, 0.05, 0.08}`, scored by stratified five-fold CV on balanced accuracy
with `T = 150` iterations. Performance is then estimated by five repeats of stratified
five-fold cross-validation (25 out-of-fold fold models in total); the table reports mean
± standard deviation across the five repeats.

---

## Results

Out-of-fold performance on the synthetic dataset (`m = 590`); each configuration uses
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

## License

Apache-2.0.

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
