# Use Case #11 Specification — Non-Euclidean Multicellular Tissue Dynamics (`SYNTHETIC / SIMULATED`)

- **Script:** `scripts/usecase_11_multicellular_ricci_sheaf.py`
- **Exported Summary:** `exported_physics/usecase_11_multicellular_ricci_sheaf.json`
- **Data Origin:** `SYNTHETIC / SIMULATED` (strictly exploratory computational benchmark; zero patient/clinical data and zero medical, diagnostic, therapeutic, or safety claims)
- **Model Identity (per `NAMING_POLICY.md`):** `DiscreteRicciFlow + O(d)_ProcrustesCellularSheaf + SE2_InvariantFeatures + GroupConditionalSplitConformal_Ridge`
- **Cross-Repository Bridge:** Connects `SocrateAI-Scientific-TNN-UniversModel` (equivariant geometric & non-Euclidean operators) with `SocrateAI-Scientific-OrganonBiosymbolicum` (multiscale spatial-tissue curvature, sheaf diffusion, and conformal UQ).

---

## 1. Scope & Naming Policy Compliance (`NAMING_POLICY.md`)

In accordance with `NAMING_POLICY.md`:
1. This benchmark **does not** use shorthand brand labels (`Topological TNN`, `Poly-Algebraic`, or unexpanded `TNN`) to describe the model under test. Every component is named strictly for the mathematical operator executed in code.
2. Topological terminology is restricted strictly to verified combinatorial/topological quantities computed directly on the 2D Delaunay triangulation (interior 5–7 coordination disclination defects after removing the convex hull and its 1-hop Delaunay margin).
3. All coordinates, cellular state vectors, and multi-donor cohort tables are deterministically generated (`SYNTHETIC / SIMULATED`, `seed = 2026`, `PYTHONHASHSEED=0`).

---

## 2. Benchmark Architecture & 5 Verification Gates

### Synthetic Tissue Manifold
A deterministic 72-cell 2D point cloud composed of two 6x6 perturbed triangular lattice patches (`compartment 0`, `compartment 1`) with planted interior shear creating 5–7 Delaunay disclination defects (`3` pentagons, `1` heptagon across `23` strictly interior spots after convex-hull + 1-hop margin exclusion). The contact graph retains Delaunay edges of length `<= 2.15` (`188` edges total: `185` intra-compartment interior edges and `3` sparse heterophilic boundary bridges). Each cell carries a 4D synthetic state vector subjected to a smooth spatial $SO(4)$ gauge rotation plus a compartment-specific intrinsic phenotype jump across the boundary.

### Gate 1 — Exact $\text{SE}(2)$ Rotational & Translational Invariance (`< 1e-12`)
Applies three rigid motions $p \mapsto R(\theta) p + t$ ($\theta \in \{0.73, 2.19, 4.81\}\text{ rad}$) and recomputes all geometric features from scratch:
- Exact Wasserstein-1 Ollivier-Ricci curvature (`ot.emd2`): max error `0.0`
- Local hexatic bond-orientational order $|\psi_6(i)|$: max error `2.53e-14`
- Local Riesz $s$-energy ($s = 2$): max error `5.15e-14`
- Interior 5–7 Delaunay disclination defect fraction: max error `0.0` (`0.1739`)
- Overall $\text{SE}(2)$ invariance violation: **`5.15e-14 < 1e-12`** (`PASS`).

### Gate 2 — $O(d)$ Cellular Sheaf Diffusion vs Scalar Graph Laplacian
Constructs edge transport maps $R_{u \to e} \in O(4)$ purely from local multi-probe frames via orthogonal Procrustes SVD (`U @ Vt`, zero label leakage):
- Procrustes orthogonality: `max |R^T R - I| = 2.78e-15 < 1e-12`
- Exact quadratic form identity $|x^\top L_{\mathcal{F}} x - \sum_e \|R_{u\to e} x_u - R_{v\to e} x_v\|^2| = 7.11\times 10^{-15}$, PSD (`min_eig = 2.85e-8 >= 0`)
- Boundary-to-interior Dirichlet energy contrast:
  - **$O(d)$ Cellular Sheaf:** `2595.84` (`boundary = 10.43`, `interior = 0.0040`)
  - **Scalar Graph Laplacian:** `19.54` (`boundary = 9.69`, `interior = 0.4959`)
  - **Contrast gain:** **`132.84x`** sharper heterophilic boundary resolution (`PASS`).

### Gate 3 — Normalized Discrete Ollivier-Ricci Flow + Surgery (Ni et al., 2019)
Runs 12 normalized Ollivier-Ricci flow steps ($\eta = 0.25$) followed by automatic largest-gap weight surgery:
- Initial Ollivier-Ricci curvature: boundary mean `-0.3238` vs interior mean `+0.0602`
- Post-flow edge weights: boundary min `2.3897` vs interior max `1.6643` (surgery threshold `2.0270`)
- Removed edges: `3 / 3` exact boundary bridges; recovered components: `2`
- **Adjusted Rand Index:** **`ARI = 1.0`** (`PASS`).

### Gate 4 — Group-Conditional Split Conformal UQ (`SYNTHETIC / SIMULATED` Donors)
Evaluates regularized Ridge regression with group-conditional finite-sample split conformal calibration (`1 - alpha = 0.90`, `n_train = 300`, `n_cal = 1000`, `n_test = 1000`, balanced 500/group across heteroscedastic strata):
- Empirical coverage (guard band `[0.88, 0.94]`, exact binomial false-failure rate at nominal `0.90`: `0.0173` marginal, `0.0624` per group):
  - Marginal: **`0.918`**, Group 0: **`0.910`**, Group 1: **`0.926`**
- Conformal width efficiency & Winkler score:
  - **`W/Marg = 0.2732`** (`mean_width = 2.1285` vs no-model 90% marginal band `7.7901`; `near_marginal_uninformative = false`)
  - Winkler score **`2.4989`** vs no-model marginal baseline `9.3036` (at `W/Marg = 0.2732`)
- Held-out prediction & 200-permutation label-shuffled null:
  - Held-out $R^2 = 0.9114$, Spearman $\rho = 0.9520$
  - 200-permutation null mean $\rho = 0.0016$, `0 / 200` exceedances, exact **`p = 1/201 = 0.004975`** (`PASS`).

### Gate 5 — End-to-End Determinism
Two full independent runs under `PYTHONHASHSEED=0` produce `max |delta| == 0.0` across all 4 gates (`PASS`).

---

## 3. Reproduction

```bash
PYTHONHASHSEED=0 python -B -P scripts/usecase_11_multicellular_ricci_sheaf.py --selftest
```

---

## 4. References

- Ollivier, Y. (2009). Ricci curvature of Markov chains on metric spaces. *Journal of Functional Analysis*, 256(3), 810–864.
- Ni, C.-C., Lin, Y.-Y., Luo, F., & Gao, J. (2019). Community detection on networks with Ricci flow. *Scientific Reports*, 9, 9984.
- Hansen, J., & Gebhart, T. (2020). Sheaf neural networks. *NeurIPS 2020 Workshop on Topological Data Analysis and Beyond*.
- Bodnar, C., Di Giovanni, F., Chamberlain, B. P., Lio, P., & Bronstein, M. M. (2022). Neural sheaf diffusion: A topological perspective on heterophily and oversmoothing in GNNs. *NeurIPS 2022*.
- Romano, Y., Barber, R. F., Sabatti, C., & Candes, E. (2020). With malice toward none: Assessing uncertainty via equalized coverage. *Harvard Data Science Review*, 2(2).
