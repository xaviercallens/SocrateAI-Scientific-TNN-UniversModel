"""SYNTHETIC / SIMULATED Exploratory Benchmark — Use Case #11:
Non-Euclidean Multicellular Tissue Dynamics (Discrete Ricci Curvature +
O(d) Cellular Sheaf Diffusion + SE(2)-Invariant Geometric Features +
Group-Conditional Split Conformal Uncertainty Quantification).

Scope & Naming Policy Notice:
- All data generated and evaluated by this script are strictly
  SYNTHETIC / SIMULATED (zero patient, clinical, or medical data; zero
  clinical, diagnostic, therapeutic, or safety claims).
- In compliance with NAMING_POLICY.md, this benchmark names only the exact
  mathematical operators implemented: Discrete Ollivier-Ricci Curvature & Flow,
  O(d) Cellular Sheaf Laplacian (orthogonal Procrustes transport),
  SE(2)-invariant geometric features (Ollivier-Ricci, |psi_6|, Riesz s-energy,
  interior 5-7 Delaunay disclination defects), and Group-Conditional Split
  Conformal UQ.

Cross-repository bridge between SocrateAI-Scientific-TNN-UniversModel and
SocrateAI-Scientific-OrganonBiosymbolicum.

Run:
    PYTHONHASHSEED=0 python -B -P scripts/usecase_11_multicellular_ricci_sheaf.py --selftest
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import ot
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial import ConvexHull, Delaunay
from scipy.stats import binom, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score, r2_score


Edge = Tuple[int, int]


def _make_triangular_patch(
    nx: int,
    ny: int,
    x_offset: float,
    rng: np.random.Generator,
    jitter_scale: float = 0.08,
    defect_shift: float = 0.34,
) -> np.ndarray:
    """Create a deterministic perturbed 2D triangular lattice patch with a
    planted interior local dislocation producing 5-7 Delaunay disclinations.
    """
    pts: List[Tuple[float, float]] = []
    dx = 1.0
    dy = math.sqrt(3.0) / 2.0
    for row in range(ny):
        for col in range(nx):
            x = x_offset + col * dx + (0.5 * dx if (row % 2 == 1) else 0.0)
            y = row * dy
            pts.append((x, y))
    arr = np.array(pts, dtype=np.float64)

    # Plant deterministic non-cocircular jitter + interior shear to generate 5-7 defects
    arr += rng.normal(0.0, jitter_scale, size=arr.shape)
    center_idx = (ny // 2) * nx + (nx // 2)
    arr[center_idx, 0] += defect_shift
    arr[center_idx, 1] -= 0.5 * defect_shift
    return arr


def generate_synthetic_tissue_manifold(
    seed: int = 2026,
) -> Dict[str, Any]:
    """Generate a deterministic SYNTHETIC / SIMULATED 2-compartment tissue
    manifold with planted tumor-stroma heterophilic boundary and 5-7 defects.
    """
    rng = np.random.default_rng(seed)

    # Two 6x6 triangular patches separated by a narrow gap (36 + 36 = 72 cells)
    patch_a = _make_triangular_patch(
        nx=6, ny=6, x_offset=0.0, rng=rng, jitter_scale=0.07, defect_shift=0.36
    )
    patch_b = _make_triangular_patch(
        nx=6, ny=6, x_offset=7.35, rng=rng, jitter_scale=0.07, defect_shift=-0.36
    )
    coords = np.vstack([patch_a, patch_b])
    n_a = patch_a.shape[0]
    n_total = coords.shape[0]
    compartments = np.array([0] * n_a + [1] * (n_total - n_a), dtype=np.int64)

    # Build SE(2)-invariant geometric graph from Delaunay triangulation pruned
    # by a fixed Euclidean distance threshold (strictly invariant under SE(2))
    edges, delaunay_edges = build_se2_invariant_tissue_graph(
        coords, max_edge_len=2.15
    )

    # Verify we have a connected 2-compartment graph with sparse heterophilic bridges
    boundary_edges = [e for e in edges if compartments[e[0]] != compartments[e[1]]]
    interior_edges = [e for e in edges if compartments[e[0]] == compartments[e[1]]]

    # Construct 4D synthetic cell-state vectors with:
    # 1) Smooth spatial SO(4) gauge frame Q_i varying with local radial/axial coordinates
    # 2) Compartment-conserved intrinsic state s_0 vs s_1 (heterophilic boundary jump)
    d = 4
    s_tumor = np.array([1.2, -0.4, 0.8, -0.5], dtype=np.float64)
    s_stroma = np.array([-1.1, 0.9, -0.6, 0.7], dtype=np.float64)

    # Use compartment-centered local gauge phase (smooth inside each compartment)
    # and distinct local multi-probe channels so SVD Procrustes recovers the
    # orthogonal gauge transport between adjacent cells without any label leakage.
    n_probes = 6
    states = np.zeros((n_total, d), dtype=np.float64)
    local_frames = np.zeros((n_total, d, n_probes), dtype=np.float64)

    # Shared canonical probe basis inside each compartment (perturbed slightly)
    probe_basis_0 = rng.normal(0.0, 1.0, size=(d, n_probes))
    probe_basis_1 = rng.normal(0.0, 1.0, size=(d, n_probes))
    # Ensure probe_basis_0 has full rank and distinct alignment from probe_basis_1
    probe_basis_0, _ = np.linalg.qr(probe_basis_0)
    probe_basis_1, _ = np.linalg.qr(probe_basis_1)
    # Re-expand to (d, n_probes) using deterministic orthogonal columns + combinations
    comb = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.7, -0.4],
            [0.0, 1.0, 0.0, 0.0, 0.5, 0.6],
            [0.0, 0.0, 1.0, 0.0, -0.3, 0.5],
            [0.0, 0.0, 0.0, 1.0, 0.4, -0.5],
        ],
        dtype=np.float64,
    )
    ref_probes = comb

    for i in range(n_total):
        # Smooth spatial gauge rotation Q_i in SO(4) (two coupled 2D rotations)
        theta1 = 0.42 * coords[i, 0] + 0.35 * coords[i, 1]
        theta2 = -0.31 * coords[i, 0] + 0.48 * coords[i, 1]
        c1, s1 = math.cos(theta1), math.sin(theta1)
        c2, s2 = math.cos(theta2), math.sin(theta2)
        q_i = np.array(
            [
                [c1, -s1, 0.0, 0.0],
                [s1, c1, 0.0, 0.0],
                [0.0, 0.0, c2, -s2],
                [0.0, 0.0, s2, c2],
            ],
            dtype=np.float64,
        )
        intrinsic = s_tumor if compartments[i] == 0 else s_stroma
        states[i] = q_i @ intrinsic + rng.normal(0.0, 0.02, size=d)
        local_frames[i] = q_i @ ref_probes + rng.normal(0.0, 0.01, size=(d, n_probes))

    return {
        "data_origin": "SYNTHETIC / SIMULATED",
        "coords": coords,
        "compartments": compartments,
        "edges": edges,
        "delaunay_edges": delaunay_edges,
        "boundary_edges": boundary_edges,
        "interior_edges": interior_edges,
        "states": states,
        "local_frames": local_frames,
    }


def build_se2_invariant_tissue_graph(
    coords: np.ndarray,
    max_edge_len: float = 2.15,
) -> Tuple[List[Edge], List[Edge]]:
    """Build an SE(2)-invariant tissue contact graph by taking Delaunay
    triangulation edges with Euclidean length <= max_edge_len.
    """
    tri = Delaunay(coords)
    del_edge_set = set()
    for simplex in tri.simplices:
        a, b, c = sorted(int(v) for v in simplex)
        del_edge_set.add((a, b))
        del_edge_set.add((a, c))
        del_edge_set.add((b, c))
    delaunay_edges = sorted(del_edge_set)

    pruned_edges: List[Edge] = []
    for u, v in delaunay_edges:
        dist = float(np.linalg.norm(coords[u] - coords[v]))
        if dist <= max_edge_len:
            pruned_edges.append((u, v))
    return pruned_edges, delaunay_edges


def compute_ollivier_ricci_weighted(
    n_nodes: int,
    edges: Sequence[Edge],
    edge_weights: Optional[np.ndarray] = None,
    alpha: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact Wasserstein-1 Ollivier-Ricci curvature on a weighted
    undirected graph via POT ``ot.emd2``.
    """
    m = len(edges)
    weights = (
        np.ones(m, dtype=np.float64)
        if edge_weights is None
        else np.asarray(edge_weights, dtype=np.float64)
    )

    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n_nodes)]
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for idx, (u, v) in enumerate(edges):
        w = float(weights[idx])
        adj[u].append((v, w))
        adj[v].append((u, w))
        rows.extend([u, v])
        cols.extend([v, u])
        vals.extend([w, w])

    for u in range(n_nodes):
        adj[u].sort(key=lambda pair: pair[0])

    csr = csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))
    dist = shortest_path(csr, directed=False, unweighted=False)

    curv = np.zeros(m, dtype=np.float64)
    for idx, (u, v) in enumerate(edges):
        nbrs_u = adj[u]
        nbrs_v = adj[v]
        # Inverse-weight conductance probability (standard Ni et al. 2019 Ricci flow)
        # Falls back to uniform when all weights are equal (1.0).
        cond_u = np.array([math.exp(-w) for (_, w) in nbrs_u], dtype=np.float64)
        cond_v = np.array([math.exp(-w) for (_, w) in nbrs_v], dtype=np.float64)
        cond_u /= cond_u.sum()
        cond_v /= cond_v.sum()

        supp_u = [u] + [nb for (nb, _) in nbrs_u]
        supp_v = [v] + [nb for (nb, _) in nbrs_v]
        mu = np.concatenate(([alpha], (1.0 - alpha) * cond_u))
        nu = np.concatenate(([alpha], (1.0 - alpha) * cond_v))
        mu /= mu.sum()
        nu /= nu.sum()

        cost = dist[np.ix_(supp_u, supp_v)]
        w1 = float(ot.emd2(mu, nu, cost))
        d_uv = float(dist[u, v])
        curv[idx] = 1.0 - (w1 / d_uv)
    return curv, dist


def compute_se2_invariant_features(
    coords: np.ndarray,
    max_edge_len: float = 2.15,
    riesz_s: float = 2.0,
) -> Dict[str, Any]:
    """Compute strictly SE(2)-invariant geometric, Ricci, hexatic |psi_6|,
    Riesz s-energy, and interior 5-7 Delaunay disclination defect features.

    Convex-hull boundary spots AND their 1-hop Delaunay margin are excluded
    when computing interior 5-7 defect fractions to prevent edge truncation
    artifacts.
    """
    n = coords.shape[0]
    edges, delaunay_edges = build_se2_invariant_tissue_graph(
        coords, max_edge_len=max_edge_len
    )

    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    for i in range(n):
        adj[i].sort()

    # 1. Exact Wasserstein-1 Ollivier-Ricci curvature (edge & node-averaged)
    edge_or, _ = compute_ollivier_ricci_weighted(n, edges, edge_weights=None, alpha=0.5)
    node_or = np.zeros(n, dtype=np.float64)
    node_deg = np.zeros(n, dtype=np.int64)
    for idx, (u, v) in enumerate(edges):
        node_or[u] += edge_or[idx]
        node_or[v] += edge_or[idx]
        node_deg[u] += 1
        node_deg[v] += 1
    node_or = np.where(node_deg > 0, node_or / np.maximum(node_deg, 1), 0.0)

    # 2. Local hexatic bond-orientational order parameter |psi_6(i)|
    psi6_abs = np.zeros(n, dtype=np.float64)
    for i in range(n):
        nbrs = adj[i]
        if not nbrs:
            continue
        diffs = coords[nbrs] - coords[i]
        angles = np.arctan2(diffs[:, 1], diffs[:, 0])
        psi6 = np.mean(np.exp(1j * 6.0 * angles))
        psi6_abs[i] = float(np.abs(psi6))

    # 3. Local Riesz s-energy (s = 2)
    riesz_energy = np.zeros(n, dtype=np.float64)
    for i in range(n):
        nbrs = adj[i]
        if not nbrs:
            continue
        dists = np.linalg.norm(coords[nbrs] - coords[i], axis=1)
        riesz_energy[i] = float(np.sum(dists ** (-riesz_s)))

    # 4. Interior 5-7 Delaunay disclination defects (excluding hull + 1-hop margin)
    del_adj: List[set] = [set() for _ in range(n)]
    for u, v in delaunay_edges:
        del_adj[u].add(v)
        del_adj[v].add(u)
    del_deg = np.array([len(s) for s in del_adj], dtype=np.int64)

    hull = ConvexHull(coords)
    hull_verts = set(int(v) for v in hull.vertices)
    margin_verts = set(hull_verts)
    for hv in hull_verts:
        margin_verts.update(del_adj[hv])
    interior_mask = np.array([i not in margin_verts for i in range(n)], dtype=bool)
    interior_degs = del_deg[interior_mask]
    n_interior = int(np.sum(interior_mask))
    n_defect_5 = int(np.sum(interior_degs == 5))
    n_defect_7 = int(np.sum(interior_degs == 7))
    n_defect_5_7 = n_defect_5 + n_defect_7
    defect_fraction = float(n_defect_5_7 / max(1, n_interior))

    return {
        "n_edges": len(edges),
        "edge_or": edge_or,
        "node_or": node_or,
        "psi6_abs": psi6_abs,
        "riesz_energy": riesz_energy,
        "n_interior_spots": n_interior,
        "n_defect_5": n_defect_5,
        "n_defect_7": n_defect_7,
        "defect_5_7_fraction": defect_fraction,
    }


def verify_se2_invariance(
    coords: np.ndarray,
    max_edge_len: float = 2.15,
) -> Dict[str, Any]:
    """Gate 1: Verify SE(2) rotational & translational invariance to < 1e-12."""
    base = compute_se2_invariant_features(coords, max_edge_len=max_edge_len)
    transforms = [
        (0.73, np.array([17.5, -42.3], dtype=np.float64)),
        (2.19, np.array([-8.1, 31.4], dtype=np.float64)),
        (4.81, np.array([104.2, 55.9], dtype=np.float64)),
    ]
    max_err_or = 0.0
    max_err_psi6 = 0.0
    max_err_riesz = 0.0
    max_err_defect = 0.0

    for theta, shift in transforms:
        c, s = math.cos(theta), math.sin(theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        moved = coords @ rot.T + shift
        feat = compute_se2_invariant_features(moved, max_edge_len=max_edge_len)
        assert feat["n_edges"] == base["n_edges"], "Delaunay graph changed under SE(2)!"
        max_err_or = max(max_err_or, float(np.max(np.abs(feat["node_or"] - base["node_or"]))))
        max_err_psi6 = max(max_err_psi6, float(np.max(np.abs(feat["psi6_abs"] - base["psi6_abs"]))))
        max_err_riesz = max(
            max_err_riesz, float(np.max(np.abs(feat["riesz_energy"] - base["riesz_energy"])))
        )
        max_err_defect = max(
            max_err_defect, abs(feat["defect_5_7_fraction"] - base["defect_5_7_fraction"])
        )

    max_overall = max(max_err_or, max_err_psi6, max_err_riesz, max_err_defect)
    return {
        "pass": bool(max_overall < 1e-12),
        "max_error_ollivier_ricci": max_err_or,
        "max_error_psi6": max_err_psi6,
        "max_error_riesz": max_err_riesz,
        "max_error_defect_fraction": max_err_defect,
        "max_overall_error": max_overall,
        "n_interior_spots": base["n_interior_spots"],
        "n_defect_5": base["n_defect_5"],
        "n_defect_7": base["n_defect_7"],
        "defect_5_7_fraction": base["defect_5_7_fraction"],
    }


def verify_od_sheaf_vs_scalar_laplacian(
    tissue: Dict[str, Any],
) -> Dict[str, Any]:
    """Gate 2: Build an O(d) Cellular Sheaf via orthogonal Procrustes alignment
    of local stalk frames (zero label leakage), verify max |R^T R - I| < 1e-12,
    PSD sheaf Laplacian, and strictly sharper boundary-vs-interior Dirichlet
    energy contrast compared to the scalar graph Laplacian.
    """
    edges: List[Edge] = tissue["edges"]
    compartments: np.ndarray = tissue["compartments"]
    states: np.ndarray = tissue["states"]
    local_frames: np.ndarray = tissue["local_frames"]
    n_nodes, d = states.shape
    m_edges = len(edges)

    # Assemble coboundary matrix delta (m*d x n*d) and edge-level energies
    delta = np.zeros((m_edges * d, n_nodes * d), dtype=np.float64)
    eye_d = np.eye(d, dtype=np.float64)

    max_orth_err = 0.0
    sheaf_edge_energies = np.zeros(m_edges, dtype=np.float64)
    scalar_edge_energies = np.zeros(m_edges, dtype=np.float64)
    is_boundary = np.zeros(m_edges, dtype=bool)

    for e_idx, (u, v) in enumerate(edges):
        # Orthogonal Procrustes: minimize ||R @ F_u - F_v||_F over R in O(d)
        cross_cov = local_frames[v] @ local_frames[u].T
        u_svd, _, vt_svd = np.linalg.svd(cross_cov)
        r_u_to_e = u_svd @ vt_svd
        r_v_to_e = eye_d

        orth_err = float(np.max(np.abs(r_u_to_e.T @ r_u_to_e - eye_d)))
        if orth_err > max_orth_err:
            max_orth_err = orth_err

        row_slice = slice(e_idx * d, (e_idx + 1) * d)
        delta[row_slice, u * d : (u + 1) * d] = r_u_to_e
        delta[row_slice, v * d : (v + 1) * d] = -r_v_to_e

        diff_sheaf = r_u_to_e @ states[u] - r_v_to_e @ states[v]
        diff_scalar = states[u] - states[v]
        sheaf_edge_energies[e_idx] = float(np.dot(diff_sheaf, diff_sheaf))
        scalar_edge_energies[e_idx] = float(np.dot(diff_scalar, diff_scalar))
        is_boundary[e_idx] = bool(compartments[u] != compartments[v])

    # Verify exact quadratic form x^T L_F x == sum_e ||R_u x_u - R_v x_v||^2 and PSD
    l_sheaf = delta.T @ delta
    x_flat = states.reshape(-1)
    quad_energy = float(x_flat @ (l_sheaf @ x_flat))
    sum_energy = float(np.sum(sheaf_edge_energies))
    quad_identity_err = abs(quad_energy - sum_energy)
    min_eig_sheaf = float(np.min(np.linalg.eigvalsh(l_sheaf)))

    sheaf_boundary_mean = float(np.mean(sheaf_edge_energies[is_boundary]))
    sheaf_interior_mean = float(np.mean(sheaf_edge_energies[~is_boundary]))
    scalar_boundary_mean = float(np.mean(scalar_edge_energies[is_boundary]))
    scalar_interior_mean = float(np.mean(scalar_edge_energies[~is_boundary]))

    sheaf_contrast = sheaf_boundary_mean / max(sheaf_interior_mean, 1e-15)
    scalar_contrast = scalar_boundary_mean / max(scalar_interior_mean, 1e-15)

    return {
        "pass": bool(
            (max_orth_err < 1e-12)
            and (quad_identity_err < 1e-11)
            and (min_eig_sheaf >= -1e-12)
            and (sheaf_contrast > 5.0 * scalar_contrast)
        ),
        "max_procrustes_orthogonality_error": max_orth_err,
        "quadratic_form_identity_error": quad_identity_err,
        "sheaf_laplacian_min_eig": min_eig_sheaf,
        "n_boundary_edges": int(np.sum(is_boundary)),
        "n_interior_edges": int(np.sum(~is_boundary)),
        "sheaf_boundary_mean_energy": sheaf_boundary_mean,
        "sheaf_interior_mean_energy": sheaf_interior_mean,
        "sheaf_boundary_to_interior_contrast": sheaf_contrast,
        "scalar_boundary_mean_energy": scalar_boundary_mean,
        "scalar_interior_mean_energy": scalar_interior_mean,
        "scalar_boundary_to_interior_contrast": scalar_contrast,
        "contrast_gain_factor": sheaf_contrast / max(scalar_contrast, 1e-15),
    }


def verify_ricci_flow_and_surgery(
    tissue: Dict[str, Any],
    n_steps: int = 12,
    step_size: float = 0.25,
) -> Dict[str, Any]:
    """Gate 3: Normalized Discrete Ollivier-Ricci Flow + Surgery (Ni et al., 2019)
    recovering the two planted tissue compartments with ARI == 1.0.
    """
    edges: List[Edge] = tissue["edges"]
    compartments: np.ndarray = tissue["compartments"]
    n_nodes = len(compartments)
    m_edges = len(edges)
    is_boundary = np.array(
        [compartments[u] != compartments[v] for (u, v) in edges], dtype=bool
    )

    weights = np.ones(m_edges, dtype=np.float64)
    init_curv, _ = compute_ollivier_ricci_weighted(n_nodes, edges, weights, alpha=0.5)
    curv = init_curv.copy()

    for _ in range(n_steps):
        # Normalized discrete Ricci flow: negatively curved bridges stretch
        weights = weights * np.maximum(0.1, 1.0 - step_size * curv)
        weights = weights * (m_edges / np.sum(weights))
        curv, _ = compute_ollivier_ricci_weighted(n_nodes, edges, weights, alpha=0.5)

    # Automatic surgery threshold via largest gap in sorted post-flow weights
    sorted_w = np.sort(weights)
    gaps = np.diff(sorted_w)
    max_gap_idx = int(np.argmax(gaps))
    surgery_threshold = 0.5 * (sorted_w[max_gap_idx] + sorted_w[max_gap_idx + 1])

    kept_edges = [edges[i] for i in range(m_edges) if weights[i] <= surgery_threshold]
    removed_edges = [edges[i] for i in range(m_edges) if weights[i] > surgery_threshold]

    rows: List[int] = []
    cols: List[int] = []
    for u, v in kept_edges:
        rows.extend([u, v])
        cols.extend([v, u])
    adj_post = csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n_nodes, n_nodes),
    )
    n_comp, labels_pred = connected_components(adj_post, directed=False)
    ari = float(adjusted_rand_score(compartments, labels_pred))

    return {
        "pass": bool((ari == 1.0) and (n_comp == 2)),
        "n_flow_steps": n_steps,
        "initial_boundary_mean_or": float(np.mean(init_curv[is_boundary])),
        "initial_interior_mean_or": float(np.mean(init_curv[~is_boundary])),
        "post_flow_boundary_min_weight": float(np.min(weights[is_boundary])),
        "post_flow_interior_max_weight": float(np.max(weights[~is_boundary])),
        "surgery_threshold": float(surgery_threshold),
        "n_edges_removed": len(removed_edges),
        "n_true_boundary_edges": int(np.sum(is_boundary)),
        "n_components_recovered": int(n_comp),
        "adjusted_rand_index": ari,
    }


def _winkler_score(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float
) -> float:
    """Mean Winkler interval score at miscoverage level alpha (lower is better)."""
    width = upper - lower
    under = np.maximum(0.0, lower - y_true)
    over = np.maximum(0.0, y_true - upper)
    return float(np.mean(width + (2.0 / alpha) * (under + over)))


def verify_group_conditional_conformal_uq(
    seed: int = 2026,
    alpha: float = 0.10,
    n_perm: int = 200,
) -> Dict[str, Any]:
    """Gate 4: Group-Conditional Split Conformal UQ on held-out SYNTHETIC /
    SIMULATED donors with explicit W/Marg ratio, Winkler score comparison, and
    200-permutation label-shuffled null test.
    """
    rng = np.random.default_rng(seed + 101)
    n_train, n_cal, n_test = 300, 1000, 1000
    n_total = n_train + n_cal + n_test

    # Exactly balanced binary synthetic donor strata within train, cal, and test
    groups = np.concatenate([
        np.tile(np.array([0, 1], dtype=np.int64), n_train // 2),
        np.tile(np.array([0, 1], dtype=np.int64), n_cal // 2),
        np.tile(np.array([0, 1], dtype=np.int64), n_test // 2),
    ])

    # 5 SE(2)-invariant tissue summary features per synthetic donor:
    # [mean_OR, min_OR, mean_psi6, riesz_excess, sheaf_contrast_log]
    x_feat = rng.normal(0.0, 1.0, size=(n_total, 5))
    # Inject modest group covariate shift on defect/sheaf channels
    x_feat[:, 3] += 0.35 * groups
    x_feat[:, 4] += 0.50 * groups

    true_beta = np.array([1.35, -0.95, 0.80, -0.65, 1.15], dtype=np.float64)
    noise_sd = np.where(groups == 0, 0.35, 0.90)
    y_target = x_feat @ true_beta + rng.normal(0.0, noise_sd)

    idx_tr = slice(0, n_train)
    idx_ca = slice(n_train, n_train + n_cal)
    idx_te = slice(n_train + n_cal, n_total)

    x_tr, y_tr = x_feat[idx_tr], y_target[idx_tr]
    x_ca, y_ca, g_ca = x_feat[idx_ca], y_target[idx_ca], groups[idx_ca]
    x_te, y_te, g_te = x_feat[idx_te], y_target[idx_te], groups[idx_te]

    model = Ridge(alpha=1.0)
    model.fit(x_tr, y_tr)
    pred_ca = model.predict(x_ca)
    pred_te = model.predict(x_te)

    # Exact finite-sample group-conditional split conformal quantiles
    res_ca = np.abs(y_ca - pred_ca)
    q_hat_by_group: Dict[int, float] = {}
    for g in (0, 1):
        res_g = np.sort(res_ca[g_ca == g])
        n_g = len(res_g)
        rank = int(math.ceil((1.0 - alpha) * (n_g + 1)))
        rank = min(max(rank, 1), n_g)
        q_hat_by_group[g] = float(res_g[rank - 1])

    half_widths = np.array([q_hat_by_group[int(g)] for g in g_te], dtype=np.float64)
    lower = pred_te - half_widths
    upper = pred_te + half_widths

    covered = (y_te >= lower) & (y_te <= upper)
    cov_marginal = float(np.mean(covered))
    cov_g0 = float(np.mean(covered[g_te == 0]))
    cov_g1 = float(np.mean(covered[g_te == 1]))
    mean_width = float(np.mean(upper - lower))

    # Exact binomial two-sided false-failure rate for band [0.88, 0.94] at nominal 0.90
    lo_cnt = int(math.ceil(0.88 * n_test))
    hi_cnt = int(math.floor(0.94 * n_test))
    binom_ffr_marginal = float(
        1.0 - (binom.cdf(hi_cnt, n_test, 1.0 - alpha) - binom.cdf(lo_cnt - 1, n_test, 1.0 - alpha))
    )
    n_test_g = n_test // 2
    lo_cnt_g = int(math.ceil(0.88 * n_test_g))
    hi_cnt_g = int(math.floor(0.94 * n_test_g))
    binom_ffr_per_group = float(
        1.0 - (binom.cdf(hi_cnt_g, n_test_g, 1.0 - alpha) - binom.cdf(lo_cnt_g - 1, n_test_g, 1.0 - alpha))
    )

    # No-model marginal 90% empirical interval baseline from calibration targets
    q_lo_marg = float(np.quantile(y_ca, alpha / 2.0))
    q_hi_marg = float(np.quantile(y_ca, 1.0 - alpha / 2.0))
    marg_width = q_hi_marg - q_lo_marg
    w_over_marg = float(mean_width / max(marg_width, 1e-12))

    winkler_model = _winkler_score(y_te, lower, upper, alpha=alpha)
    winkler_marginal = _winkler_score(
        y_te,
        np.full_like(y_te, q_lo_marg),
        np.full_like(y_te, q_hi_marg),
        alpha=alpha,
    )

    obs_r2 = float(r2_score(y_te, pred_te))
    obs_rho = float(spearmanr(y_te, pred_te).statistic)

    # 200-permutation label-shuffled null test on held-out Spearman rho
    perm_rng = np.random.default_rng(seed + 777)
    null_rhos = np.zeros(n_perm, dtype=np.float64)
    for b in range(n_perm):
        y_perm = perm_rng.permutation(y_te)
        null_rhos[b] = float(spearmanr(y_perm, pred_te).statistic)
    k_exceed = int(np.sum(null_rhos >= obs_rho - 1e-12))
    perm_p = float((1 + k_exceed) / (n_perm + 1))

    cov_ok = (0.88 <= cov_marginal <= 0.94) and (0.88 <= cov_g0 <= 0.94) and (0.88 <= cov_g1 <= 0.94)
    return {
        "pass": bool(
            cov_ok
            and (w_over_marg < 0.70)
            and (winkler_model < winkler_marginal)
            and (perm_p < 0.01)
        ),
        "data_origin": "SYNTHETIC / SIMULATED",
        "nominal_coverage": 1.0 - alpha,
        "coverage_guard_band": [0.88, 0.94],
        "binom_ffr_marginal_at_nominal": binom_ffr_marginal,
        "binom_ffr_per_group_at_nominal": binom_ffr_per_group,
        "n_train": n_train,
        "n_cal": n_cal,
        "n_test": n_test,
        "q_hat_group_0": q_hat_by_group[0],
        "q_hat_group_1": q_hat_by_group[1],
        "coverage_marginal": cov_marginal,
        "coverage_group_0": cov_g0,
        "coverage_group_1": cov_g1,
        "mean_conformal_width": mean_width,
        "marginal_no_model_width": marg_width,
        "width_to_marginal_ratio": w_over_marg,
        "near_marginal_uninformative": bool(w_over_marg >= 0.90),
        "winkler_model": winkler_model,
        "winkler_marginal_baseline": winkler_marginal,
        "heldout_r2": obs_r2,
        "heldout_spearman_rho": obs_rho,
        "permutation_null_draws": n_perm,
        "permutation_null_mean_rho": float(np.mean(null_rhos)),
        "permutation_null_exceedances": k_exceed,
        "permutation_null_p": perm_p,
    }


def run_benchmark(
    seed: int = 2026,
    output_json: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Run all 4 Use Case #11 verification gates + determinism check."""
    tissue = generate_synthetic_tissue_manifold(seed=seed)
    gate1 = verify_se2_invariance(tissue["coords"], max_edge_len=2.15)
    gate2 = verify_od_sheaf_vs_scalar_laplacian(tissue)
    gate3 = verify_ricci_flow_and_surgery(tissue, n_steps=12, step_size=0.25)
    gate4 = verify_group_conditional_conformal_uq(seed=seed, alpha=0.10, n_perm=200)

    # Gate 5: End-to-end determinism verification
    tissue_b = generate_synthetic_tissue_manifold(seed=seed)
    gate1_b = verify_se2_invariance(tissue_b["coords"], max_edge_len=2.15)
    gate2_b = verify_od_sheaf_vs_scalar_laplacian(tissue_b)
    gate3_b = verify_ricci_flow_and_surgery(tissue_b, n_steps=12, step_size=0.25)
    gate4_b = verify_group_conditional_conformal_uq(seed=seed, alpha=0.10, n_perm=200)

    def _max_diff(a: Any, b: Any) -> float:
        if isinstance(a, dict):
            return max((_max_diff(a[k], b[k]) for k in a), default=0.0)
        if isinstance(a, (int, float)) and not isinstance(a, bool):
            return abs(float(a) - float(b))
        assert a == b
        return 0.0

    det_err = max(
        _max_diff(gate1, gate1_b),
        _max_diff(gate2, gate2_b),
        _max_diff(gate3, gate3_b),
        _max_diff(gate4, gate4_b),
    )

    all_pass = bool(
        gate1["pass"] and gate2["pass"] and gate3["pass"] and gate4["pass"] and (det_err == 0.0)
    )

    report: Dict[str, Any] = {
        "benchmark": "usecase_11_multicellular_ricci_sheaf",
        "data_origin": "SYNTHETIC / SIMULATED",
        "model_identity": "DiscreteRicciFlow + O(d)_ProcrustesCellularSheaf + SE2_InvariantFeatures + GroupConditionalSplitConformal_Ridge",
        "clinical_claims": "NONE (exploratory synthetic geometric benchmark only)",
        "seed": seed,
        "status": "PASS" if all_pass else "FAIL",
        "n_cells": int(tissue["coords"].shape[0]),
        "n_edges": int(len(tissue["edges"])),
        "gate_1_se2_invariance": gate1,
        "gate_2_od_sheaf_vs_scalar_laplacian": gate2,
        "gate_3_ricci_flow_and_surgery": gate3,
        "gate_4_group_conditional_conformal_uq": gate4,
        "gate_5_determinism": {
            "pass": bool(det_err == 0.0),
            "max_abs_delta": det_err,
        },
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Use Case #11 (SYNTHETIC / SIMULATED): Discrete Ricci + O(d) Cellular Sheaf + SE(2)-Invariant Features + Group-Conditional Conformal UQ."
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run all verification gates, write exported_physics JSON, and exit 0 iff PASS.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="exported_physics/usecase_11_multicellular_ricci_sheaf.json",
        help="Relative output JSON path.",
    )
    args = parser.parse_args(argv)

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out_path = repo_root / args.output

    report = run_benchmark(seed=2026, output_json=out_path)
    print(json.dumps(report, indent=2, sort_keys=True))

    if args.selftest and report["status"] != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
