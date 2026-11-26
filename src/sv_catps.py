"""
Decomposition Step II: Spatially Varying Curvature-Adaptive Tensioned Thin-Plate Spline (SV-CATPS)
Reference starter implementation accompanying:
  "Physics-Guided Three-Component UAV-LiDAR Decomposition for Large-Scale 3D
   Degradation Diagnosis of the Ming Great Wall" (IEEE TGRS Submission)

Recovers pre-construction natural terrain z_nat(x) beneath excised linear heritage walls
via coherent local rim-flare peeling and harmonic tension diffusion (Delta lambda = 0),
guaranteeing strict discrete symmetric positive definiteness and unique global solution (Prop. 1).
"""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve


def _solve_harmonic_tension(mask_ext, lam_boundary, lam_min=0.01):
    """Solve discrete Laplace equation Delta lambda = 0 inside mask_ext with Dirichlet boundary."""
    H, W = mask_ext.shape
    idx_map = np.full((H, W), -1, dtype=np.int32)
    ys, xs = np.where(mask_ext)
    n = len(ys)
    if n == 0:
        return np.full((H, W), lam_min, dtype=np.float64)
    idx_map[ys, xs] = np.arange(n, dtype=np.int32)

    rows, cols, vals = [], [], []
    rhs = np.zeros(n, dtype=np.float64)
    for k in range(n):
        r, c = int(ys[k]), int(xs[k])
        deg = 0.0
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W:
                deg += 1.0
                nk = idx_map[nr, nc]
                if nk >= 0:
                    rows.append(k); cols.append(nk); vals.append(-1.0)
                else:
                    rhs[k] += float(lam_boundary[nr, nc])
        rows.append(k); cols.append(k); vals.append(deg)

    A_h = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    sol = np.clip(spsolve(A_h, rhs), lam_min, 10.0)
    lam_field = lam_boundary.copy()
    lam_field[ys, xs] = sol
    return lam_field


def solve_sv_catps(
    z_tru,
    wall_mask,
    lam_min=0.01,
    lam_max=0.45,
    rim_radius_px=4.5,
    k_med_thr=0.13,
    rho_pos_thr=0.62,
    min_flare_span=8,
):
    """
    Execute Step II (SV-CATPS) to reconstruct natural terrain z_nat(x) and wall relief h_wall(x).

    Returns
    -------
    z_nat     : reconstructed pre-construction natural terrain (float32)
    h_wall    : purified wall structural relief z_tru - z_nat (float32)
    lam_field : harmonically diffused spatially varying tension field lambda(x) (float32)
    """
    H, W = z_tru.shape
    z_obs = np.nan_to_num(z_tru.astype(np.float64), nan=float(np.nanmedian(z_tru)))
    omega = wall_mask.astype(bool).copy()
    omega[:2, :] = False; omega[-2:, :] = False; omega[:, :2] = False; omega[:, -2:] = False

    # 1. Concentric outward rings Gamma_1, Gamma_2, Gamma_3 around Omega
    d1 = ndimage.binary_dilation(omega, iterations=1) & (~omega)
    d2 = ndimage.binary_dilation(omega, iterations=2) & (~omega) & (~d1)
    d3 = ndimage.binary_dilation(omega, iterations=3) & (~omega) & (~d1) & (~d2)

    def _nearest_ring_val(ring_mask):
        if not ring_mask.any():
            return z_obs.copy()
        _, ind = ndimage.distance_transform_edt(~ring_mask, return_indices=True)
        return z_obs[ind[0], ind[1]]

    z1, z2, z3 = _nearest_ring_val(d1), _nearest_ring_val(d2), _nearest_ring_val(d3)
    kappa_rim = (z1 - z2) - (z2 - z3)

    # 2. Coherent along-rim flare detection within window W_r(s)
    ry, rx = np.where(d1)
    flare_rim = np.zeros((H, W), dtype=bool)
    lam_b = np.full((H, W), lam_min, dtype=np.float64)
    if len(ry) > 0:
        r2_thr = rim_radius_px ** 2
        k_vals = kappa_rim[ry, rx]
        k_meds = np.zeros(len(ry), dtype=np.float64)
        rho_pos = np.zeros(len(ry), dtype=np.float64)
        for i in range(len(ry)):
            dist2 = (ry - ry[i]) ** 2 + (rx - rx[i]) ** 2
            nb = dist2 <= r2_thr
            kv = k_vals[nb]
            k_meds[i] = float(np.median(kv))
            rho_pos[i] = float(np.mean(kv > 0.08))
        raw_flare = np.zeros((H, W), dtype=bool)
        is_fl = (k_meds > k_med_thr) & (rho_pos > rho_pos_thr)
        raw_flare[ry[is_fl], rx[is_fl]] = True
        lbl, n_cc = ndimage.label(raw_flare, structure=np.ones((3, 3), dtype=int))
        for cid in range(1, n_cc + 1):
            cc = (lbl == cid)
            if cc.sum() >= min_flare_span:
                flare_rim |= cc
        # Selective flared-rim peeling + boundary tension assignment Eq. (8)
        for i in range(len(ry)):
            if flare_rim[ry[i], rx[i]]:
                lam_b[ry[i], rx[i]] = min(lam_max, lam_min + 1.4 * max(k_meds[i] - 0.10, 0.0))

    omega_ext = omega | flare_rim
    # Propagate boundary tension onto immediate outer boundary of omega_ext
    b_ext = ndimage.binary_dilation(omega_ext, iterations=1) & (~omega_ext)
    if flare_rim.any():
        _, ind_f = ndimage.distance_transform_edt(~flare_rim, return_indices=True)
        near_f = ndimage.binary_dilation(flare_rim, iterations=1) & b_ext
        lam_b[near_f] = lam_b[ind_f[0][near_f], ind_f[1][near_f]]

    # 3. Harmonic tension diffusion Delta lambda = 0 (discrete maximum principle -> lambda >= lam_min > 0)
    lam_field = _solve_harmonic_tension(omega_ext, lam_b, lam_min=lam_min)

    # 4. Assemble strictly SPD Euler-Lagrange system (L^T L + K(lambda)) z_ext = b (Prop. 1)
    idx_map = np.full((H, W), -1, dtype=np.int32)
    ys, xs = np.where(omega_ext)
    n_u = len(ys)
    if n_u == 0:
        return z_obs.astype(np.float32), np.zeros_like(z_tru, dtype=np.float32), lam_field.astype(np.float32)
    idx_map[ys, xs] = np.arange(n_u, dtype=np.int32)

    # Biharmonic term: sum over all interior stencil centers p in dilated omega_ext of (Delta z(p))^2
    active_lap = ndimage.binary_dilation(omega_ext, iterations=1)
    active_lap[0, :] = False; active_lap[-1, :] = False; active_lap[:, 0] = False; active_lap[:, -1] = False
    ly, lx = np.where(active_lap)
    n_l = len(ly)
    L_rows, L_cols, L_vals = [], [], []
    b_lap = np.zeros(n_l, dtype=np.float64)
    for row_i in range(n_l):
        r, c = int(ly[row_i]), int(lx[row_i])
        stencil = [(r, c, -4.0), (r - 1, c, 1.0), (r + 1, c, 1.0), (r, c - 1, 1.0), (r, c + 1, 1.0)]
        for sr, sc, w_s in stencil:
            uk = idx_map[sr, sc]
            if uk >= 0:
                L_rows.append(row_i); L_cols.append(uk); L_vals.append(w_s)
            else:
                b_lap[row_i] -= w_s * z_obs[sr, sc]
    L_mat = sparse.csr_matrix((L_vals, (L_rows, L_cols)), shape=(n_l, n_u))

    # Spatially weighted Dirichlet stiffness K(lambda) with symmetric edge weights w_ij = 0.5*(lam_i + lam_j)
    K_rows, K_cols, K_vals = [], [], []
    rhs_k = np.zeros(n_u, dtype=np.float64)
    for k in range(n_u):
        r, c = int(ys[k]), int(xs[k])
        diag = 0.0
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W:
                wij = 0.5 * (lam_field[r, c] + lam_field[nr, nc])
                diag += wij
                nk = idx_map[nr, nc]
                if nk >= 0:
                    K_rows.append(k); K_cols.append(nk); K_vals.append(-wij)
                else:
                    rhs_k[k] += wij * z_obs[nr, nc]
        K_rows.append(k); K_cols.append(k); K_vals.append(diag)
    K_mat = sparse.csr_matrix((K_vals, (K_rows, K_cols)), shape=(n_u, n_u))

    A_spd = (L_mat.T @ L_mat + K_mat).tocsr()
    rhs_tot = L_mat.T @ b_lap + rhs_k
    z_sol = spsolve(A_spd, rhs_tot)

    z_nat = z_obs.copy()
    z_nat[ys, xs] = z_sol
    h_wall = np.clip(z_obs - z_nat, 0.0, 20.0)
    return z_nat.astype(np.float32), h_wall.astype(np.float32), lam_field.astype(np.float32)
