"""
Decomposition Step I: Slope-Compensated Volumetric Multi-Return Operator (Phys-NSLR)
Reference starter implementation accompanying:
  "Physics-Guided Three-Component UAV-LiDAR Decomposition for Large-Scale 3D
   Degradation Diagnosis of the Ming Great Wall" (IEEE TGRS Submission)

Separates woody canopy c_veg(x) from composite UAV-LiDAR elevation z_obs(x)
without labeled training data while resolving:
  (1) bare vertical wall dual-return beam splitting (R = 2, f_inter = 0), and
  (2) multi-cell (2x2) dense unpenetrated woody crown cores (R >= 3, f_inter >= 0.035).
"""
import numpy as np
from scipy import ndimage


def _offwall_terrain_gradient(z_last, wall_mask, res_m=0.5, sigma_px=6.0, max_grad=0.45):
    """Estimate smooth background hillslope gradient strictly from off-wall pixels."""
    valid_off = np.isfinite(z_last) & (~wall_mask.astype(bool))
    if not valid_off.any():
        return np.zeros_like(z_last, dtype=np.float32), np.zeros_like(z_last, dtype=np.float32)
    _, idx = ndimage.distance_transform_edt(~valid_off, return_indices=True)
    z_terr = z_last[idx[0], idx[1]].astype(np.float64)
    z_sm = ndimage.gaussian_filter(z_terr, sigma=sigma_px)
    gy, gx = np.gradient(z_sm, res_m)
    gnorm = np.hypot(gx, gy)
    scale = np.where(gnorm > max_grad, max_grad / np.maximum(gnorm, 1e-9), 1.0)
    return (gx * scale).astype(np.float32), (gy * scale).astype(np.float32)


def _slope_comp_2nd_max(z_last, gx, gy, res_m=0.5):
    """3x3 slope-compensated second-maximum last-return reference surface."""
    H, W = z_last.shape
    stack = np.full((9, H, W), -np.inf, dtype=np.float32)
    k = 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            shifted = np.full((H, W), np.nan, dtype=np.float32)
            r0s, r1s = max(0, -dr), min(H, H - dr)
            c0s, c1s = max(0, -dc), min(W, W - dc)
            r0d, r1d = max(0, dr), min(H, H + dr)
            c0d, c1d = max(0, dc), min(W, W + dc)
            shifted[r0d:r1d, c0d:c1d] = z_last[r0s:r1s, c0s:c1s]
            # Neighbor displacement delta_pq = (dc * res_m, dr * res_m)
            detrended = shifted - (gx * (dc * res_m) + gy * (dr * res_m))
            stack[k] = np.where(np.isfinite(detrended), detrended, -np.inf)
            k += 1
    part = np.partition(stack, 7, axis=0)
    ref = part[7]
    ref[~np.isfinite(ref)] = z_last[~np.isfinite(ref)]
    return ref


def _domain_partitioned_2nd_min(z_arr, wall_mask, gx, gy, res_m=0.5):
    """
    Domain-partitioned 3x3 slope-compensated second-minimum lower envelope L_dom(z).
    Strictly restricts stencil neighbors to the same structural domain (wall vs. off-wall),
    preventing off-wall foot-slope ground from pulling down narrow rampart crests.
    """
    H, W = z_arr.shape
    wm = wall_mask.astype(bool)
    stack = np.full((9, H, W), np.inf, dtype=np.float32)
    k = 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            shifted_z = np.full((H, W), np.nan, dtype=np.float32)
            shifted_m = np.full((H, W), False, dtype=bool)
            r0s, r1s = max(0, -dr), min(H, H - dr)
            c0s, c1s = max(0, -dc), min(W, W - dc)
            r0d, r1d = max(0, dr), min(H, H + dr)
            c0d, c1d = max(0, dc), min(W, W + dc)
            shifted_z[r0d:r1d, c0d:c1d] = z_arr[r0s:r1s, c0s:c1s]
            shifted_m[r0d:r1d, c0d:c1d] = wm[r0s:r1s, c0s:c1s]
            same_dom = (shifted_m == wm) & np.isfinite(shifted_z)
            detrended = shifted_z - (gx * (dc * res_m) + gy * (dr * res_m))
            stack[k] = np.where(same_dom, detrended, np.inf)
            k += 1
    s_sorted = np.sort(stack, axis=0)
    # Fall back gracefully to 1st-min if <2 same-domain neighbors exist
    out = np.where(np.isfinite(s_sorted[1]), s_sorted[1], s_sorted[0])
    out = np.where(np.isfinite(out), out, z_arr)
    return out.astype(np.float32)


def run_phys_nslr(
    z_p95,
    z_p50,
    z_last,
    f_mr,
    f_inter,
    f_mid,
    wall_mask,
    exg=None,
    res_m=0.5,
    t_chm=0.85,
    t_mr=0.12,
):
    """
    Execute Step I (Phys-NSLR) to isolate canopy layer c_veg(x) and canopy-stripped z_tru(x).

    Returns
    -------
    dict with keys:
      'z_tru'      : canopy-stripped surface (natural terrain + standing wall)
      'c_veg'      : isolated woody canopy height field (>= 0)
      'canopy_mask': boolean canopy mask (M_can^(1) | M_core)
      'core_mask'  : boolean 2x2 dense unpenetrated crown-core mask (M_core)
      'wire_mask'  : boolean overhead utility-conductor mask
      'chm_sc'     : slope-compensated 2nd-max NSLR canopy height model
    """
    wm = wall_mask.astype(bool)
    exg_arr = np.zeros_like(z_p95, dtype=np.float32) if exg is None else exg.astype(np.float32)

    # 1. Overhead utility wire guard
    wire_mask = ((z_p95 - z_p50) > 2.5) & (f_mid < 0.05) & (f_inter < 0.015)
    z_top = np.where(wire_mask, z_p50, z_p95).astype(np.float32)

    # 2. Terrain-only background slope detrending + 2nd-max NSLR
    gx, gy = _offwall_terrain_gradient(z_last, wm, res_m=res_m)
    z_ref = _slope_comp_2nd_max(z_last, gx, gy, res_m=res_m)
    chm_sc = (z_top - z_ref).astype(np.float32)

    e_rad = (f_inter >= 0.01) | (f_mid >= 0.10) | (exg_arr >= 0.05) | (chm_sc > 1.5)
    m_can1 = (chm_sc > t_chm) & (chm_sc <= 20.0) & (f_mr >= t_mr) & e_rad & (~wire_mask)

    # 3. Volumetric multi-return dense crown-core fusion (2x2 / 3x3 unpenetrated cores)
    l1 = _domain_partitioned_2nd_min(z_last, wm, gx, gy, res_m=res_m)
    z_env = _domain_partitioned_2nd_min(l1, wm, gx, gy, res_m=res_m)
    e_vol = (f_inter >= 0.035) | ((f_mid >= 0.22) & (f_mr >= 0.20))
    m_dil = ndimage.binary_dilation(m_can1, iterations=2)
    m_core = (~m_can1) & m_dil & ((z_top - z_env) > t_chm) & e_vol & (~wire_mask)

    canopy_mask = m_can1 | m_core

    # 4. Single-pass domain-partitioned 2nd-min despiking (prevents off-wall ground pull)
    spike = (z_last - l1) > 0.65
    z_tru = np.where(canopy_mask & spike, l1, z_last).astype(np.float32)
    # On off-wall canopy, replace remaining elevated crowns smoothly with l1
    z_tru = np.where(canopy_mask & (~wm) & ((z_tru - l1) > 0.35), l1, z_tru).astype(np.float32)
    c_veg = np.clip(z_top - z_tru, 0.0, 25.0).astype(np.float32)
    c_veg[~canopy_mask] = 0.0

    return {
        "z_tru": z_tru,
        "c_veg": c_veg,
        "canopy_mask": canopy_mask,
        "core_mask": m_core,
        "wire_mask": wire_mask,
        "chm_sc": chm_sc,
    }
