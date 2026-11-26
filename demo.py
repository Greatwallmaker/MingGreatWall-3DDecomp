"""
Quickstart Verification Demo for:
  "Physics-Guided Three-Component UAV-LiDAR Decomposition for Large-Scale 3D
   Degradation Diagnosis of the Ming Great Wall"

Runs Step I (Phys-NSLR) and Step II (SV-CATPS) on the anonymized Laiyuan summer-forest
sample patch (sample_data/laiyuan_sample_patch.npz) and reports quantitative diagnostics.
"""
import pathlib
import time
import numpy as np
from src.phys_nslr import run_phys_nslr
from src.sv_catps import solve_sv_catps


def main():
    root = pathlib.Path(__file__).resolve().parent
    data_path = root / "sample_data" / "laiyuan_sample_patch.npz"
    d = np.load(data_path)

    print("=== MingGreatWall-3DDecomp Quickstart Demo ===")
    print(f"Loaded sample patch: {data_path.name} (grid {d['z_p95'].shape}, res = {float(d['res_m']):.2f} m)")

    t0 = time.perf_counter()
    res1 = run_phys_nslr(
        z_p95=d["z_p95"],
        z_p50=d["z_p50"],
        z_last=d["z_last"],
        f_mr=d["f_mr"],
        f_inter=d["f_inter"],
        f_mid=d["f_mid"],
        wall_mask=d["wall_mask"],
        res_m=float(d["res_m"]),
    )
    t1 = time.perf_counter()

    # Downsample 2x (1.0 m) for fast variational wall removal matching manuscript Stage II
    z_tru_1m = res1["z_tru"][::2, ::2]
    wm_1m = d["wall_mask"].astype(bool)[::2, ::2]
    z_nat_1m, h_wall_1m, lam_1m = solve_sv_catps(z_tru_1m, wm_1m)
    t2 = time.perf_counter()

    wm = d["wall_mask"].astype(bool)
    print(f"\n[Step I: Phys-NSLR] Runtime: {(t1 - t0)*1000:.1f} ms")
    print(f"  Detected canopy pixels   : {int(res1['canopy_mask'].sum())} ({res1['canopy_mask'].mean()*100:.1f}%)")
    print(f"  Volumetric dense cores   : {int(res1['core_mask'].sum())} pixels")
    print(f"  Mean stripped canopy h   : {float(res1['c_veg'][res1['canopy_mask']].mean()):.2f} m")

    print(f"\n[Step II: SV-CATPS] Runtime: {(t2 - t1)*1000:.1f} ms")
    print(f"  Harmonic tension lambda  : [{float(lam_1m[wm_1m].min()):.3f}, {float(lam_1m[wm_1m].max()):.3f}]")
    print(f"  Recovered wall height p50: {float(np.median(h_wall_1m[wm_1m])):.2f} m (p95 = {float(np.percentile(h_wall_1m[wm_1m], 95)):.2f} m)")
    print(f"  Wall-height MAE vs ref   : {float(np.mean(np.abs(res1['z_tru'][wm] - d['z_tru_ref'][wm]))):.3f} m")
    print("\nThree-component decomposition complete: z_obs = z_nat + h_wall + c_veg.")


if __name__ == "__main__":
    main()
