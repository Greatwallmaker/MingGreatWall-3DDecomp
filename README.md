# Physics-Guided Three-Component UAV-LiDAR Decomposition for Large-Scale 3D Degradation Diagnosis of the Ming Great Wall

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Under%20Review%20(IEEE%20TGRS)-orange.svg)]()

Official starter code and sample test data accompanying our *IEEE Transactions on Geoscience and Remote Sensing* (IEEE TGRS) manuscript.

![Overview](assets/fig2_overview.png)

## Core Paradigm

Over forested mountainous linear cultural heritage, UAV-LiDAR elevation observations superpose three coupled physical fields:

$$z_{\mathrm{obs}}(\mathbf{x}) = z_{\mathrm{nat}}(\mathbf{x}) + h_{\mathrm{wall}}(\mathbf{x}) + c_{\mathrm{veg}}(\mathbf{x})$$

- **Step I (`src/phys_nslr.py`) — Training-Free Canopy Separation ($c_{\mathrm{veg}}$)**: Off-wall terrain slope detrending + 2nd-maximum neighborhood-supremum last-return referencing + volumetric intermediate-return scattering ($f_{\mathrm{inter}}, f_{\mathrm{mid}}$) + domain-partitioned 2nd-minimum despiking.
- **Step II (`src/sv_catps.py`) — Provably SPD Terrain Recovery ($z_{\mathrm{nat}}$ & $h_{\mathrm{wall}}$)**: Coherent along-rim curvature flare detection + selective rim peeling + harmonic tension diffusion ($\Delta \lambda = 0$) with strict discrete symmetric positive definiteness (Proposition 1).

## Repository Contents (Pre-Acceptance Starter Release)

To support peer review and rapid reproducibility during manuscript evaluation, this initial release provides:
- `src/phys_nslr.py` — Standalone reference implementation of **Phys-NSLR**.
- `src/sv_catps.py` — Standalone reference implementation of **SV-CATPS**.
- `demo.py` — End-to-end 3-second verification script running Steps I & II on real Laiyuan summer-forest UAV-LiDAR grids.
- `sample_data/laiyuan_sample_patch.npz` — Anonymized 0.5-m multi-return test patch extracted from our Laiyuan–Shuozhou summer-forest corridor (`90 m × 90 m`, coordinate-stripped).

## Full Dataset & Code Release Roadmap (Upon Acceptance)

Upon formal acceptance of the manuscript, we will publicly release the complete codebase and curated **113-scene Multi-Modal Ming Great Wall UAV-LiDAR Observatory** (`1.54 TB` full stack):
- **12.69 billion** discrete multi-return UAV-LiDAR points (`1,386` wall-corridor LAS tiles, `401.8 GB`, 50–200 pts/m²);
- **113** sub-decimeter true-color UAV DOMs (`896.2 GB`, `1.1–6.4 cm` GSD, `792.34 km²` coverage);
- **2,398** expert-delineated wall footprint polygons (`280.43 km`, `112.06 ha`), `1,301` topology-purified gap polygons, and `120` blind visual audit labels;
- Complete training/evaluation scripts for the 12-method SOTA benchmark (incl. GPU `2.5D U-Net` & `3D PointNet++`), 6-model `Asym-Erf` / Roering (1999) PDE inversion, within-scene ecological FE, and 6-model deep breach prediction (`ResMLP` & `Corridor-1DCNN`).

## Quickstart

```bash
pip install -r requirements.txt
python demo.py
```

## Citation

If you find this code or dataset useful, please cite our manuscript:

```bibtex
@article{liu2026greatwall3ddecomp,
  title={Physics-Guided Three-Component UAV-LiDAR Decomposition for Large-Scale 3D Degradation Diagnosis of the Ming Great Wall},
  author={Liu, Tiancheng and Fan, Wenlei and Hu, Qingwu and Zheng, Daoyuan},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2026},
  note={Under Review}
}
```
