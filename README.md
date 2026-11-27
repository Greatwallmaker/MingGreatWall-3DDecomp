# Physics-Guided Three-Component UAV-LiDAR Decomposition for Large-Scale 3D Degradation Diagnosis of the Ming Great Wall

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Under%20Review%20(IEEE%20JSTARS)-orange.svg)]()

Official code and dataset repository accompanying our *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing* (IEEE JSTARS) manuscript.

![Overview](assets/fig2_overview.png)

## Core Paradigm

Over forested mountainous linear cultural heritage, UAV-LiDAR elevation observations superpose three coupled physical fields:

$$z_{\mathrm{obs}}(\mathbf{x}) = z_{\mathrm{nat}}(\mathbf{x}) + h_{\mathrm{wall}}(\mathbf{x}) + c_{\mathrm{veg}}(\mathbf{x})$$

- **Step I (`src/phys_nslr.py`) — Training-Free Canopy Separation ($c_{\mathrm{veg}}$)**: Off-wall terrain slope detrending + 2nd-maximum neighborhood-supremum last-return referencing + volumetric intermediate-return scattering ($f_{\mathrm{inter}}, f_{\mathrm{mid}}$) + domain-partitioned 2nd-minimum despiking.
- **Step II (`src/sv_catps.py`) — Provably SPD Terrain Recovery ($z_{\mathrm{nat}}$ & $h_{\mathrm{wall}}$)**: Coherent along-rim curvature flare detection + selective rim peeling + harmonic tension diffusion ($\Delta \lambda = 0$) with strict discrete symmetric positive definiteness (Proposition 1).

## Repository Contents

- `src/phys_nslr.py` — Standalone reference implementation of **Phys-NSLR**.
- `src/sv_catps.py` — Standalone reference implementation of **SV-CATPS**.
- `demo.py` — End-to-end verification script running Steps I & II on real Laiyuan summer-forest UAV-LiDAR grids.
- `sample_data/laiyuan_sample_patch.npz` — 0.5-m multi-return UAV-LiDAR verification patch from the Laiyuan–Shuozhou summer-forest corridor (`90 m × 90 m`).

## Multi-Biome, Multi-Modal Ming Great Wall Dataset

Our continental Ming Great Wall dataset spans **2,000 km** across **three contrasting climatic–lithological biomes** (humid montane brick–stone in Tangshan, semi-arid stone-mixed under summer oak forests in Laiyuan–Shuozhou, and arid loessal rammed earth in Gansu), co-registering four complementary high-precision modalities across **113 scenes** (`25` spatially disjoint groups, `792.34 km²`):
- **High-density discrete multi-return UAV-LiDAR**: **12.69 billion** points (`1,386` wall-corridor LAS tiles, `50–200 pts/m²`, mean `117.0 pts/m²`, up to 4 returns per pulse + intensity);
- **Sub-decimeter true-color UAV DOMs & DSMs/DEMs**: **113** orthomosaics at **`1.1–6.4 cm` GSD** (median `1.8 cm`), paired with **`2.3–12.8 cm` DSMs** (median `3.6 cm`), `10 cm` DEM baselines, and macro-environmental grids (CMFD, CLCD, WorldPop);
- **Multi-level expert annotations**: **2,398** wall footprint polygons (`280.43 km`, `112.06 ha`), `53,015` deduplicated pure-wall profiles, `1,301` topology-purified five-state gap annotations, `120` blind visual audit samples, and `1,200` closed-loop benchmark corridors.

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
  journal={IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year={2026},
  note={Under Review}
}
```
