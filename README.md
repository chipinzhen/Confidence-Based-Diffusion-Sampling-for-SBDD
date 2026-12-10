# Confidence-Based Diffusion Sampling with Geometric Readiness Awareness for Accelerated Structure-based Drug Design

Official implementation of **Confidence-Based Diffusion Sampling with Geometric Readiness Awareness for Accelerated Structure-based Drug Design** (NeurIPS 2026) [[OpenReview]](https://openreview.net/forum?id=LnTEqJ8cmG), supporting training-free accelerated sampling on **TargetDiff**, **IPDiff**, and **DecompDiff**.

---

## 1. Environment Setup

### TargetDiff / DecompDiff
```bash
conda env create -f targetdiff/environment.yaml
conda activate targetdiff
```
For DecompDiff decomposition utilities (if needed):
```bash
conda install -c conda-forge mdtraj
pip install alphaspace2
```

### IPDiff
```bash
conda env create -f IPDiff/ipdiff.yml
conda activate ipdiff
```

---

## 2. Pretrained Models and Datasets

This method is training-free. Please download the official pretrained checkpoints and CrossDocked2020 datasets directly from each backbone's official repository and place them in the directories below.

### 2.1 TargetDiff
Please obtain the pretrained checkpoint and processed CrossDocked2020 dataset from the official [TargetDiff repository](https://github.com/guanjq/targetdiff), and place them at:
```text
targetdiff/
├── pretrained_models/
│   └── pretrained_diffusion.pt
└── data/
    ├── crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb
    ├── crossdocked_pocket10_pose_split.pt
    └── test_set/
```

### 2.2 IPDiff
Please obtain the pretrained IPDiff and IPNet/BAPNet checkpoints from the official [IPDiff repository](https://github.com/YangLing0818/IPDiff), and reuse the CrossDocked2020 dataset from TargetDiff:
```text
IPDiff/
├── pretrained_models/
│   ├── pretrained_ipdiff.pt
│   └── ipnet
└── data/
    ├── crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb
    ├── crossdocked_pocket10_pose_split.pt
    └── test_set/
```
*(The upstream data path `IPDiff/datasets/targetdiff/` is also supported automatically as a fallback.)*

### 2.3 DecompDiff
Please obtain the pretrained checkpoint, processed CrossDocked2020 dataset, and (optional) beta priors from the official [DecompDiff repository](https://github.com/bytedance/DecompDiff), and place them at:
```text
DecompDiff/
├── pretrained_models/
│   └── uni_o2_bond.pt
├── data/
│   ├── crossdocked_v1.1_rmsd1.0_processed_full_ref_prior_aromatic.lmdb
│   ├── crossdocked_v1.1_rmsd1.0_processed_full_ref_prior_aromatic_name2id.pt
│   ├── split_by_name.pt
│   ├── test_index.pkl
│   └── test_set/
└── pregen_info/            # optional, only needed for --prior_mode beta_prior
```

---

## 3. Usage

All three backbones share the same coupling-aware timestep schedule (`--schedule coupling_aware --beta <float>`, where `--schedule logsnr` is equivalent to `beta=0`, and `--schedule uniform` uses uniform spacing), DDIM coordinate updates (`--solver ddim --eta 1.0`), and geometric readiness confidence controls (`--confidence_modes`, `--threshold`, `--apply_clash_discount`).

### 3.1 TargetDiff
```bash
cd targetdiff
export PYTHONPATH=$(pwd)

# Single pocket (i in 0..99)
python scripts/sample_fast.py configs/sampling_fast.yml \
  -i 0 \
  --result_path ./outputs_fast \
  --num_steps 50 \
  --schedule coupling_aware \
  --beta 0.25 \
  --solver ddim \
  --eta 1.0 \
  --confidence_modes prob motion \
  --threshold 0.8 \
  --apply_clash_discount
```

To run over all 100 CrossDocked test pockets:
```bash
for i in $(seq 0 99); do
  python scripts/sample_fast.py configs/sampling_fast.yml \
    -i $i \
    --result_path ./outputs_fast \
    --num_steps 50 \
    --schedule coupling_aware \
    --beta 0.25 \
    --solver ddim \
    --eta 1.0 \
    --confidence_modes prob motion \
    --threshold 0.8 \
    --apply_clash_discount
done
```

### 3.2 IPDiff
```bash
cd IPDiff
export PYTHONPATH=$(pwd)

# Single pocket (i in 0..99)
python scripts/sample_fast.py configs/sampling_fast.yml \
  -i 0 \
  --result_path ./outputs_fast \
  --num_steps 50 \
  --schedule coupling_aware \
  --beta 0.0 \
  --solver ddim \
  --eta 1.0 \
  --confidence_modes prob motion \
  --threshold 0.8 \
  --apply_clash_discount
```

### 3.3 DecompDiff
```bash
cd DecompDiff
export PYTHONPATH=$(pwd)

# Single pocket (i in 0..99)
python scripts/sample_fast.py configs/sampling_fast.yml \
  -i 0 \
  --outdir ./outputs_fast \
  --prior_mode ref_prior \
  --num_steps 50 \
  --schedule coupling_aware \
  --beta 0.0 \
  --solver ddim \
  --eta 1.0 \
  --confidence_modes prob motion \
  --threshold 0.8 \
  --bond_threshold 0.8 \
  --apply_clash_discount True
```

### 3.4 Key CLI Flags

| Flag | Description | Default |
|---|---|---|
| `-i`, `--data_id` | CrossDocked test pocket index (`0`–`99`) | Required |
| `--num_steps` | Number of accelerated sampling steps (`K`) | `50` |
| `--schedule` | Timestep schedule: `coupling_aware`, `logsnr` (`beta=0`), or `uniform` | Config (`coupling_aware`) |
| `--beta` | Coupling weight $\beta \ge 0$ for `coupling_aware` schedule | Config (`0.25` / `0.0`) |
| `--solver` | Coordinate solver (`ddim`; TargetDiff also supports `dpm_solver`, `dpm_solver_pp`, `dpm_solver_pp_2s`) | `ddim` |
| `--eta` | DDIM stochasticity parameter | `1.0` |
| `--confidence_modes` | Confidence signals (e.g., `prob`, `prob motion`, `prob stability`) | `prob` |
| `--threshold` | Atom-type commitment confidence threshold | `0.8` |
| `--bond_threshold` | Bond-type commitment threshold (DecompDiff only) | `0.8` |
| `--apply_clash_discount` | Enable steric clash confidence discount | `False` (TD/IPDiff) / `True` (DD config) |
| `--motion_temperature` | Temperature for motion stability confidence | `1.0` |

### 3.5 Evaluation (Optional)
```bash
# TargetDiff / IPDiff
python scripts/evaluate_diffusion.py ./outputs_fast --docking_mode vina_score --protein_root data/test_set

# DecompDiff
python scripts/evaluate_mol_from_meta_full.py ./outputs_fast --docking_mode vina_score --aggregate_meta True --result_path ./eval_fast
```

---

## 4. Acknowledgements

This repository builds upon [TargetDiff](https://github.com/guanjq/targetdiff), [IPDiff](https://github.com/YangLing0818/IPDiff), and [DecompDiff](https://github.com/bytedance/DecompDiff). Please refer to each sub-directory's `LICENSE` file for upstream licensing terms.

---

## 5. Citation

If you find this code useful in your research, please consider citing our paper:

```bibtex
@inproceedings{chi2026confidence,
  title={Confidence-Based Diffusion Sampling with Geometric Readiness Awareness for Accelerated Structure-based Drug Design},
  author={Chi, Pinzhen and Yin, Kejing and Cheung, William K.},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026},
  url={https://openreview.net/forum?id=LnTEqJ8cmG}
}
```
