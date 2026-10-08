# MambaOut-PV: code, data splits and analysis materials

Companion release for *MambaOut-PV: A Controlled Single-Corpus Benchmark of Gated Convolutional Networks for Photovoltaic Surface-Fault Classification, with Shortcut and Provenance Audits*.

## Contents

| Folder or file | What it is |
|---|---|
| `code/` | Every script used for the reported results (see the list below) |
| `splits/split.csv` | The 608 / 130 / 131 train, validation and test assignment of all 869 images (fingerprint `2b435cfea84a8a62`) |
| `splits/folds.csv`, `splits/innerval.csv` | Five-fold cross-validation folds and the inner validation split of each fold (fingerprint `40e8dd19ac78fca4`), used for the linear probes |
| `splits/fingerprints.txt` | Both fingerprints |
| `masks/` | Panel masks (224 x 224) of the 131 held-out images, made with Grounding DINO and SAM and cleaned by `regularise.py`. `review.json` lists the three masks excluded after visual review (128 accepted) |
| `provenance/` | Nearest-neighbour records of each screened corpus (`handcollected.json`, `pvsdl.json`, `solarfcd.json`), the 287 reviewed image pairs and their judgements (`pairs.csv`, `verdicts.json`), and the summaries (`summary.json`, `pairsummary.json`). The pair sheets are not included because they show third-party photographs; `provenance.py` regenerates them |
| `results/` | Per-image test logits of every trained model (`predictions.json` and `jobs/`), the training logs that `predict.py` checks against (`multiseedlog.json`, `extended/multiseedlog.json`, `ablationlog.json`), the statistics (`stats.json`, `stats.txt`), the intervention records (`intervention.json`, `interventionvmamba.json`), the linear probes (`probes.json`), the matched-smoothness control (`smoothcontrol.json`) and the audit summary (`audit.json`) |
| `requirements.txt`, `vmamba.txt`, `tflite.txt` | Exact package versions of the main environment, the VMamba environment and the TensorFlow Lite export environment |

Files in `results/jobs/` are named after their job, for example `holdout__mambaout_base__U__s42.json` (model, recipe and seed), because the code finds them by that name. Mask files keep the name of the image they belong to, for example `Bird-drop__Bird (1).png`, so each mask can be matched to its photograph.

The trained checkpoints are archived on Zenodo at https://doi.org/10.5281/zenodo.23243277 (access is restricted until the article is published). Download all files and run `python restore.py`; it checks every file and puts it where these scripts look for it.

## Scripts

| Script | Purpose |
|---|---|
| `common.py` | Dataset index, the fixed split, transforms and model building, shared by all scripts |
| `multiseed.py` | The seven original models with three seeds (MambaOut-Base under recipe T, the others under recipe U) |
| `baselines.py` | The added architectures under recipe U with three seeds |
| `ablation.py` | The eight ablation rows at seed 42 |
| `train.py` | The runs added later: MambaOut-Base under recipe U, the backbone x recipe factorial and two more seeds for ablation rows 1 to 5 |
| `predict.py` | Per-image test logits of the checkpoints from `multiseed.py`, `baselines.py` and `ablation.py` |
| `analysis.py` | All statistical tables |
| `segment.py`, `regularise.py` | Panel masks |
| `intervention.py` | Test with the panel or the background removed |
| `attribution.py`, `smoothcontrol.py` | Attribution audit and the matched-smoothness control |
| `faithfulness.py` | Deletion, insertion and pointing-game functions used by `attribution.py` |
| `screening.py`, `provenance.py`, `transfer.py` | Overlap screening of external corpora, pairs for visual review, and the bounded transfer probe |
| `probes.py` | Linear probes on frozen DINOv2 and CLIP backbones |
| `splitratio.py` | Sensitivity to the split ratio |
| `scaling.py`, `latency.py` | Cost against resolution, and the latency used in the tables |
| `ondevice.py`, `tfliteexport.py`, `coremlcheck.py` | Export to ONNX, TensorFlow Lite and Core ML |

## Data

The corpus is the public Kaggle dataset *Solar Panel Images: Clean and Faulty Images* (https://www.kaggle.com/datasets/pythonafroz/solar-panel-images). The 869 images are a per-class listing without recursion, restricted to image files: the `Bird-drop` folder contains a sub-folder `New/` (16 images) and there are six `desktop.ini` files, which are left out. `common.build_index()` reproduces the listing and its order, `common.make_split()` reproduces the split, and `split_fingerprint()` must print `2b435cfea84a8a62` before any result is compared.

The external corpora screened in the paper are not included. `provenance.py` and `transfer.py` expect them in `~/pvdata/handcollected`, `~/pvdata/pvsdl` and `~/screen/SolarFCD/RGB(Augmented)`; their sources are cited in the paper, and the authors' externally assembled set is available on request.

## Reproducing the results

Python 3.11 on Linux or WSL2 with CUDA 12.4. The requirements file points pip to the PyTorch package index, so one command installs everything:

```bash
pip install -r requirements.txt
```

```bash
# 1. the earlier runs: seven original models, the added architectures and the seed-42 ablation
python code/multiseed.py --data <corpus root>
python code/baselines.py --data <corpus root> --models swin_tiny mobilenetv3_l convnext_tiny efficientnetv2_s maxvit_tiny
<vmamba-env>/bin/python code/baselines.py --data <corpus root> --models vmamba_tiny
python code/ablation.py --data <corpus root>

# 2. the runs added later (23 jobs; resumable, and several workers can share the queue)
python code/train.py --data <corpus root> --max-prio 4 --only holdout abl__r1 abl__r2 abl__r3 abl__r4 abl__r5 --list
python code/train.py --data <corpus root> --max-prio 4 --only holdout abl__r1 abl__r2 abl__r3 abl__r4 abl__r5 --grad-ckpt

# 3. logits of the earlier checkpoints (VMamba-T in its own environment), then every statistical table
python code/predict.py --data <corpus root>
<vmamba-env>/bin/python code/predict.py --data <corpus root> --vmamba-only
python code/analysis.py

# 4. panel masks, intervention test, attribution audit
python code/segment.py --data <corpus root> --subset test --device cuda
python code/regularise.py
python code/intervention.py --data <corpus root>
<vmamba-env>/bin/python code/intervention.py --data <corpus root>
python code/attribution.py --data <corpus root> --only "mambaout_base|T|s42" "mambaout_base|U|s42" "mambaout_base|A" "convnext_tiny|U|s42"
python code/attribution.py --data <corpus root> --methods gradcam
python code/smoothcontrol.py --data <corpus root> --device cuda

# 5. provenance screen, pair sheets, bounded transfer probe (needs the external corpora, see Data)
python code/provenance.py --train <corpus root>
python code/transfer.py
<vmamba-env>/bin/python code/transfer.py

# 6. linear probes
python code/probes.py --data <corpus root>

# 7. cost against resolution, latency, split ratio and export
python code/scaling.py
python code/latency.py
<vmamba-env>/bin/python code/latency.py --models vmamba_tiny
python code/splitratio.py --data <corpus root>
<vmamba-env>/bin/python code/splitratio.py --data <corpus root> --models vmamba_tiny
python code/ondevice.py --data <corpus root>
<tflite-env>/bin/python code/tfliteexport.py --data <corpus root>
TAG=numpy2 python code/coremlcheck.py
```

VMamba-T needs the official VMamba repository in `~/VMamba` and its fused CUDA kernel, installed in a separate environment (`vmamba.txt`); the other scripts skip it when the kernel is missing. The TensorFlow Lite export runs in a third environment (`tflite.txt`), and `coremlcheck.py` was run under NumPy 2.4.4 and 1.26.4, with `TAG` naming each run. The first `attribution.py` command applies all four methods to the four instances compared in the paper; the second adds Grad-CAM for the other instances. `train.py` defines further jobs that the paper does not use (cross-validation of every model and background-swap training); the `--only` and `--max-prio` options above leave them out.

## Where files are read and written

The scripts find `results/`, `masks/` and `provenance/` from their own location, so the package can be placed anywhere. The corpus is given with `--data` (default `~/pvdata/Faulty_solar_panel`). The trained checkpoints are expected in the home folder, which is where `restore.py` puts them: `~/pv_runs/`, `~/pv_runs_ext/`, `~/pv_runs_abl/`, `~/pv_runs_rev/` and the single-run files `~/best_*.pth`. Paths recorded in the result files point to the machine the experiments ran on; the scripts map them to the same place under your home folder.

`python code/analysis.py` needs no checkpoints: it reads `results/predictions.json` and `results/jobs/` and rewrites `results/stats.json` and `results/stats.txt` with the same numbers.

## Determinism

Runs use `torch.manual_seed`, `cudnn.deterministic=True` and FP32. Activation checkpointing (`--grad-ckpt`) was checked to give bit-identical losses and gradients. Bit-exact results on other GPUs, drivers or library versions are not expected; the fingerprints guarantee identical data splits.

## Licence

Code: MIT. Masks, annotations and derived data: CC BY 4.0 (see `LICENSE`).
