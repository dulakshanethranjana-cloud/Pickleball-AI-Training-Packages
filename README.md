# Pickleball Ball-Detection Training Packages

Three **independent** training packages for ball detection / tracking in pickleball video —
**WASB-SBDT**, **TrackNetV4** and **DEIMv2**. Each model keeps its original architecture,
training script and evaluation code; nothing is merged into a single architecture.

## Releases

| Release | Assets | Notes |
|---|---|---|
| **[v2.0.0 — Kaggle Ready Training Packages](https://github.com/dulakshanethranjana-cloud/Pickleball-AI-Training-Packages/releases/tag/v2.0.0)** | `WASB_SBDT_Kaggle_Ready.zip` · `DEIMv2_Kaggle_Ready.zip` · `TrackNetV4_Kaggle_Ready.zip` | Self-contained Kaggle packages: single training entry point, ready-to-run `.ipynb`, dataset discovery + validation, GPU/resume handling, loss curves, results export. **Dataset not included.** |
| [v1.0.0 — Pickleball AI Training Packages](https://github.com/dulakshanethranjana-cloud/Pickleball-AI-Training-Packages/releases/tag/v1.0.0) | `WASB_SBDT_Training.zip` · `DEIMv2_Training.zip` · `TrackNetV4_Training.zip` | Original bundles, unchanged. Windows/Colab oriented, include the prepared dataset. |

Bulk binaries are attached to Releases only; the git tree holds just this README.

### v2.0.0 direct download links

| Package | Download | Size | SHA-256 |
|---|---|---|---|
| WASB-SBDT | [WASB_SBDT_Kaggle_Ready.zip](https://github.com/dulakshanethranjana-cloud/Pickleball-AI-Training-Packages/releases/download/v2.0.0/WASB_SBDT_Kaggle_Ready.zip) | 26.79 MiB | `8e2df07d9cebfe94ccd11d3061be3f4fa1d2f12a46ba44b04ba91d2b5664ba22` |
| DEIMv2 | [DEIMv2_Kaggle_Ready.zip](https://github.com/dulakshanethranjana-cloud/Pickleball-AI-Training-Packages/releases/download/v2.0.0/DEIMv2_Kaggle_Ready.zip) | 3.58 MiB | `b2004198e731eb2f4fc56c0b16d52fc05b653392e74abeb5993bae8c77a0a59e` |
| TrackNetV4 | [TrackNetV4_Kaggle_Ready.zip](https://github.com/dulakshanethranjana-cloud/Pickleball-AI-Training-Packages/releases/download/v2.0.0/TrackNetV4_Kaggle_Ready.zip) | 6.57 MiB | `e06a37136cdd90c41e845fd5ee9332070d4e0a829dadd8202b41fe53e3fb579b` |

Checksums can be verified with:

```bash
sha256sum -c SHA256SUMS.txt     # contains the three lines below
8e2df07d9cebfe94ccd11d3061be3f4fa1d2f12a46ba44b04ba91d2b5664ba22  WASB_SBDT_Kaggle_Ready.zip
b2004198e731eb2f4fc56c0b16d52fc05b653392e74abeb5993bae8c77a0a59e  DEIMv2_Kaggle_Ready.zip
e06a37136cdd90c41e845fd5ee9332070d4e0a829dadd8202b41fe53e3fb579b  TrackNetV4_Kaggle_Ready.zip
```

## The three packages (v2.0.0)

| | WASB-SBDT | TrackNetV4 | DEIMv2 |
|---|---|---|---|
| Role | 3-frame heatmap ball tracker | 3-frame heatmap ball tracker | per-frame object detector |
| Input | 3 RGB frames stacked (9 ch), 512×288 | 3 RGB frames stacked (9 ch), 512×288 | 1 RGB frame, 320×320, AMP |
| Output | ball heatmap (disc radius 2.5 px) | ball heatmap (disc radius 2.5 px) | bounding box, 1 class `ball` |
| Initialisation | official **basketball** MODEL_ZOO checkpoint (fine-tune) | random (upstream has no pretrained weights) | official HuggingFace **ATTO COCO** weights (80→1 class head swap) |
| Default schedule | 100 epochs, batch 8, Adam 1e-3, seed 1234 | 30 epochs (usually not enough), batch 8, Adadelta 1.0, seed 13 | 120 epochs (short copy of the 500-epoch official schedule), batch 8, AMP, seed 13 |
| Extra pip packages | none | none | `safetensors>=0.4`, `faster-coco-eval>=1.6.7`, `packaging` |
| Licence | MIT | MIT | custom **non-commercial** licence (code and weights) |
| Notebook | `WASB_SBDT_Kaggle_Training.ipynb` | `TrackNetV4_Kaggle_Training.ipynb` | `DEIMv2_Kaggle_Training.ipynb` |

Every package contains the original `common/`, `cloud/`, `models/<MODEL>/`, `tools/`, `reports/`,
`requirements.txt` (original CPU list — **do not** pip-install it on Kaggle) and adds:

| Added file | Purpose |
|---|---|
| `README.md` | package guide: quick start, cell guide, settings, output layout, verification status, troubleshooting |
| `<MODEL>_Kaggle_Training.ipynb` | the ready-to-run Kaggle notebook (10 code cells) |
| `kaggle/run_kaggle_training.py` | the single training entry point; calls the original runner / trainer / evaluator |
| `kaggle/kaggle_env.py`, `kaggle_dataset.py`, `make_loss_graphs.py`, `model_profile.py` | staging + GPU report, dataset discovery/validation, loss curves, model-specific settings |
| `DATASET_PREPARATION.md` | the dataset layout and the three ways to provide it |
| `LICENSES.md` | model, weights, dataset and dependency licences |
| `requirements-kaggle.txt` | only the extra packages beyond Kaggle's preinstalled image |

`README_original_bundle.md` is the original bundle README, kept verbatim. Every original source
file is byte-identical to v1.0.0.

## The dataset is not included

The annotated Pickleball dataset is **not** shipped in the v2.0.0 ZIPs (the original bundles
include it, but its licence/provenance is unresolved and the upstream bundle asks for it to be
kept private). Nothing in the packages fabricates data, labels, splits or results. Provide the data
in one of three ways — details in each package's `DATASET_PREPARATION.md`:

1. **Attached canonical store** (recommended) — attach a Kaggle Dataset containing
   `processed/`, `annotations/`, `splits/split.json`; the driver finds it under `/kaggle/input`
   automatically (or set `DATASET_ROOT`).
2. **Raw Roboflow export** — attach a dataset with `train/images/` + `train/labels/`; the package's
   original `tools/prepare_pickleball_dataset.py` rebuilds the canonical store (`REGENERATE_FROM`).
3. **Explicit path** — `--dataset-root <dir>` / `DATASET_ROOT` pointing at any directory with the
   canonical layout.

The canonical layout:

```
datasets/
├── processed/<clip_id>/meta.json + frames/000000.jpg ...
├── annotations/<clip_id>.json        {"frames": {"0": {"balls": [{"cx","cy","w","h","visible"}]}}}
├── splits/split.json                 {"splits": {"train": [...], "val": [...], "test": [...]}}
└── raw/
```

The dataset stage validates the store through the original `DatasetStore` before anything runs
(split leakage, missing metadata, annotation schema, decodable frames, 3-frame windows).

## Kaggle training instructions (v2.0.0)

1. **Package dataset** — kaggle.com → *Datasets* → *New Dataset* → upload the ZIP you want
   (e.g. `WASB_SBDT_Kaggle_Ready.zip`) → *Create*. Private is fine; you do not need to unpack it.
2. **Data dataset** — upload your data as a second Kaggle Dataset (see "The dataset is not
   included" above).
3. **Notebook** — kaggle.com → *Create* → *New Notebook*.
   * *Add Input*: the package dataset **and** the data dataset.
   * *Settings*: **Accelerator → GPU T4 x2** (or P100) and **Internet → On** (free; needed only if
     a missing extra package must be installed).
4. **Import the notebook** — *File → Import Notebook* → pick `<MODEL>_Kaggle_Training.ipynb`
   from the package dataset. (Or run the notebook from the ZIP's `README.md` quick start.)
5. **Cell 1** locates the package (and unpacks the ZIP into `/kaggle/working/pkg_src`).
   **Cell 2** holds every editable setting (`SETTINGS`), plus `DATASET_ROOT`, `REGENERATE_FROM`,
   `RESUME_STATE`, `RUN_SMOKE_TEST`, `EVAL_TAG`, `MAX_FRAMES_EVAL`.
6. **Run all cells** top to bottom:

   | Cell | Stage | What happens |
   |---|---|---|
   | 3 | — | environment + GPU report (torch, CUDA, GPU, RAM, disk, `nvidia-smi`) |
   | 4 | `deps` | installs only missing extra packages; never touches Kaggle's CUDA torch |
   | 5 | `dataset` | discovers / links / validates the dataset; stops on errors |
   | 6 | `env,export` | original environment snapshot + dataset export / DEIMv2 prep (CPU) |
   | 7 | `smoke,train` | original 1-epoch smoke check, then training with checkpointing |
   | 8 | `eval` | original evaluation on the held-out test split |
   | 9 | `package,finalize` | results archive, checkpoints, logs, loss curves, inference check, `RESULTS.md` |
   | 10 | — | prints the output tree, `RESULTS.md` and `SHA256SUMS.txt` |

7. **Results** — `/kaggle/working/output/TRAINING_RESULTS/`: `RESULTS.md`, `checkpoints/`
   (`*_best` + `*_last` + `.provenance.json`), `logs/`, `metrics/` (`loss_curves.png`,
   `metrics.csv`), `evaluation/`, `inference_check.json`, `package/`, `docs/`, `SHA256SUMS.txt`.
8. **Interruption and resume** — `max_hours` (default 10) bounds one session. Kaggle caps a
   session at 12 h and stops an idle session after 20 min; `/kaggle/working` persists only through
   *Save Version → Save & Run All*. In the next session, *Add Input → Notebook Output Files →
   (previous version)* and run again: the driver restores the previous state and resumes from the
   newest checkpoint automatically.

The same pipeline is available from a shell inside the package:

```bash
python kaggle/run_kaggle_training.py --working /kaggle/working                 # all stages
python kaggle/run_kaggle_training.py --stages train --working /kaggle/working --set epochs=5
python kaggle/run_kaggle_training.py --stages dataset --dataset-root /kaggle/input/<your-dataset>
python kaggle/run_kaggle_training.py --dry-run --working /kaggle/working      # print commands only
```

## Verification status (v2.0.0)

**Verified locally** (CPU-only Windows host, Python 3.13.3, torch 2.10.0+cpu, no NVIDIA GPU):

* Dataset discovery, attachment, validation through the original `DatasetStore` (4,750 clips,
  9,944 annotated frames, split frames 6,196 / 1,327 / 2,421, 2,981 consecutive 3-frame windows).
* Original dataset export: WASB-SBDT / TrackNetV4 window manifests; DEIMv2 COCO export
  (6,196 / 1,327 / 2,421 images), generated official config and converted ATTO torch initial weights.
* Original trainers on CPU (`--cpu-selftest`): WASB-SBDT 1 epoch / 8 samples from the basketball
  weights (1,481,427 parameters), TrackNetV4 1 epoch / 8 samples from random init (11,334,149
  parameters); checkpoints saved, loaded through the original detector API, inference check `ok`;
  loss curves and `RESULTS.md` produced from the run logs.
* The notebook cells of each built ZIP were executed in order against the extracted package.
* The CUDA hardware gate returns code 5 on a GPU-less host, as designed; `eval` without a
  checkpoint and `finalize` without a checkpoint produce truthful "nothing trained" output.

**Not verified:**

* No CUDA / GPU training was executed for any of the three models (no GPU on the build host), and
  no Kaggle session was run: GPU training, `/kaggle/input` mounts and Save Version persistence are
  untested here.
* DEIMv2's official `torchrun` training path (`official_run/*.yml`, `faster-coco-eval` validation,
  checkpoint conversion after a run) was not executed — only its CPU prep path was. The vendored
  engine was written against Python 3.11 / torch 2.5.1.
* The "regenerate from raw Roboflow export" dataset mode was not executed (the raw export was not
  available).
* No accuracy is claimed for any model. The original annotations are auto-generated pseudo-labels
  (not human-verified). Any checkpoint produced during verification is a pipeline check only and is
  not shipped.

## Licensing

* **WASB-SBDT** — MIT (code and official MODEL_ZOO weights), © 2023 NTT Communications Corporation.
* **TrackNetV4** — MIT (code; no pretrained weights exist upstream), © 2025 TrackNetV4.
* **DEIMv2** — custom **non-commercial** licence (code and weights; "No rights are granted for
  Commercial Use"), © 2026 INTELLINDUST INFORMATION TECHNOLOGY (SHENZHEN) CO., LTD.
* **Dataset (not included)** — licence unresolved; labels are pseudo-labels; treat as research-only.

Read `LICENSES.md` inside each package before using, publishing or commercialising anything
produced with these packages.
