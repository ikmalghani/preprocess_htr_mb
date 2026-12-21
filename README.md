# HTR-MB fine-tuning on RxHandBD

Fine-tune **HTR-MB** (ResNet patch embedding, bidirectional Mamba-2 blocks, BiLSTM head, CTC loss) on **RxHandBD**
(handwritten prescription words, Bangladesh), with a pluggable pre-processing stage so that different pre-processing
techniques can be compared under identical training conditions. The same pilot and pre-processing sweep can also be run
on **Doctor's Handwritten Prescription BD** (`--dataset docbd`) and compared side by side with RxHandBD.
Built for a master's thesis on pre-processing for medical
handwriting recognition; it runs on an RTX 5090 (the intended lab machine), on a 4 GB laptop GPU, on Google Colab, or on the CPU (very slowly, for testing only).

* Model: HTR-MB, Botti et al., *Pattern Recognition* 182 (2027) 114858, code at <https://github.com/FilippoBotti/HTR-MB>.
* Data: RxHandBD, Zenodo record [18478741](https://zenodo.org/records/18478741) (MIT licence).
* Second dataset: Doctor's Handwritten Prescription BD, Mia et al., 2024; Mendeley Data v2 [`zjjtptvn6f`](https://data.mendeley.com/datasets/zjjtptvn6f/2) (DOI [10.17632/zjjtptvn6f.2](https://doi.org/10.17632/zjjtptvn6f.2)), also on Kaggle [`mamun1113/doctors-handwritten-prescription-bd-dataset`](https://www.kaggle.com/datasets/mamun1113/doctors-handwritten-prescription-bd-dataset).
* Licences and what is (not) copied from upstream: see [`NOTICE.md`](NOTICE.md). **Please cite both papers/datasets.**

## 1. What you get

| File | Purpose |
|---|---|
| `train.py` | Fine-tune from a pretrained checkpoint (or train from scratch): partial checkpoint loading with a re-initialised output layer, AMP, gradient accumulation, optional gradient checkpointing, EMA, checkpoint/resume, CER/WER validation, early stopping |
| `evaluate.py` | CER/WER on the test split (overall, labels seen / not seen in training) and a predictions CSV |
| `infer.py` | Recognise one image or a folder of images |
| `htrmb_ft/` | Library: `model.py` (HTR-MB), `mamba2.py` (Mamba-2 backends), `data.py`, `preprocess.py`, `augment.py`, `metrics.py`, ... |
| `configs/*.yaml` | `default.yaml`, `rtx5090_32gb.yaml`, `gtx1050_4gb.yaml`, `colab_t4.yaml` |
| `scripts/download_rxhandbd.py` | Downloads and MD5-checks the dataset from Zenodo |
| `scripts/prepare_docbd.py` | Cleans Doctor's Handwritten Prescription BD (deduplicates, drops conflicting labels, writes a JSON report) |
| `scripts/preview_preprocessing.py` | Contact sheet of the same words under several pre-processing chains (thesis figure) |
| `scripts/make_synthetic_dataset.py` | Tiny fake dataset in the RxHandBD layout, for smoke tests |
| `scripts/make_synthetic_docbd.py` | Tiny fake dataset in the DocBD layout, for smoke tests |
| `scripts/verify_against_upstream.py` | Proves numerically that `htrmb_ft.model` equals the upstream model |
| `scripts/check_gpu.py` | Prints the driver, the torch CUDA build, `get_arch_list()`, and a mamba-ssm smoke test |
| `scripts/sweep.py` | Pre-processing sweep: train + evaluate every method/chain x seed, then one comparison table (section 6.2) |
| `scripts/compare_sweeps.py` | Side-by-side RxHandBD vs DocBD table from the two `sweep_summary.csv` files (section 6.4) |
| `tests/` | `pytest` suite (metrics, data, label-disjoint split, sweep tables, pre-processing, model, DocBD dedup / RGBA loading, end-to-end train/resume/evaluate/infer) |

## 2. The dataset (what is verified, and the assumptions)

Verified on the downloaded `RxHandBD.zip` (MD5 `c096859fcccb33655edaf34e4c1e7a06`, as listed on Zenodo):

* Layout after unzipping: `Train_Label.csv`, `Test_Labels.csv`, `Train_Set/`, `Test_Set/`. The CSVs have two columns, `Images,Text`
  (for example `P1116.jpg,Dexter`). Note that the Zenodo description calls them `train_labels.csv` / `test_labels.csv`; the files themselves use the names above.
  The loader finds the CSVs case-insensitively anywhere below `--data-root`.
* 4,463 training and 1,115 test images (5,578 in total, the official 80/20 split), every image a **128 x 128 greyscale JPEG** of a handwritten word or short phrase (572 of the 4,463 training labels and 112 of the 1,115 test labels contain a space, e.g. `Clavusef sw`);
  the crop has been stretched to a square, so the default input mode (`--resize-mode stretch`) resizes it to 256 x 64.
* Training labels use 68 distinct characters; the test labels use 59, of which one (`?`) never occurs in the training labels. About half of the test
  transcriptions (50.0 %) also occur among the training transcriptions, so `evaluate.py` reports results for *seen* and *unseen* labels separately.
* 32 training labels contain irregular whitespace; labels are whitespace-normalised (`" ".join(text.split())`), as HTR-MB's own label reader does.
* Case is kept (`Napa` and `napa` are different labels).

Choices made by this project (there is no official validation split): the official split is used as the **test** set; the **validation** set is about 10 % of the training images (`--val-fraction`),
held out **by label** by default (`--val-split label`: no validation word occurs in training; see section 6.1). The character set is built from the
*training* labels (not the test labels), so a test character such as `?` can never be predicted and counts as an error.

### 2.1 Doctor's Handwritten Prescription BD (`--dataset docbd`)

Mia et al., 2024: 4,680 PNG word images of 78 Latin-script medicine names, official 60/20/20 split (3,120 / 780 / 780).
The raw extracted archive has this layout:

```
Dataset/Training/training_words/*.png
Dataset/Training/training_labels.csv          # columns IMAGE,MEDICINE_NAME,GENERIC_NAME
Dataset/Validation/validation_words/*.png
Dataset/Validation/validation_labels.csv
Dataset/Testing/testing_words/*.png
Dataset/Testing/testing_labels.csv
```

`MEDICINE_NAME` is the recognition target (same task as RxHandBD's medicine-name words). Images keep their natural aspect
ratio (median about 157 x 54 px) and some PNGs have an alpha channel. The raw release also contains exact duplicate
images, including copies that leak across train/val/test and a few duplicate groups whose `MEDICINE_NAME` labels disagree.
**Always run the preparation script before training**; it never writes into the raw folder.

```bash
# download Dataset.zip from Mendeley Data v2 (zjjtptvn6f) or the Kaggle mirror, then unzip it
python scripts/prepare_docbd.py --raw path/to/Dataset --out data/DoctorsHandwrittenPrescriptionBD
```

Cleaning rules (deterministic):

* SHA-256 of the raw PNG bytes identifies exact duplicates.
* If a duplicate group has more than one `MEDICINE_NAME`, **every** image in that group is dropped.
* Remaining identical images are kept once. If copies sit in more than one split, the test copy is kept, otherwise the
  validation copy, otherwise the training copy, so the cleaned train/val/test sets share no image.
* Before/after counts, the number of conflicting groups, and the number of cross-split leaks removed are printed and
  written to `data/DoctorsHandwrittenPrescriptionBD/prepare_report.json`.

The prepared folder keeps the same Training/Validation/Testing layout, plus `dataset.json`. Training refuses a raw
`Dataset/` tree that has not been prepared.

Validation options for DocBD:

* `--val-split label` (default, same as RxHandBD): the cleaned official train and validation images are pooled, then a
  label-disjoint validation set is held out (`--val-fraction`, default 10 %). The cleaned official test set stays held out.
* `--val-split official`: use the cleaned official train / validation / test folders as they are.
* `--val-split random`: same pool as `label`, but an image-level random validation split.

PNG alpha is composited onto white before greyscale conversion. Pre-processing then runs on that greyscale image at the
original resolution, and the result is resized to the HTR-MB input (height 64, default width 256), exactly as for RxHandBD.
The default `--resize-mode stretch` is unchanged so the two datasets can be swept with the same command; `--resize-mode keep_aspect`
is available if you want HTR-MB's aspect-preserving pad on DocBD's non-square crops.

Pilot and sweep (same flags as RxHandBD, plus `--dataset docbd`):

```bash
python train.py --dataset docbd --config configs/rtx5090_32gb.yaml --pretrained checkpoints/iam.pth --preprocess none
python evaluate.py --checkpoint runs/ft_docbd_none_w256_vlabel_s123/best.pth

# cleaned official validation folder instead of the label-disjoint split
python train.py --dataset docbd --val-split official --config configs/rtx5090_32gb.yaml --pretrained checkpoints/iam.pth --preprocess none
python evaluate.py --checkpoint runs/ft_docbd_none_w256_vofficial_s123/best.pth

python scripts/sweep.py --dataset docbd --config configs/rtx5090_32gb.yaml --pretrained checkpoints/iam.pth
# tables land in results/docbd/; run folders in runs/sweep_docbd/

# after both sweeps have finished:
python scripts/compare_sweeps.py
```

`--dataset docbd` switches the default data root to `data/DoctorsHandwrittenPrescriptionBD` and the CSV columns to
`IMAGE` / `MEDICINE_NAME`, even when a YAML config still lists the RxHandBD paths. Pass `--data-root` to override.
RxHandBD commands, defaults and run-folder names are unchanged (`--dataset rxhandbd` is the default).

## 3. Install uv

[uv](https://docs.astral.sh/uv/) is Astral's fast Python package and environment manager.

| System | Command |
|---|---|
| Linux / macOS | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Windows (PowerShell) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` or `winget install --id=astral-sh.uv -e` |
| Any (already have Python) | `pip install uv` or `pipx install uv` |

Open a new terminal afterwards and check `uv --version`.

## 4. Create the environment

"Ubuntu 26" is not an official version name. In 2026 the LTS is **Ubuntu 26.04 LTS** (Resolute Raccoon, released 23 April 2026; 26.04.1 followed on 27 August 2026). **Ubuntu 26.10** (Stonking Stingray, released 15 October 2026) also exists. Check yours with `lsb_release -a`. The steps below are written for 26.04 LTS on an RTX 5090 and also work on 26.10.

Both 26.04 and 26.10 ship **Python 3.14** as the system `python3` (3.14.3 in the 26.04 repositories; 3.14.7 in 26.10, from packages.ubuntu.com). That does not matter: `uv venv --python 3.12` downloads its own 3.12 interpreter and ignores the distro default. 3.12 is the version this project was tested with. Official torch 2.14.1 and 2.15.0 wheels also exist for 3.14 (`cp314`) if you prefer `uv venv --python 3.14`.

### Which PyTorch CUDA index? (verified 27 November 2026)

The RTX 5090 is Blackwell, compute capability **12.0** (`sm_120`) — [NVIDIA's CUDA GPU list](https://developer.nvidia.com/cuda-gpus). Blackwell 12.0 first appears in **CUDA 12.8**. A `cu126` wheel will typically report `cuda.is_available() == True` and then fail at the first kernel with "no kernel image is available for execution on the device".

PyTorch staff (ptrblck, [discuss.pytorch.org, 6 August 2025](https://discuss.pytorch.org/t/pytorch-support-for-sm-120/222119)): install a stable or nightly binary **built with CUDA 12.8 or newer**. Indexes and wheels checked on `download.pytorch.org` on 27 November 2026; architecture coverage from PyTorch's `RELEASE.md`:

| Index | Wheels seen for Linux x86_64 / cp312 | Official architecture notes | Use on an RTX 5090? |
|---|---|---|---|
| `cu132` | 2.12.0–**2.15.0** (2.15.0 also has `cp314`) | 2.15 `RELEASE.md`: CUDA 13.2.2 covers Blackwell (10.0, 12.0), SASS. 2.14.1 tag `RELEASE.md`: CUDA 13.2.1 covers Blackwell (10.0, 12.0+PTX) | **Yes — recommended** if `nvidia-smi` reports CUDA 13.2 or newer (driver ≥ 595.45.04; see below) |
| `cu130` | 2.9.0–**2.14.1** | 2.14.1 tag `RELEASE.md`: CUDA 13.0.2 covers Blackwell (10.0, 12.0+PTX) on Linux | **Yes** if the driver reports CUDA 13.0 or 13.1 (driver ≥ 580.65 for CUDA 13.0 GA) |
| `cu129` | 2.8.0–2.13.0 | No architecture row in the 2.14/2.15 `RELEASE.md` (those releases dropped 12.9) | Likely yes (CUDA 12.9 > 12.8); confirm with `get_arch_list()` |
| `cu128` | 2.7.0–2.11.0 | First CUDA release with Blackwell; no 2.14/2.15 `cu128` wheels | Yes according to PyTorch staff, on older torch only; confirm with `get_arch_list()` |
| `cu134` | **2.15.0** only | 2.15 experimental CUDA 13.4.3, also lists Blackwell 12.0 | Yes, if you deliberately want the experimental build |
| `cu126` | up to **2.14.1** | 2.14.1 tag `RELEASE.md`: CUDA 12.6.3 is Maxwell–Hopper (5.0–9.0). **No Blackwell** | **No** |
| `cpu` | (CPU wheels) | — | Smoke tests only |

The current stable PyTorch on PyPI (27 November 2026) is **2.15.0**. The official Get Started page maps Linux "CUDA" to a plain `pip3 install torch torchvision` (the PyPI default, whose stable CUDA for 2.15 is 13.2) and offers `cu134` as the other Linux CUDA option. Prefer an **explicit index** so a later default wheel cannot silently change CUDA versions. NVIDIA driver minima, from the [CUDA Toolkit release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) (Linux x86_64): CUDA 12.8 GA ≥ **570.26**; 12.9 GA ≥ **575.51.03**; 13.0 GA ≥ **580.65**; 13.2 GA ≥ **595.45.04**. CUDA 13.x applications can run on drivers ≥ 580 under NVIDIA's minor-version compatibility, with a limited feature set; matching the index to the `CUDA Version` in `nvidia-smi` is the safer choice.

**Older GPUs:** a GTX 1050 (Pascal, `sm_61`) needs **`cu126`** — later indexes in the 2.14/2.15 tables have dropped Pascal. Turing / Ampere / Ada cards (T4, RTX 20/30/40) run on `cu126` and on `cu130`/`cu132` (2.14+ `cu130`/`cu132` start at Turing 7.5, so they still cover those cards).

### Complete setup: Ubuntu 26.04 LTS + RTX 5090 (32 GB)

```bash
# 0) Driver. The top-right "CUDA Version" in nvidia-smi is the newest CUDA this driver can run, not a toolkit you installed.
nvidia-smi
# Expect: GPU name "GeForce RTX 5090". For the recommended cu132 wheel, Driver Version should be >= 595.45.04
# and "CUDA Version" 13.2 or newer. If the driver is 580–594, use cu130 instead of cu132 (see the table).
# If "CUDA Version" is 12.6 or older, update the driver from NVIDIA (or ubuntu-drivers) before continuing.
# A CUDA *toolkit* (nvcc) is not needed for PyTorch itself, nor for the recommended Mamba-2 install below.

# 1) uv (skip if `uv --version` already works)
curl -LsSf https://astral.sh/uv/install.sh | sh
# then open a new terminal, or: source "$HOME/.local/bin/env"

# 2) project environment. uv fetches its own Python 3.12; the Ubuntu 3.14 system interpreter is not used.
cd htr_mb_rxhandbd_finetune
uv venv --python 3.12
source .venv/bin/activate

# 3) PyTorch FIRST, from the CUDA 13.2 index (current stable 2.15.0 includes sm_120).
#    If nvidia-smi reported CUDA 13.0 / 13.1 only, use cu130 instead of cu132.
uv pip install torch --index-url https://download.pytorch.org/whl/cu132

# 4) the rest of this project
uv pip install -r requirements.txt

# 5) confirm the wheel actually contains sm_120, then a real kernel
python scripts/check_gpu.py
# equivalent one-liner:
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); print(torch.cuda.get_arch_list())"
# You want: CUDA 13.2 (or 13.0 on a cu130 wheel), device capability (12, 0), and 'sm_120' in get_arch_list().

# 6) Nothing else is needed. Without mamba-ssm, --mamba-backend auto uses the pure-PyTorch Mamba-2 backend
#    and prints "[mamba] using the pure-PyTorch backend (...)". That is the normal, supported set-up.
```

**Optional: the official mamba-ssm kernels (faster).** Skip this unless you want the speed. PyPI's `mamba-ssm` 2.3.2.post1 is a source tarball, so installing it compiles CUDA code, and that needs a CUDA **toolkit** (`nvcc`), not just the driver. For an RTX 50-series card, `nvcc` must be **12.8 or newer** (the first CUDA with `sm_120`), and its major version should match `torch.version.cuda` (13 for a `cu132`/`cu130` wheel).

> **Do not use `MAMBA_SKIP_CUDA_BUILD=TRUE`.** An earlier version of this README recommended it. It installs, but `mamba_ssm` 2.3.2.post1 still imports the `selective_scan_cuda` extension at `import mamba_ssm`, so it then fails with `ModuleNotFoundError: No module named 'selective_scan_cuda'` and the run falls back to pure PyTorch. If you installed it that way, remove it first: `uv pip uninstall mamba-ssm`.

```bash
nvcc --version                                     # must say release 12.8 or newer (13.x for a cu132 torch)
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"   # folder that contains bin/nvcc
export TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=8      # RTX 5090 = sm_120 only (faster compile); limit nvcc RAM use
export MAMBA_FORCE_BUILD=TRUE                      # never reuse a cached GitHub wheel built without sm_120
uv pip install mamba-ssm==2.3.2.post1 --no-build-isolation --no-cache
python scripts/check_gpu.py                        # want: mamba_ssm usable: True
```

If `nvcc` is missing or older than 12.8, install a CUDA 13.x toolkit from NVIDIA first, or simply keep the pure-PyTorch backend. `requirements-mamba-cuda.txt` contains the same steps (`uv pip install -r requirements-mamba-cuda.txt --no-build-isolation --no-cache` after the `export` lines).

`--no-build-isolation` is required so the build sees the CUDA torch you just installed, rather than pip downloading a CPU torch into an isolated build environment; `--no-cache` stops uv reusing a broken build from an earlier attempt. If the build fails, leave it; training still works with the pure-PyTorch backend. To compile `causal-conv1d` as well (optional fused path), you need a CUDA **toolkit** whose major version matches `torch.version.cuda` (13 for a `cu132`/`cu130` wheel) and is at least 12.8 (the published `causal-conv1d` 1.7.0 `setup.py` already emits `sm_120` when `nvcc` is 12.8 or newer; you do not edit `setup.py`). Then:

```bash
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"   # directory that contains bin/nvcc
export TORCH_CUDA_ARCH_LIST=12.0                     # RTX 5090 only; faster compile
export MAX_JOBS=8                                    # limit RAM used by parallel nvcc
export CAUSAL_CONV1D_FORCE_BUILD=TRUE                # do not use a cached wheel built without sm_120
uv pip install causal-conv1d --no-build-isolation
```


Train, evaluate and infer on this machine:

```bash
python scripts/download_rxhandbd.py
# place the official IAM checkpoint at checkpoints/iam.pth  (see section 5)
python train.py --config configs/rtx5090_32gb.yaml --pretrained checkpoints/iam.pth --preprocess none
python evaluate.py --checkpoint runs/ft_none_w256_vlabel_s123/best.pth

# the thesis comparison: every pre-processing method x 3 seeds, one table at the end (section 6.2)
python scripts/sweep.py --config configs/rtx5090_32gb.yaml --pretrained checkpoints/iam.pth
# the same sweep on Doctor's Handwritten Prescription BD, then a side-by-side table (sections 2.1 and 6.4)
# python scripts/prepare_docbd.py --raw path/to/Dataset
# python scripts/sweep.py --dataset docbd --config configs/rtx5090_32gb.yaml --pretrained checkpoints/iam.pth
# python scripts/compare_sweeps.py

python infer.py --checkpoint runs/ft_none_w256_vlabel_s123/best.pth --input some_word.jpg
```

`configs/rtx5090_32gb.yaml` uses batch 64 (no accumulation), **bf16 AMP** (no GradScaler; Blackwell supports it), no gradient checkpointing, 8 data-loader workers, and `--mamba-backend auto`. On the lab RTX 5090 (Ubuntu 26.04, torch 2.15.0+cu132, pure-PyTorch backend) one fine-tuning run took about **3.5 minutes** (early stopping after 38 of 40 epochs) with a peak of **6.6 GB** GPU memory, so `--batch-size 128` would also fit (not measured).

### Generic environment (other machines)

```bash
cd htr_mb_rxhandbd_finetune
uv venv --python 3.12
source .venv/bin/activate            # Linux / macOS / WSL2
# .venv\Scripts\Activate.ps1         # Windows PowerShell
# .venv\Scripts\activate.bat         # Windows cmd.exe

# PyTorch FIRST — pick ONE line
uv pip install torch --index-url https://download.pytorch.org/whl/cu132     # RTX 50-series / recent drivers (see table)
# uv pip install torch --index-url https://download.pytorch.org/whl/cu130  # driver reports CUDA 13.0 / 13.1
# uv pip install torch --index-url https://download.pytorch.org/whl/cu126  # GTX 1050 (Pascal) and other pre-Blackwell cards
# uv pip install torch --index-url https://download.pytorch.org/whl/cpu    # no GPU (smoke tests only)

uv pip install -r requirements.txt
python scripts/check_gpu.py   # or the one-liner in the 5090 section
```

`uv pip install -r requirements.txt` alone would install whatever torch is currently on PyPI, which may be a CUDA 13.2 wheel that an older GPU cannot run. Installing from an explicit index first avoids that.

### The Mamba-2 backends

HTR-MB's blocks are built on Mamba-2. This project provides two interchangeable implementations with identical parameter names, so the same checkpoint works with either:

| `--mamba-backend` | What | Needs | Speed / memory |
|---|---|---|---|
| `torch` | Pure-PyTorch Mamba-2 (`htrmb_ft/mamba2.py`) | Nothing extra; Linux, Windows, macOS, CPU, any GPU incl. Pascal | Slower, more memory |
| `mamba_ssm` | Official `mamba_ssm` Triton kernels | **Linux** (or WSL2), NVIDIA GPU with compute capability **>= 7.0**, `mamba-ssm` installed | Faster, less memory |
| `auto` (default) | `mamba_ssm` if importable **and** a short GPU smoke test succeeds, otherwise `torch` (the reason is printed) | | |

On a GTX 1050 (compute capability 6.1) the Triton kernels are not usable, even under WSL2; leave `--mamba-backend auto` and it will fall back. On Windows, `mamba-ssm` is documented as Linux-only, so use the fallback or install under **WSL2** (NVIDIA Windows driver on the host, Linux steps inside Ubuntu).

## 5. Get the data and the pretrained checkpoint

```bash
python scripts/download_rxhandbd.py            # -> data/RxHandBD/  (MD5-checked, ~32 MB)
```
If the download is blocked, fetch `RxHandBD.zip` ("AI Compatible Data") from <https://zenodo.org/records/18478741> and unzip it into `data/RxHandBD/`. Expected result:

```
data/RxHandBD/
  Train_Label.csv    Test_Labels.csv
  Train_Set/  P1116.jpg ...  (4,463 images)
  Test_Set/   ...            (1,115 images)
```
(An extra top-level folder from the zip is fine; any other location works with `--data-root`, or `--train-csv --train-dir --test-csv --test-dir`.)

**Pretrained checkpoint.** Put your IAM checkpoint at `checkpoints/iam.pth`. The official checkpoints are linked from the HTR-MB README (a SharePoint folder with the IAM, READ2016 and LAM models).
The loader accepts the official layout (`state_dict_ema`, else `model`; a `module.` prefix is stripped). What happens when you pass `--pretrained`:

* every tensor whose name and shape match is copied (ResNet, BiMamba blocks, BiLSTM: 211 of the model's 214 tensors);
* `head.fc` (the CTC output layer) is **re-initialised**, because RxHandBD has a different character set than IAM; only the blank row (class 0) is copied;
* `pos_embed` is a fixed sine-cosine table and is regenerated for the chosen `--img-width` (the IAM model used width 512, the default here is 256);
* if the checkpoint does not fit the architecture (wrong `--depth`, wrong head), training stops with a message instead of silently training on a half-random model (override: `--allow-partial`).

`--head-init align` (experimental) additionally tries to copy output rows for characters that the IAM model reliably produces on these images. It is off by default; it prints its statistics so you can judge whether it did anything useful.

## 6. Train, evaluate, infer

```bash
# RTX 5090 (32 GB): batch 64, bf16, no gradient checkpointing
python train.py --config configs/rtx5090_32gb.yaml --pretrained checkpoints/iam.pth --preprocess none

# 4 GB GPU (GTX 1050 Mobile): micro-batch 4 x 16 accumulation = effective batch 64, gradient checkpointing, no AMP
python train.py --config configs/gtx1050_4gb.yaml --pretrained checkpoints/iam.pth --preprocess none

# one method by hand (each run gets its own folder under runs/); for the full comparison use scripts/sweep.py (6.2)
python train.py --config configs/rtx5090_32gb.yaml --pretrained checkpoints/iam.pth --preprocess clahe

# test-set CER/WER + predictions CSV + test_metrics.json
python evaluate.py --checkpoint runs/ft_clahe_w256_vlabel_s123/best.pth

# one image or a whole folder (pre-processing is taken from the checkpoint)
python infer.py --checkpoint runs/ft_clahe_w256_vlabel_s123/best.pth --input some_word.jpg
python infer.py --checkpoint runs/ft_clahe_w256_vlabel_s123/best.pth --input some_folder/ --output predictions.csv
```

Run folders are named `<ft|scratch>_<method>_w<width>_v<split>_s<seed>`, e.g. `ft_clahe-deskew_w256_vlabel_s123` (`+` becomes `-`). DocBD runs insert the dataset id: `ft_docbd_clahe-deskew_w256_vlabel_s123`. Runs made before the label split (e.g. `runs/ft_none_w256_s123`) keep their old names and are not touched.

`--max-train-samples N` is a debugging switch (the character set is then built from those N images only). Run `python train.py --help` for every option. Settings can come from a YAML file (`--config`), and the command line overrides the file. Each run writes to
`runs/<run-name>/`: `best.pth` (validated weights, ~340 MB, used by `evaluate.py`/`infer.py`), `last.pth` (full resume state, ~1.3 GB), `history.csv`,
`training_curves.png`, `train.log`, `config.yaml`, `charset.json`, `split_info.json` (train/val image and label counts, overlap), `val_files.txt` (the validation images), `train_summary.json`; `evaluate.py` adds `test_predictions.csv` and `test_metrics.json` (machine-readable CER/WER/exact match for all, seen and unseen labels, plus checkpoint epoch, validation CER, seed and split).

**Resume.** If training stops (Ctrl-C, closed laptop, Colab disconnect), run the same command again: it continues from `last.pth` at the next epoch. If you change a setting that
affects training, it refuses and tells you what differs (`--no-resume` restarts and overwrites that run folder). An interrupted epoch restarts from its beginning; random-number-generator state is not restored, so a resumed run is not bit-identical to an uninterrupted one.

**Metrics.** CER = total character edit distance / total reference characters; WER = total word edit distance / total reference words (whitespace tokens); both in per cent, corpus level.
Most RxHandBD labels are single words (about 13 % contain a space), so WER is close to 100 - exact-match accuracy. These are **not** directly comparable with HTR-MB's published IAM/READ2016/LAM figures (line-level datasets, different protocol).

### 6.1 Validation split: label-disjoint by default

The first version of this package held out a **random** 10 % of the training images for validation. RxHandBD repeats medicine names a lot, so most of those validation words were also in the training images: with seed 123, **374 of the 446** validation images (84 %) had a word that also occurs in training. Validation CER therefore measured mostly memorised words, while half of the official test set consists of words never seen in training. That is why the first RTX 5090 run reported **validation CER 9.12 %** but **test CER 28.03 %** (seen words 24.30 %, unseen words 31.20 %). Treat validation numbers from random-split runs as **optimistic**; the test CER is the number to report.

Now the default is `--val-split label` (also `val_split: label` in every config):

* images are grouped by their label (whitespace-normalised and case-folded, so `Napa` and `NAPA` are one group);
* whole groups are held out, in an order fixed by the split seed, until validation reaches about `--val-fraction` of the images (groups are only added while they fit, so it never overshoots; on RxHandBD it lands at 446 images = 10.0 %);
* no validation label occurs in training, and the script checks this and stops if it ever did not hold.

The log shows the result, for example (real RxHandBD, seed 123):

```
validation split: train 4017 images / 1139 unique labels | val 446 images / 138 unique labels (10.0% of images) | labels in both: 0
label-disjoint check passed: no validation label occurs in the training images
```

and the same numbers are saved in `split_info.json`, with the list of validation images in `val_files.txt`. The split seed is `--seed` unless you pass `--split-seed N` (then every training seed uses the same validation images). The validation images are still official *training* images; the test set is never used for model selection.

`--val-split random` reproduces the old behaviour (`by_label` is accepted as an old name for `label`). Early stopping and `best.pth` now pick the epoch that generalises best to unseen words, so expect validation CER to be higher than before and closer to test CER; that is the point. `evaluate.py` rebuilds the exact split from the checkpoint, so its *seen*/*unseen* test groups refer to the images the model was actually trained on.

### 6.2 Pre-processing sweep (`scripts/sweep.py`)

One command trains and evaluates every pre-processing method under identical settings, with several seeds, and builds the comparison table. On the RTX 5090:

```bash
cd ~/Documents/htr_mb_rxhandbd_finetune && source .venv/bin/activate
python scripts/sweep.py --dry-run --config configs/rtx5090_32gb.yaml --pretrained checkpoints/iam.pth   # show the plan only
python scripts/sweep.py --config configs/rtx5090_32gb.yaml --pretrained checkpoints/iam.pth
```

Defaults: the 10 single methods `none normalise clahe denoise median sharpen otsu adaptive sauvola deskew`, plus the chains `clahe+deskew denoise+clahe clahe+sauvola`, times the seeds `123 456 789`, label-disjoint validation: **13 x 3 = 39 runs**. At about 3.5 minutes of training plus well under a minute of caching and test evaluation per run, expect roughly **2.5 to 3 hours** on the 5090 (runs that stop early are quicker, runs that train all 40 epochs a little slower).

Useful options (anything the sweep does not know, such as `--config`, `--pretrained`, `--epochs`, `--batch-size`, is passed to `train.py` unchanged):

| Option | Effect |
|---|---|
| `--methods none clahe otsu` | only these methods or chains (replaces the default list) |
| `--chains clahe+deskew median+otsu` | extra chains added after `--methods`; `--chains` with nothing after it adds none |
| `--seeds 123 456 789 1011 1213` | seeds (more seeds = tighter standard deviations) |
| `--val-split random` | the old, optimistic validation split |
| `--val-split official` | DocBD only: cleaned official validation folder |
| `--dataset docbd` | run the same sweep on prepared Doctor's Handwritten Prescription BD (`runs/sweep_docbd`, `results/docbd`) |
| `--out-dir runs/sweep` / `--results-dir results` | where the run folders and the tables go (defaults shown) |
| `--dry-run` | print every planned run with its status and the exact commands; run and write nothing |
| `--collect-only` | rebuild the tables from existing run folders without training |
| `--keep-last` | keep each finished run's `last.pth` (1.3 GB); by default it is deleted once the run is trained **and** evaluated (`best.pth` is always kept) |
| `--stop-on-error` | stop at the first failure instead of carrying on |

It is safe to stop and restart: run the same command again and finished runs are skipped, an interrupted run continues from its `last.pth`, and failed runs are retried (`--no-retry-failed` to skip them). A failing run does not stop the sweep; it is marked `failed` with the reason in the table, and its console output is in `results/logs/<run>.log`.

Outputs (tables are rewritten after every run, so you can look at them while the sweep is going):

* `runs/sweep/ft_<method>_w256_vlabel_s<seed>/`: the usual run folder (`best.pth`, `train.log`, `test_metrics.json`, `test_predictions.csv`, ...).
* `results/sweep_runs.csv`: one row per method and seed: status, test CER / WER / exact match for all, seen and unseen words, best epoch, epochs run, validation CER/WER, training and wall-clock minutes.
* `results/sweep_summary.csv` and `results/sweep_summary.md`: one row per method, **mean ± sample standard deviation over seeds**, sorted by mean test CER (best first). The Markdown file has this layout (placeholders, not results):

```
| # | method | runs | test CER % | test WER % | exact match % | seen CER % | unseen CER % | val CER % | best epoch | train min |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `<method>` | 3/3 | xx.xx ± x.xx | xx.xx ± x.xx | xx.xx ± x.xx | xx.xx ± x.xx | xx.xx ± x.xx | xx.xx ± x.xx | xx.x ± x.x | x.x ± x.x |
```

For the thesis: report test CER (mean ± SD over seeds) as the main figure, with the seen/unseen columns showing whether a method helps on new words or only on familiar ones. With only 3 seeds, differences smaller than about one standard deviation should not be called improvements; a paired test per seed, or more seeds, is the safer basis for that claim.

### 6.4 Comparing RxHandBD and DocBD sweeps

After both sweeps have written their summaries:

```bash
python scripts/sweep.py --config configs/rtx5090_32gb.yaml --pretrained checkpoints/iam.pth
python scripts/sweep.py --dataset docbd --config configs/rtx5090_32gb.yaml --pretrained checkpoints/iam.pth
python scripts/compare_sweeps.py \
    --rxhandbd results/sweep_summary.csv \
    --docbd results/docbd/sweep_summary.csv
```

This writes `results/compare_rxhandbd_docbd.csv` and `results/compare_rxhandbd_docbd.md`: one row per pre-processing
method, with mean ± SD test CER / WER / unseen CER on each dataset and the DocBD−RxHandBD test-CER difference.
Absolute CER is not a claim that one dataset is harder in isolation: the test sets, image sizes and label vocabularies differ.
Keep `--resize-mode`, `--img-width`, seeds and `--val-split` the same on both sweeps if you want the pre-processing comparison to stay aligned.

### 6.3 Pre-processing choices (`--preprocess`)

Chains are joined with `+`; parameters follow a colon and are separated by `;`, e.g. `"clahe:clip=3;grid=4+otsu"`.
They are applied to the original 128 x 128 greyscale image, *before* resizing, and cached once, so they cost nothing per epoch.

| Name | Operation |
|---|---|
| `none` (`gray`) | greyscale only (the network always takes one channel) |
| `normalise` | 1-99 percentile contrast stretch |
| `clahe` | contrast-limited adaptive histogram equalisation (`clip=2.0`, `grid=8`) |
| `denoise` | bilateral filter |
| `median` | median blur |
| `sharpen` | unsharp mask |
| `otsu` (`binarise`) | global Otsu threshold (output 0/255) |
| `adaptive` | local Gaussian adaptive threshold |
| `sauvola` | Sauvola local threshold (`window=25`, `k=0.2`) |
| `deskew` | rotation (+-10 deg search) that maximises the sharpness of the horizontal ink profile |

Add your own: write a Python file with `from htrmb_ft.preprocess import register` and `@register("mine") def mine(gray): ...` (uint8 HxW in and out), then pass `--preprocess-module my.py --preprocess mine`.
See the effect with `python scripts/preview_preprocessing.py --methods none clahe otsu sauvola deskew`. Fair comparisons: keep the seed, the split, the epochs and `--augment` fixed and change only `--preprocess` (`scripts/sweep.py` does exactly that). Binarised inputs go through the same photometric augmentation (a limitation worth mentioning if you compare binarisation with `--augment` on and off).

## 7. Tips

### 4 GB VRAM (GTX 1050 Mobile)

* Use `configs/gtx1050_4gb.yaml`: batch 4 x 16 accumulation, gradient checkpointing, fp32 (Pascal has no tensor cores, so fp16 brings no speed-up), pure-PyTorch Mamba-2.
* Static memory is large for a small card: the model has 84.2 M trainable parameters = 337 MB in fp32 for the weights, the same for the gradients, 674 MB for AdamW's two moment buffers and 337 MB for the EMA copy, about **1.7 GB** before any activations
  (this is arithmetic, not a measurement). `--no-ema` saves 337 MB (validation then uses the raw weights).
* If you still get `CUDA out of memory`: `--batch-size 2 --accum-steps 32`, keep `--grad-checkpoint`, close browsers (hardware acceleration) and other GPU users, use `--num-workers 0`. The script prints the peak GPU memory every epoch so you can tune the micro-batch.
* Plug the laptop in and use a cooling pad; epochs are saved, so stopping is safe. `--save-last-every 2` halves the 1.3 GB writes.
* `--freeze-backbone-epochs N` trains only the BiLSTM head for the first N epochs (a cheap warm-up for the re-initialised output layer).
* I could not test on a GTX 1050: I have no GPU on the machine used to build this. The speed and memory behaviour on your card are unknown until you run it.

### RTX 5090 (32 GB)

* Use `configs/rtx5090_32gb.yaml`. Measured on the lab card with the pure-PyTorch backend: peak 6.6 GB GPU memory at batch 64, width 256, bf16, and about 5 s per epoch.
* Close other GPU programs before a long sweep (`nvidia-smi` lists them); another process holding a few GB is harmless at 6.6 GB per run, but it does slow training down.
* `--amp bf16` does not use a GradScaler (unlike fp16). `--amp auto` on compute capability >= 8.0 also selects bf16.
* If `mamba-ssm` is installed and its smoke test passes, `--mamba-backend auto` uses it; otherwise it prints the reason and uses the pure-PyTorch backend. The two backends share parameter names, so a checkpoint can be loaded with either.

### Google Colab

```python
# in a notebook cell; unzip the project into /content/htr_mb_rxhandbd_finetune first (Files panel or Drive)
%cd /content/htr_mb_rxhandbd_finetune
!pip install -q uv
!uv pip install --system -r requirements.txt            # keeps Colab's own CUDA torch
# optional official kernels: compiles CUDA code (needs nvcc); usually just skip it and use the pure-PyTorch backend
!python scripts/download_rxhandbd.py
# upload iam.pth to /content/iam.pth (Files panel) or copy it from Drive, then:
!python train.py --config configs/colab_t4.yaml --pretrained /content/iam.pth --out-dir /content/drive/MyDrive/htrmb_runs
```

Free runtimes can be recycled without warning. Point `--out-dir` at a mounted Google Drive folder so `last.pth` survives, and re-run the same command to resume.
(The Colab commands are standard but were **not** run on Colab by the author of this project.)

### Reading the output

`val CER` in the log is for the 10 % validation split (label-disjoint by default, see 6.1), evaluated with the EMA weights. Early stopping watches validation CER (`--patience`, default 15) and saves the best epoch to `best.pth`.
Look at `test_predictions.csv` (columns include `seen_label`, `confidence`) for error analysis per pre-processing method.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `Could not find the training label CSV` | Run `python scripts/download_rxhandbd.py`, or pass `--data-root` / `--train-csv`/`--train-dir` |
| DocBD: `has no dataset.json` / prepared folder not found | Unzip the raw `Dataset/` folder and run `python scripts/prepare_docbd.py --raw path/to/Dataset` |
| `--val-split official` rejected | That mode is only for DocBD. RxHandBD has no official validation split; use `label` or `random` |
| `torch.cuda.is_available()` is False, or `no kernel image is available for execution on the device` | Wrong torch build for the GPU. Run `python scripts/check_gpu.py`. An RTX 5090 needs `sm_120` in `get_arch_list()` (use `cu132` or `cu130`, never `cu126`). A GTX 1050 needs `sm_61` (use `cu126`). Update the NVIDIA driver if `nvidia-smi` reports a CUDA version older than the wheel |
| `[mamba] using the pure-PyTorch backend (...)` | Informational: `mamba-ssm` is missing, unsupported on your OS/GPU, or failed its smoke test. Training still works |
| `pip/uv` tries to build `mamba-ssm` and fails; `nvcc` not found; `Microsoft Visual C++ 14.0 or greater is required` | `mamba-ssm` is optional: `uv pip uninstall mamba-ssm` and train with the pure-PyTorch backend. To build it you need a CUDA toolkit with `nvcc` >= 12.8 on an RTX 50-series card, `TORCH_CUDA_ARCH_LIST="12.0"`, `--no-build-isolation --no-cache` (section 4). On Windows use WSL2 |
| `No module named 'selective_scan_cuda'` (in `check_gpu.py` or the `[mamba]` line) | `mamba-ssm` was installed with `MAMBA_SKIP_CUDA_BUILD=TRUE`, which does not work with 2.3.2.post1. `uv pip uninstall mamba-ssm` (training then uses pure PyTorch), or rebuild it properly as in section 4 |
| `sweep: ... failed` rows in `results/sweep_runs.csv` | Open `results/logs/<run>.log` for the error, fix it, and run the same sweep command again; only unfinished runs are repeated |
| `ModuleNotFoundError: No module named 'torch'` while building `mamba-ssm` | Install torch first and add `--no-build-isolation` |
| `RuntimeError: checkpoint does not match the model architecture` | The checkpoint was trained with another depth / head. Use the HTR-MB IAM/READ/LAM checkpoints with the defaults (`--depth 4`, BiLSTM 512 x 2), or `--allow-partial` |
| `KeyError: ... no 'head.fc.weight'` | The file is not an HTR-MB (BiMamba + BiLSTM) checkpoint |
| `X was made with different settings {...}` | `last.pth` belongs to a different configuration. Choose another `--run-name` or use `--no-resume` |
| Out of memory | See "4 GB VRAM" above |
| Very slow data loading on Windows | `--num-workers 0` (the default there); images are cached in RAM after the first pass |
| `torch.load` warnings about `weights_only` | The loader uses `weights_only=False` because official checkpoints hold non-tensor objects. Only load checkpoints you trust |

## 9. Design notes and what is verified

* **Model.** `htrmb_ft/model.py` re-implements the published configuration (`--architecture bidimamba --head_type bilstm --depth 4`, embedding 768, BiLSTM 512 x 2, patch grid (4, 64)).
  `python scripts/verify_against_upstream.py` clones upstream at commit `e68248e`, loads its state_dict into this model, and reports identical tensor names/shapes (214 tensors), identical positional embedding, identical outputs (max difference 0.0 on random input, same 84,230,470 trainable parameters at 70 classes). The check substitutes this project's Mamba-2 layer for `mamba_ssm.Mamba2` on both sides, so it validates the surrounding architecture; the Mamba-2 layer itself is tested against a plain recurrent reference (`tests/test_model.py`).
* **Input.** Height 64, width a multiple of 64 (HTR-MB's positional grid), `W/4` CTC frames: 64 frames at the default width 256 (longest training label: 18 characters; CTC needs at least 2L-1 frames in the worst case of repeated letters, i.e. 35).
* **Fine-tuning recipe (my choices, not the paper's).** AdamW (betas 0.9/0.99, weight decay 0.5 as in HTR-MB's training scripts), peak LR 1e-4 (HTR-MB's from-scratch LR is 1e-3), 2 % warm-up then cosine decay, span masking 0.4 / 8 as in HTR-MB's script, EMA 0.9999 with warm-up, gradient clipping at 1.0, effective batch 64, 40 epochs, patience 15.
  SAM, which HTR-MB's training code can use, is not implemented. Augmentation is this project's own (affine, stroke width, brightness/contrast, blur/noise), not HTR-MB's.
* **Tested (Linux, CPU, Python 3.12, torch 2.14.1+cpu; this version also with torch 2.15.0+cpu):** the pytest suite passes (metrics, charset, splits including the label-disjoint split, sweep tables, every pre-processing method, Mamba-2 vs a recurrent reference, model shapes and the 84,230,470-parameter count, partial checkpoint loading, and an end-to-end train / interrupt / resume / evaluate / infer run on a synthetic dataset);
  a real-data smoke run on the downloaded RxHandBD (training, `--head-init align`, evaluation on all 1,115 test images); `scripts/download_rxhandbd.py` on a clean folder; and a learning check: from scratch on 320 synthetic word images (CPU, 30 epochs) the validation CER fell from 100 % to about 46 % and the held-out synthetic test CER was 35.5 %, i.e. the loss/decoding/metric chain learns. This is a plumbing test, not a result. `scripts/sweep.py` was run end to end on CPU on a synthetic dataset (3 methods x 3 seeds, 1 epoch each, pure-PyTorch backend), including skipping finished runs, recording a deliberately broken run as failed and carrying on, and writing all three tables.
* **Run on the lab RTX 5090 (Ubuntu 26.04, driver 595.99.02, torch 2.15.0+cu132, `sm_120` in the build):** `configs/rtx5090_32gb.yaml` with bf16 and the pure-PyTorch backend, fine-tuning from the real `iam.pth` on the real RxHandBD with the old random validation split (`--preprocess none`, seed 123): best epoch 23, validation CER 9.12 %, test CER 28.03 % / WER 66.53 % / exact match 36.86 % (seen words 24.30 %, unseen 31.20 %), about 3.5 min, peak 6.6 GB. One run, one seed: a baseline, not a conclusion.
* **Not verified:** the `mamba_ssm` GPU path (not yet built on the 5090), fp16 with GradScaler and gradient checkpointing on a GPU, the `cu130` index, the GTX 1050 and Colab configurations, and the full sweep on the 5090 (the 39-run time estimate is extrapolated from the single 3.5-minute run).

## 10. Tests

```bash
uv pip install -r requirements-dev.txt
python -m pytest -q tests
```

`tests/test_split_sweep.py` covers the label-disjoint split (no shared label, also across upper/lower case; deterministic per seed; validation share within 2 percentage points below the target for several fractions and seeds) and the sweep tables (mean ± SD, sorting, failed runs) on fake metrics.
`tests/test_docbd.py` covers DocBD deduplication (conflicting labels dropped, cross-split duplicates removed, clean rows preserved), prepared-folder loading, official vs label-disjoint splits, and RGBA-to-greyscale compositing onto white.
