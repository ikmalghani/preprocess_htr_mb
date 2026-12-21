# Attribution and licences

## What this project is, and is not
This project contains **no source files copied from the HTR-MB repository**. `htrmb_ft/model.py` is an independent
re-implementation of the architecture described in the HTR-MB paper, written so that its parameter names and shapes
match the published checkpoints. `scripts/verify_against_upstream.py` clones the upstream code at a pinned commit into a
temporary folder and checks that the two models give the same output; nothing from upstream is stored here.

## Sources
| Source | What was used | Licence (checked 27 Nov 2026) |
|---|---|---|
| HTR-MB, https://github.com/FilippoBotti/HTR-MB (commit `e68248e81d8436bccdc7a5daf67bddc70da8e0a5`), Botti, Bernuzzi, Fontanini, Bertozzi, Prati, *HTR-MB: Combining Mamba and BiLSTM for Handwritten Text Recognition*, Pattern Recognition 182 (2027) 114858, doi:10.1016/j.patcog.2026.114858 | Architecture and hyper-parameters (read, then re-implemented); the pretrained checkpoints you supply | **The repository has no LICENSE file** (its README says only "Please refer to the repository license"). All rights therefore remain with the authors. This project does not redistribute their code or weights. If you publish a derivative that includes upstream code or checkpoints, ask the authors for permission. **Cite their paper.** |
| HTR-VT, https://github.com/Intellindust-AI-Lab/HTR-VT (acknowledged by HTR-MB as its basis) | Design lineage only | Not checked; nothing copied |
| Mamba / Mamba-2, https://github.com/state-spaces/mamba, Dao & Gu, *Transformers are SSMs*, arXiv:2405.21060 | The chunked SSD algorithm ("minimal" listing) re-written in `htrmb_ft/mamba2.py`; optional use of the `mamba-ssm` package as a backend | Apache-2.0 (Copyright 2023 Tri Dao, Albert Gu). `mamba2.py` is a derivative work of that reference code; this notice satisfies the attribution requirement. |
| RxHandBD, Md. Masudul Islam (Bangladesh University of Business and Technology), Zenodo record 18478741, https://zenodo.org/records/18478741 | The dataset (downloaded by you, not included) | MIT (as stated on the Zenodo record). Cite the dataset record. |
| Doctor's Handwritten Prescription BD, Abdur Rahim Mia, Mohammad Abdullah-Al-Sajid Chowdhury, Abdullah Al Mamun, Aurunave Mollik Ruddra, Nawshin Tabassum Tanny, Mendeley Data v2 `zjjtptvn6f` (DOI 10.17632/zjjtptvn6f.2), also Kaggle `mamun1113/doctors-handwritten-prescription-bd-dataset`; paper: Mia et al., iCACCESS 2024, DOI 10.1109/ACCESS.2024.10499631 | The dataset (downloaded by you, not included). This repository only ships a cleaning/preparation script. | Mendeley states the dataset is free to use for educational and research purposes. Cite the paper and the Mendeley record. |
| 2-D sine-cosine positional embedding | Standard formula (Vaswani et al., 2017; as used in MAE/ViT) written from the formula, checked equal to upstream's values | n/a |

## This project's own code
Everything else is original and released under the MIT licence in `LICENSE` (edit the copyright line to suit).
