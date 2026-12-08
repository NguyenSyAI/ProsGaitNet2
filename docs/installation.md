# Installation

## Requirements

- Python 3.10 or newer (tested: 3.10.19)
- PyTorch 2.x (tested: 2.10.0, CPU build; a CUDA build is recommended for training)
- numpy, pandas, scipy, scikit-learn, matplotlib, pyyaml; gdown for the data download

## Option A: conda (recommended)

```bash
git clone https://github.com/NguyenSyAI/ProsGaitNet2.git
cd ProsGaitNet2
conda env create -f environment.yml
conda activate prosgaitnet2
```

`environment.yml` installs the CPU build of PyTorch from pip. For a GPU, replace it with the CUDA build that
matches your driver, for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121     # CUDA 12.1
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Option B: pip / venv

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Check the installation

```bash
python -m pytest tests -q
```

`tests/test_model.py` needs no data. The reproduction tests in `tests/test_reproduction.py` run when
`data/prepared_100hz` (and, for some tests, the raw data) is present, and are skipped otherwise.

## Get the data

```bash
python scripts/download_data.py
```

See [dataset.md](dataset.md) and [../data/dataset_download.md](../data/dataset_download.md).

## Notes for Windows

- The scripts work in PowerShell and Git Bash. Use `^` (cmd) or `` ` `` (PowerShell) instead of `\` for line
  continuation.
- Data fingerprints are computed with Linux line endings on every OS. The original notebooks did not do this and
  fail their integrity check on Windows; this package fixes it.
- Keep the repository on a short path (for example `C:\ProsGaitNet2`). Some result paths exceed 200 characters,
  and Windows may fail to extract or write them.
