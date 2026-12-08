# Dataset download

The data are hosted on Google Drive and released under the
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. `scripts/download_data.py` reads the links
from this table.

| Key | File | Google Drive link | Size | Needed for |
|---|---|---|---|---|
| `prepared` | `prepared_100hz.zip` | <https://drive.google.com/file/d/1_mFMUxU0olJdGfzgk5d_qK9HQ_qVk2aj/view?usp=sharing> | ~65 MB | training, evaluation, inference examples |
| `raw_source` | `soft_label_healthy_dataset.zip` | <https://drive.google.com/file/d/1aHkitZIswxPwzDzetAZB0ZsQk_kUEXs3/view?usp=sharing> | ~156 MB | rebuilding `prepared_100hz` |
| `raw_target` | `prosthesis_dataset.zip` | <https://drive.google.com/file/d/1SdibHEfcKYQS0IZsbNFwTUtaf-7EDMUs/view?usp=sharing> | ~249 MB | rebuilding `prepared_100hz` |

## Automatic download

```bash
pip install gdown
python scripts/download_data.py            # prepared_100hz -> data/prepared_100hz/
python scripts/download_data.py --raw      # + raw CSVs     -> data/raw/
```

## Manual download

1. Open each link and download the ZIP file.
2. Put `prepared_100hz.zip` in `data/`, and the two raw ZIPs in `data/raw/`.
3. Run `python scripts/download_data.py --verify-only`. This extracts nothing new; it checks the fingerprints.

## Checksums of the original raw archives

These are from `prepared_100hz/manifest.json › inputs`. They identify the exact archives used in the paper.

| File | SHA-256 |
|---|---|
| `soft_label_healthy_dataset.zip` | `868cb5bcba25a6ce32b79ae8b8e6358728ec976c68d3d7450f29f9cc416fd391` |
| `prosthesis_dataset.zip` | `f04622b783fa4dd2542412a3853a0e1f96f1007ac37d40870233fea400acd233` |

If you re-zip the raw folders yourself, the ZIP checksums will differ (ZIP metadata changes). The content check
that matters is the record fingerprint of the prepared data, which `scripts/prepare_data.py` verifies.

## Rebuilding prepared_100hz from the raw data

```bash
python scripts/prepare_data.py --source data/raw/soft_label_healthy_dataset \
                               --target data/raw/prosthesis_dataset --out data/prepared_100hz
# ... Identical to the published prepared_100hz: True
```
