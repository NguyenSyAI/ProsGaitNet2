# Data

The datasets are **not stored in this repository**. Download them from Google Drive (links in
[dataset_download.md](dataset_download.md)) with:

```bash
python scripts/download_data.py          # prepared_100hz only: enough to train, evaluate and run inference
python scripts/download_data.py --raw    # also the raw CSV datasets (to rebuild prepared_100hz yourself)
```

## Expected layout after download

```
data/
├── README.md                     this file
├── dataset_download.md           Google Drive links and checksums
├── file_manifest.csv             one row per recording: participant, prosthesis, speed, raw file, prepared file
├── prepared_100hz/               ← used by all training/evaluation scripts (configs/base.yaml: data.prepared)
│   ├── manifest.json             format, channel order, labels, SHA-256 record fingerprints, recording list
│   ├── source/001.npz … 026.npz  unimpaired recordings (sorted by raw file name)
│   └── target/001.npz … 028.npz  prosthesis recordings (sorted by raw file name)
└── raw/                          optional (--raw)
    ├── soft_label_healthy_dataset/   26 CSV files
    └── prosthesis_dataset/           data1/ data2/ data3/ × target_data1/2/3/ → 29 CSV files
```

`prepared_100hz` can also be used as a single ZIP file (`data/prepared_100hz.zip`). Set `data.prepared` in
`configs/base.yaml`, or pass `--data`, to point at either.

## What is in each file

| Dataset | Content |
|---|---|
| `soft_label_healthy_dataset/soft_subject_<n>_<speed>_interpolated_new_time_thick_labels_0.csv` | Unimpaired participant `<n>` walking at `<speed>`. Columns: `Index, Time` (ms), `Subject, Speed`, `raw_*` (unused), 16 IMU channels, 6 event labels (`HS P1 P2 P3 P4 TO`; 1 at the annotated event sample) |
| `prosthesis_dataset/data<u>/target_data<p>/imu_*_<speed>.csv` | Prosthesis user `<u>` (T0`<u>`) with prosthesis `<p>` at `<speed>`; same columns plus `NO` |
| `prepared_100hz/<domain>/<nnn>.npz` | One recording on the 100-Hz grid (see [docs/dataset.md](../docs/dataset.md#prepared_100hz-format)) |

Participant/prosthesis mapping, the per-file table and the processing pipeline are in [docs/dataset.md](../docs/dataset.md).

## Verification

`scripts/download_data.py` (and every training/evaluation script) recomputes the SHA-256 record fingerprints and
refuses to run if they differ from `manifest.json`. The published fingerprints are

| Domain | Fingerprint |
|---|---|
| source | `aab9d53b1d12a9fbbecb70c7f2d6245d64e869cebe6de5c168591d4be2452355` |
| target | `6390737fdc83dc169327ec7d23ab4270a620b7fd7cc73c504530f8c5b1aec177` |

## Terms of use

The datasets were collected under University of Central Florida IRB STUDY00008402 and are released under the
**[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)**
license. You may share and adapt them for any purpose, provided you give appropriate credit. Please cite the
paper (see [CITATION.cff](../CITATION.cff)) when using the data.
