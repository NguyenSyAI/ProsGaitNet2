# Dataset

This page documents the two datasets, every file in them, and how `prepared_100hz` (the processed dataset used
by all experiments) is produced. All facts below were verified against the data: rebuilding `prepared_100hz`
from the raw CSVs reproduces the published fingerprints exactly.

## 1. Participants and conditions

### Unimpaired source dataset (`soft_label_healthy_dataset`)

| | |
|---|---|
| Participants | 9 able-bodied adults: S01, S02, S03, S05, S06, S07, S08, S09, S10 (subject numbers from the file names; there is no subject 4) |
| Conditions | treadmill walking at slow, normal and fast speed (defined from leg length) |
| Recordings | 26 (S06 has no fast trial) |
| Sampling | irregular, median interval 12 ms (~83 Hz); 320 intervals > 30 ms |
| Labels | HS, P1, P2, P3, P4, TO (24,880 annotated events) |
| Used for | labeled source training (21 recordings) and validation (5 recordings) |

### Prosthesis target dataset (`prosthesis_dataset`)

| | |
|---|---|
| Participants | 3 adults with right-side transtibial amputation: T01 (`data1`), T02 (`data2`), T03 (`data3`) |
| Prostheses | P1 participant-owned prosthesis (`target_data1`), P2 Össur Pro-Flex Pivot (`target_data2`), P3 PHHP pneumatic-hydraulic prototype at 100 kPa (`target_data3`) |
| Conditions | 3 prostheses × self-selected slow / normal / fast speed = 9 profiles per user |
| Recordings | 28 used (T01 has two fast PHHP trials); 1 file marked `_nouse` is excluded |
| Sampling | median interval 10 ms (~100 Hz); 34 intervals > 30 ms |
| Labels | the same six events (27,023 annotated events). Labels are used only for scoring, or for the RQ4 label-budget arms |
| Used for | unlabeled adaptation (the two non-held-out users), personalization and testing (the held-out user) |

> **Identifier mapping used in the code.** Users are `target_data1..3` (from folders `data1..3`) and prostheses
> are `condition_1..3` (from subfolders `target_data1..3`). Note that `target_dataN` means a *user* in code
> identifiers but a *prosthesis* in the raw folder names. The documentation uses T01–T03 and P1–P3.
>
> **Assumption to confirm.** The prosthesis order P1 = own, P2 = Pro-Flex, P3 = PHHP follows the authors' earlier
> repository. P3 = PHHP is confirmed by the `100Kpa` file names. One P2 file name
> (`data1/target_data2/imu_2026_Their_pros_*.csv`) says "Their_pros", while the other users' P2 files say
> "My_pros". Please verify against the study records.

## 2. Raw CSV format

Each CSV holds one continuous treadmill recording.

| Column(s) | Meaning |
|---|---|
| `Time` | timestamp in milliseconds (irregular sampling) |
| `acc_x5, acc_y5, acc_z5, norm_acc5` | **shank** IMU (sensor 5): 3-axis acceleration and its magnitude, in g |
| `gyro_x5, gyro_y5, gyro_z5, norm_gyro5` | **shank** IMU (sensor 5): 3-axis angular velocity and its magnitude, in deg/s |
| `acc_x4, acc_y4, acc_z4, norm_acc4` | **foot** IMU (sensor 4): 3-axis acceleration and its magnitude, in g |
| `gyro_x4, gyro_y4, gyro_z4, norm_gyro4` | **foot** IMU (sensor 4): 3-axis angular velocity and its magnitude, in deg/s |
| `HS, P1, P2, P3, P4, TO` | event labels: 1 at annotated event samples (short plateaus allowed), else 0 |
| `Index, Subject, Speed, raw_*` (`NO` in target files) | bookkeeping and the **unfiltered** sensor outputs; not used directly |

**Filtering.** The 16 model channels are the `raw_*` axes low-pass filtered with a zero-phase (forward-backward) 4th-order Butterworth at 4.25 Hz. This was identified from the files: applying that filter to `raw_*` reproduces the model channels (R² 0.96–0.999). The original accelerometers saturated at ±2 g. The zero-phase filter is non-causal (offline only); see [deployment_kit/instruction.pdf](../deployment_kit/instruction.pdf), Section 8, for real-time use.

The manuscript describes the two IMUs only as "foot- and shank-mounted" and never uses the numbers 4 and 5.
The mapping above was **determined from the data**, using the gait events annotated in the dataset:

| Check (all recordings) | Sensor 4 | Sensor 5 | Interpretation |
|---|---|---|---|
| Median \|gyro\| at foot-flat (P2), unimpaired / prosthesis | 18 / 12 deg/s | 63 / 62 deg/s | the foot is planted and nearly still at foot-flat; the shank keeps rotating over the ankle |
| Fraction of time with \|gyro\| < 30 deg/s | 20 % / 27 % | 3 % / 5 % | only the foot has a stationary stance phase |
| Median \|acc\| at foot-flat | 1.11 / 1.03 | 1.07 / 1.13 | ≈ 1 → acceleration is in **g** (gravity only) |
| 99th percentile \|gyro\| | 450 / 382 | 395 / 384 | swing peaks of several hundred → angular velocity is in **deg/s** |

So **sensor 4 = foot** and **sensor 5 = shank**. The model input keeps the order of `FEATURE_COLUMNS`: shank
channels first (sensor 5), then foot channels (sensor 4). The IMU model is not stated in the manuscript.
**[Authors: add the IMU make/model if you wish.]**

Event definitions: **HS** heel strike, **P1** maximum downward acceleration, **P2** foot-flat, **P3** heel rise,
**P4** maximum upward acceleration, **TO** toe-off.

## 3. Processing pipeline: raw CSV → `prepared_100hz`

![Data pipeline](../figures/data_pipeline.png)

Implemented in `src/datasets/raw.py` and `src/datasets/prepare.py` (ported from
`ProsGaitNet_01_Dataset_Preparation.ipynb`). Run it with `python scripts/prepare_data.py`.

1. **Read.** Every CSV is read from the ZIP or folder in sorted order. The 16 channels are stored as float32,
   along with the six labels. The file containing `_nouse` is skipped. Participant, prosthesis and speed are parsed
   from the path (`subject_(\d+)`, `/data(\d+)/(target_data\d+)/`, and `slow|normal|fast`).
2. **Resample to 100 Hz.** Each recording is linearly interpolated onto a 10-ms grid that starts at its first
   timestamp and never extrapolates past its last (`resample_recordings`).
3. **Recompute magnitudes.** `norm_acc` and `norm_gyro` are recomputed from the interpolated axes for both
   sensors.
4. **Event references.** Each run of consecutive 1-labels collapses to its middle row. Its original timestamp is
   kept as the **exact reference** used for scoring, and it is also mapped to the nearest grid sample (maximum
   rounding error 5 ms; no collisions). Twelve heel strikes at recording ends fall outside the grid; they stay in
   the reference table.
5. **Soft targets.** For training, every grid event receives the kernel `[0.1, 0.3, 0.7, 1.0, 0.7, 0.3, 0.1]`
   centred on it. Overlaps take the maximum (`build_soft_labels`).
6. **Quality masks.**
   - `long_gap_mask` marks grid points inside original sampling intervals > 30 ms. Windows that cross such an
     interval are never used.
   - `annotation_ambiguous_mask` marks HS-to-HS cycles with a missing, repeated or out-of-order event, or two
     same-class events < 100 ms apart. Those windows are excluded from labeled training, validation and scoring
     (`audit_gait_cycles`, `add_auxiliary_targets`).
7. **Save.** One compressed `.npz` per recording is written, in sorted file-name order (`source/001.npz …`),
   plus `manifest.json` containing SHA-256 fingerprints of all arrays. The result is read back and verified.

### `prepared_100hz` format

Each `.npz` contains:

| Array | Shape / type | Meaning |
|---|---|---|
| `time_ms` | [N] float64 | 100-Hz grid timestamps (ms) |
| `imu` | [N, 16] float32 | resampled channels in `FEATURE_COLUMNS` order |
| `event_hard` | [N, 6] float32 | 1 at the grid sample nearest each event |
| `event_soft` | [N, 6] float32 | soft training targets |
| `long_gap_mask`, `candidate_gap_mask`, `interpolated_mask` | [N] bool | sampling-gap and interpolation flags |
| `annotation_ambiguous_mask` | [N] bool | cycles flagged by the annotation audit |
| `phase`, `phase_valid`, `eventness` | [N,2], [N], [N] | auxiliary targets (stored, not used by ProsGaitNet) |
| `original_interval_start_ms`, `original_interval_end_ms`, `original_long_gap_intervals` | [M] | original sampling intervals |
| `reference__event`, `reference__original_time_ms`, … | [K] | exact event references (8 columns) |

`manifest.json` lists every recording (`recording_id`, `member`, `subject`, `speed`, `condition`,
`device_condition`), the channel and event order, the soft kernel, and the fingerprints.

## 4. How the data are split

Implemented in `src/datasets/splits.py` (`prepare_publication_data`, `publication_datasets`).

| Role | Data |
|---|---|
| Source training | 21 source recordings: every participant appears in training |
| Source validation | `soft_subject_2_normal`, `soft_subject_6_normal`, `soft_subject_7_fast1`, `soft_subject_8_fast`, `soft_subject_8_normal`. Used for checkpoint selection and for the thresholds of label-free models |
| Input scaler | per-channel mean/std over the 21 training recordings (long-gap samples excluded); applied to both domains |
| Leave-one-user-out folds | each prosthesis user is held out in turn; the other two users' recordings (all prostheses and speeds) are the **unlabeled** adaptation data |
| Held-out scoring, main protocol | all recordings of the held-out user except windows that enter the first 10 s (file-name order) |
| Held-out scoring, Table I protocol | the first 10 s of the first recording of each of the 9 prosthesis-speed profiles are reserved as personalization walks and excluded from scoring (13,297–15,927 scoring blocks per user) |
| Label budgets (RQ4) | the first 10/50/100 % of each training user's samples (file then time order) are labeled. The 8–10 % interval is labeled validation and is included in every budget |

Windows contain 1 s of input (100 samples) and the next 100 ms of targets (10 samples), with a new window every
100 ms. Windows that cross a > 30-ms sampling gap are never used.

| Held-out user | Test recordings | Unlabeled adaptation windows | Main-protocol test windows |
|---|---|---|---|
| T01 | 10 | 30,812 | 16,700 |
| T02 | 9 | 33,341 | 14,044 |
| T03 | 9 | 31,071 | 16,311 |

## 5. File table

All 54 recordings used in the paper. `prepared_100hz file` is the `.npz` that holds the recording; durations are on the 100-Hz grid.
The same table is in machine-readable form at [`data/file_manifest.csv`](../data/file_manifest.csv).

| Participant | Cohort | Prosthesis | Speed | Raw file | prepared_100hz file | Duration (s) | Event refs |
|---|---|---|---|---|---|---:|---:|
| S01 | Unimpaired | - | Slow | `soft_subject_1_slow_interpolated_new_time_thick_labels_0.csv` | `source/006.npz` | 190.3 | 704 |
| S01 | Unimpaired | - | Normal | `soft_subject_1_normal_interpolated_new_time_thick_labels_0.csv` | `source/005.npz` | 192.5 | 925 |
| S01 | Unimpaired | - | Fast | `soft_subject_1_fast1_interpolated_new_time_thick_labels_0.csv` | `source/004.npz` | 195.4 | 1255 |
| S02 | Unimpaired | - | Slow | `soft_subject_2_slow_interpolated_new_time_thick_labels_0.csv` | `source/009.npz` | 181.0 | 643 |
| S02 | Unimpaired | - | Normal | `soft_subject_2_normal_interpolated_new_time_thick_labels_0.csv` | `source/008.npz` | 190.7 | 859 |
| S02 | Unimpaired | - | Fast | `soft_subject_2_fast1_interpolated_new_time_thick_labels_0.csv` | `source/007.npz` | 191.8 | 1113 |
| S03 | Unimpaired | - | Slow | `soft_subject_3_slow_interpolated_new_time_thick_labels_0.csv` | `source/012.npz` | 178.1 | 655 |
| S03 | Unimpaired | - | Normal | `soft_subject_3_normal_interpolated_new_time_thick_labels_0.csv` | `source/011.npz` | 177.5 | 937 |
| S03 | Unimpaired | - | Fast | `soft_subject_3_fast_interpolated_new_time_thick_labels_0.csv` | `source/010.npz` | 168.2 | 1126 |
| S05 | Unimpaired | - | Slow | `soft_subject_5_slow_interpolated_new_time_thick_labels_0.csv` | `source/015.npz` | 199.2 | 859 |
| S05 | Unimpaired | - | Normal | `soft_subject_5_normal_interpolated_new_time_thick_labels_0.csv` | `source/014.npz` | 208.3 | 1057 |
| S05 | Unimpaired | - | Fast | `soft_subject_5_fast_interpolated_new_time_thick_labels_0.csv` | `source/013.npz` | 68.5 | 438 |
| S06 | Unimpaired | - | Slow | `soft_subject_6_slow1_interpolated_new_time_thick_labels_0.csv` | `source/017.npz` | 140.6 | 632 |
| S06 | Unimpaired | - | Normal | `soft_subject_6_normal_interpolated_new_time_thick_labels_0.csv` | `source/016.npz` | 185.7 | 973 |
| S07 | Unimpaired | - | Slow | `soft_subject_7_slow_interpolated_new_time_thick_labels_0.csv` | `source/020.npz` | 180.0 | 805 |
| S07 | Unimpaired | - | Normal | `soft_subject_7_normal_interpolated_new_time_thick_labels_0.csv` | `source/019.npz` | 197.7 | 1021 |
| S07 | Unimpaired | - | Fast | `soft_subject_7_fast1_interpolated_new_time_thick_labels_0.csv` | `source/018.npz` | 188.9 | 1219 |
| S08 | Unimpaired | - | Slow | `soft_subject_8_slow_interpolated_new_time_thick_labels_0.csv` | `source/023.npz` | 154.5 | 607 |
| S08 | Unimpaired | - | Normal | `soft_subject_8_normal_interpolated_new_time_thick_labels_0.csv` | `source/022.npz` | 199.3 | 1059 |
| S08 | Unimpaired | - | Fast | `soft_subject_8_fast_interpolated_new_time_thick_labels_0.csv` | `source/021.npz` | 196.2 | 1315 |
| S09 | Unimpaired | - | Slow | `soft_subject_9_slow_interpolated_new_time_thick_labels_0.csv` | `source/026.npz` | 190.4 | 919 |
| S09 | Unimpaired | - | Normal | `soft_subject_9_normal_interpolated_new_time_thick_labels_0.csv` | `source/025.npz` | 194.1 | 1099 |
| S09 | Unimpaired | - | Fast | `soft_subject_9_fast_interpolated_new_time_thick_labels_0.csv` | `source/024.npz` | 183.8 | 1273 |
| S10 | Unimpaired | - | Slow | `soft_subject_10_slow_interpolated_new_time_thick_labels_0.csv` | `source/003.npz` | 197.8 | 937 |
| S10 | Unimpaired | - | Normal | `soft_subject_10_normal_interpolated_new_time_thick_labels_0.csv` | `source/002.npz` | 195.6 | 1081 |
| S10 | Unimpaired | - | Fast | `soft_subject_10_fast_interpolated_new_time_thick_labels_0.csv` | `source/001.npz` | 195.7 | 1369 |
| T01 | Prosthesis | P1 own | Slow | `data1/target_data1/imu_his2026_Their_pros_slow.csv` | `target/003.npz` | 200.9 | 1081 |
| T01 | Prosthesis | P1 own | Normal | `data1/target_data1/imu_his2026_Their_pros_normal.csv` | `target/002.npz` | 208.2 | 1237 |
| T01 | Prosthesis | P1 own | Fast | `data1/target_data1/imu_his2026_Their_pros_fast.csv` | `target/001.npz` | 211.2 | 1483 |
| T01 | Prosthesis | P2 Pro-Flex | Slow | `data1/target_data2/imu_2026_Their_pros_slow.csv` | `target/006.npz` | 208.1 | 1075 |
| T01 | Prosthesis | P2 Pro-Flex | Normal | `data1/target_data2/imu_2026_Their_pros_normal.csv` | `target/005.npz` | 207.1 | 1267 |
| T01 | Prosthesis | P2 Pro-Flex | Fast | `data1/target_data2/imu_2026_Their_pros_fast.csv` | `target/004.npz` | 200.8 | 1381 |
| T01 | Prosthesis | P3 PHHP | Slow | `data1/target_data3/imu_2026_SY_100Kpa_pros_slow.csv` | `target/009.npz` | 200.6 | 1045 |
| T01 | Prosthesis | P3 PHHP | Normal | `data1/target_data3/imu_2026_SY__100Kpa_pros_normal.csv` | `target/010.npz` | 175.9 | 1027 |
| T01 | Prosthesis | P3 PHHP | Fast | `data1/target_data3/imu_2026_SY_100Kpa_pros_fast.csv` | `target/007.npz` | 50.3 | 343 |
| T01 | Prosthesis | P3 PHHP | Fast | `data1/target_data3/imu_2026_SY_100Kpa_pros_fast1.csv` | `target/008.npz` | 56.3 | 397 |
| T02 | Prosthesis | P1 own | Slow | `data2/target_data1/imu_his_2026_Their_pros_slow.csv` | `target/013.npz` | 186.1 | 997 |
| T02 | Prosthesis | P1 own | Normal | `data2/target_data1/imu_his_2026_Their_pros_normal.csv` | `target/012.npz` | 183.4 | 1081 |
| T02 | Prosthesis | P1 own | Fast | `data2/target_data1/imu_his_2026_Their_pros_fast.csv` | `target/011.npz` | 187.6 | 1231 |
| T02 | Prosthesis | P2 Pro-Flex | Slow | `data2/target_data2/imu_2026_My_pros_slow_1.csv` | `target/016.npz` | 185.5 | 1003 |
| T02 | Prosthesis | P2 Pro-Flex | Normal | `data2/target_data2/imu_2026_My_pros_normal1.csv` | `target/015.npz` | 185.5 | 1111 |
| T02 | Prosthesis | P2 Pro-Flex | Fast | `data2/target_data2/imu_2026_My_pros_fast.csv` | `target/014.npz` | 84.3 | 553 |
| T02 | Prosthesis | P3 PHHP | Slow | `data2/target_data3/imu_2026_100Kpa_slow.csv` | `target/019.npz` | 184.1 | 1016 |
| T02 | Prosthesis | P3 PHHP | Normal | `data2/target_data3/imu_2026_100Kpa_normal.csv` | `target/018.npz` | 63.2 | 421 |
| T02 | Prosthesis | P3 PHHP | Fast | `data2/target_data3/imu_2026_100Kpa_fast.csv` | `target/017.npz` | 180.1 | 1183 |
| T03 | Prosthesis | P1 own | Slow | `data3/target_data1/imu_mike_2026_Their_pros_slow.csv` | `target/022.npz` | 220.6 | 985 |
| T03 | Prosthesis | P1 own | Normal | `data3/target_data1/imu_mike_2026_Their_pros_normal.csv` | `target/021.npz` | 204.1 | 980 |
| T03 | Prosthesis | P1 own | Fast | `data3/target_data1/imu_mike_2026_Their_pros_fast.csv` | `target/020.npz` | 205.0 | 1069 |
| T03 | Prosthesis | P2 Pro-Flex | Slow | `data3/target_data2/imu_mike_2026_My_pros_slow.csv` | `target/025.npz` | 205.9 | 937 |
| T03 | Prosthesis | P2 Pro-Flex | Normal | `data3/target_data2/imu_mike_2026_My_pros_normal1.csv` | `target/024.npz` | 197.3 | 955 |
| T03 | Prosthesis | P2 Pro-Flex | Fast | `data3/target_data2/imu__mike_2026_My_pros_fast.csv` | `target/023.npz` | 198.4 | 1033 |
| T03 | Prosthesis | P3 PHHP | Slow | `data3/target_data3/imu_mike_2026_SY_100Kpa_pros_slow1.csv` | `target/027.npz` | 207.6 | 943 |
| T03 | Prosthesis | P3 PHHP | Normal | `data3/target_data3/imu_mike_2026_SY__100Kpa_pros_normal.csv` | `target/028.npz` | 37.9 | 186 |
| T03 | Prosthesis | P3 PHHP | Fast | `data3/target_data3/imu__mike_2026_SY_100Kpa_pros_fast.csv` | `target/026.npz` | 187.8 | 1003 |

Excluded: `prosthesis_dataset/data3/target_data3/imu_mike_2026_SY_100Kpa_pros_slow2_nouse.csv` (marked unusable).

## 6. Known data notes

- **Prosthesis gait-cycle counts.** The manuscript table lists 1532 / 1354 / 1611 cycles (slow / normal / fast),
  whereas counting from the file names gives 1511 / 1375 / 1611. One recording's speed assignment may differ
  from the original table; Notebook 01 flags this for confirmation. The source counts (1125 / 1497 / 1516) match.
- **Timing quality.** About 92 % of source windows and 99 % of target windows are free of > 30-ms sampling gaps
  and annotation flags.
- **Personalization supply.** After gap filtering, T01's three PHHP prefixes provide 27 of 30 s, so its pooled
  "90-s" personalization uses 87 s.
