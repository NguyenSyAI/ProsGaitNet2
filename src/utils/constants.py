"""Study-wide constants (values taken from the publication notebooks)."""

# Sampling and windowing (Notebook 01, Cell 7; Run notebooks, Cell 5)
FS = 100                      # Hz after resampling
STEP_MS = 1000 / FS           # 10 ms grid
INPUT_SAMPLES_V31 = 100       # 1 s of IMU history per input window
SCORED_STEPS_V31 = 10         # 10 x 10 ms = 100 ms forecast
STRIDE_V31 = 10               # a new forecast block every 100 ms
LONG_GAP_MS = 30.0            # original sampling intervals longer than this are excluded
PUBLICATION_FORECAST_HORIZONS_MS = (100, 200, 300, 500)

# Channels and events (prepared_100hz/manifest.json).
# Sensor 5 = shank IMU, sensor 4 = foot IMU; acceleration in g, angular velocity in deg/s (docs/dataset.md).
FEATURE_COLUMNS = [
    f'{kind}{sensor}'
    for sensor in (5, 4)
    for kind in ('acc_x', 'acc_y', 'acc_z', 'norm_acc', 'gyro_x', 'gyro_y', 'gyro_z', 'norm_gyro')
]
LABEL_COLUMNS = ['HS', 'P1', 'P2', 'P3', 'P4', 'TO']
EVENT_DESCRIPTIONS = {
    'HS': 'heel strike',
    'P1': 'maximum downward acceleration',
    'P2': 'foot-flat',
    'P3': 'heel rise',
    'P4': 'maximum upward acceleration',
    'TO': 'toe-off',
}
SOFT_KERNEL = [0.1, 0.3, 0.7, 1.0, 0.7, 0.3, 0.1]

# Prepared archive format
PREPARED_FORMAT = 'prosgaitnet_100hz_recordings_v1'
REFERENCE_PREFIX = 'reference__'

# Source-training input scaler (identical in every study_contract.json of the published runs).
SOURCE_SCALER_MEAN = [
    -0.938599169254303, -0.11668054014444351, 0.2883511483669281, 1.09557044506073,
    1.017315149307251, 9.511178016662598, -5.385830879211426, 141.31625366210938,
    -0.8370492458343506, 0.18980517983436584, 0.8083832263946533, 1.2989627122879028,
    6.129183292388916, 3.4015390872955322, 3.3621103763580322, 173.29335021972656,
]
SOURCE_SCALER_STD = [
    0.3163866102695465, 0.25649595260620117, 0.33930718898773193, 0.2418150007724762,
    42.96681594848633, 143.0966339111328, 95.41889953613281, 107.60008239746094,
    0.46567511558532715, 0.2855711877346039, 0.42458200454711914, 0.4260641932487488,
    40.15021896362305, 212.86505126953125, 73.17276763916016, 149.35757446289062,
]

# Expected prepared-data fingerprints (prepared_100hz/manifest.json -> record_fingerprints)
PUBLISHED_DATA_FINGERPRINTS = {
    'source': 'aab9d53b1d12a9fbbecb70c7f2d6245d64e869cebe6de5c168591d4be2452355',
    'target': '6390737fdc83dc169327ec7d23ab4270a620b7fd7cc73c504530f8c5b1aec177',
}

# Published training settings (Run 3, Cell 3 TRAIN_CONFIG; run tag v2_50ep_lr1e-4_pat_10)
SEEDS = [42, 52, 100]
