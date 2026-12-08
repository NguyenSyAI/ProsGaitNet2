"""Dataset preparation, splits, windows, label budgets and personalization prefixes."""
from src.datasets.budgets import publication_budget_datasets
from src.datasets.calibration import publication_calibration_coverage, publication_calibration_view
from src.datasets.records import load_prepared_records, read_manifest
from src.datasets.splits import (prepare_publication_data, publication_datasets, publication_horizon_common_support,
                                 publication_horizon_datasets)
from src.datasets.windows import ForecastWindowsV31, gap_intersections_v31


def load_study_data(prepared_path, split_seed=42):
    """Load prepared_100hz (ZIP or folder), verify fingerprints, and build the published splits.

    Returns the dictionary produced by `prepare_publication_data` (source/target records, the fixed
    21/5 source split, the source scaler, and one leave-one-user-out fold per prosthesis user).
    """
    import src.evaluation.evaluate as evaluate

    data = prepare_publication_data(prepared_path, split_seed=split_seed)
    evaluate.DATA_FINGERPRINTS = data['data_fingerprints']
    return data


__all__ = ['ForecastWindowsV31', 'gap_intersections_v31', 'load_prepared_records', 'read_manifest',
           'load_study_data', 'prepare_publication_data', 'publication_datasets', 'publication_horizon_datasets',
           'publication_horizon_common_support', 'publication_budget_datasets',
           'publication_calibration_coverage', 'publication_calibration_view']
