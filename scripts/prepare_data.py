"""Build `prepared_100hz` from the raw datasets (port of ProsGaitNet_01_Dataset_Preparation.ipynb).

python scripts/prepare_data.py --source data/raw/soft_label_healthy_dataset --target data/raw/prosthesis_dataset \
    --out data/prepared_100hz

Either the ZIP archives or the extracted folders can be given. The script verifies that the result is
byte-identical (by fingerprint) to the prepared data used in the paper.
"""
import argparse

import _common  # noqa: F401
from src.datasets.raw import prepare_dataset
from src.utils.config import resolve_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', default='data/raw/soft_label_healthy_dataset')
    ap.add_argument('--target', default='data/raw/prosthesis_dataset')
    ap.add_argument('--out', default='data/prepared_100hz')
    ap.add_argument('--zip', action='store_true', help='also write prepared_100hz.zip next to the folder')
    args = ap.parse_args()
    _, identical = prepare_dataset(resolve_path(args.source), resolve_path(args.target), resolve_path(args.out),
                                   make_zip=args.zip)
    if not identical:
        print('WARNING: fingerprints differ from the published prepared_100hz. Check the raw data version.')


if __name__ == '__main__':
    main()
