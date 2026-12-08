"""Aggregate evaluation folders into cohort tables (seed mean within user, then mean +/- SD across users).

python scripts/summarize.py --results results/common --out results/summary_common.csv
"""
import argparse

import _common  # noqa: F401
from src.evaluation.aggregate import collect_fold_results, equal_user_summary
from src.utils.config import resolve_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default='results/common')
    ap.add_argument('--out', default=None)
    ap.add_argument('--tolerance', type=int, default=50, help='tolerance shown on screen (both are saved)')
    args = ap.parse_args()
    root = resolve_path(args.results)
    folds = collect_fold_results(root)
    table = equal_user_summary(folds)
    out = resolve_path(args.out) if args.out else root / 'equal_user_summary.csv'
    folds.to_csv(out.with_name(out.stem + '_per_fold.csv'), index=False)
    table.to_csv(out, index=False)
    view = table[table.tolerance_ms.eq(args.tolerance)]
    columns = ['experiment', 'stage', 'users', 'seeds_per_user', 'event_macro_precision_mean', 'event_macro_recall_mean',
               'event_macro_f1_mean', 'event_macro_f1_sd', 'matched_mae_ms_mean']
    print(view[columns].round(4).to_string(index=False))
    print('Saved', out)


if __name__ == '__main__':
    main()
