"""Evaluate trained ProsGaitNet checkpoints on held-out prosthesis users.

Protocols
---------
main      leave-one-user-out scoring; first 10 s of the held-out user excluded (Runs 1-6, 8; Table II)
common    Table I protocol: one 10-s walk per prosthesis-speed profile excluded from scoring, then
          0 s (no personalization), 10 s and 90 s personalization with frozen thresholds (Run 9)
transfer  RQ3: each 10-s walk applied to every prosthesis-speed test profile (Run 7; Fig. 6)
horizon   200/300/500-ms models scored per 100-ms lead band on common target blocks (Run 10)

Examples
--------
python scripts/evaluate.py --config configs/prosgaitnet.yaml --protocol common --seeds 42 52 100 --held-out all
python scripts/evaluate.py --config configs/source_pretrain.yaml --protocol common      # source-only baseline
python scripts/evaluate.py --config configs/label_budget.yaml --arm joint_supervised --budget 100 --protocol common
python scripts/evaluate.py --checkpoint pretrained_models/prosgaitnet_seed42_heldout-T02.pt --held-out T02 --protocol common
"""
import argparse
import json

import numpy as np
import torch

from _common import budget_dir, fold_dir, load_config, load_data, parse_seeds, parse_users, resolve_path

from src.datasets import (publication_budget_datasets, publication_calibration_coverage, publication_calibration_view,
                          publication_datasets, publication_horizon_common_support, publication_horizon_datasets)
from src.evaluation.evaluate import evaluate_publication_fold
from src.evaluation.horizon import _publication_horizon_replay
from src.evaluation.personalization import rq3_recalibrate_bn
from src.evaluation.transfer import transfer_evaluation
from src.models.loading import load_model
from src.utils.constants import LABEL_COLUMNS
from src.utils.ids import short_user
from src.utils.seed import get_device


def locate_checkpoint(config, seed, user, args):
    if args.checkpoint:
        return resolve_path(args.checkpoint)
    if config['stage'] == 'label_budget':
        return budget_dir(config, config['arm'], int(config['budget']), seed, user) / 'best.pt'
    if config['stage'] in ('source_pretrain', 'horizon_source'):
        return fold_dir(config, seed) / 'best.pt'
    return fold_dir(config, seed, user) / 'best.pt'


def evaluation_views(config, data, user):
    """Validation set for thresholds, held-out test windows, and the BN domain used for validation."""
    if config['stage'] == 'label_budget':
        suite = publication_budget_datasets(data, user, int(config['budget']))
        prefix = 'target_only_' if config['arm'] == 'target_only' else ''
        return suite[prefix + 'validation'], suite[prefix + 'test'], 'target'
    views = publication_datasets(data, user, include_target_train=False)
    return views['validation'], views['test'], 'source'


def result_dir(config, seed, user, args, protocol):
    root = resolve_path(args.results_root or config.get('results_root', 'results'))
    name = config['name'] if not args.checkpoint else 'checkpoint_' + resolve_path(args.checkpoint).stem
    if config['stage'] == 'label_budget' and not args.checkpoint:
        name = f"{name}_{int(config['budget']):03d}pct/{config['arm']}"
    if config['stage'] in ('source_pretrain', 'horizon_source') and not args.checkpoint:
        name = f'{name}_source_only'
    return root / protocol / name / f'seed_{seed}' / f'held_out_{short_user(user)}'


def run_common(model, data, user, validation, test, domain, out, seed, device, seconds, save):
    plan = publication_calibration_coverage(data, [user])[user]
    view, setups = publication_calibration_view({'test': test}, plan)
    base = evaluate_publication_fold(model, validation, view, out / 'setup_000s', device=device, seed=seed,
                                     subject=user, validation_domain=domain, save_predictions=save)
    thresholds = json.loads((out / 'setup_000s' / 'thresholds.json').read_text())
    cutoffs = [thresholds[e] for e in LABEL_COLUMNS]
    rows = {0: base}
    original = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for s in seconds:
        if s == 0:
            continue
        model.load_state_dict(original)
        rq3_recalibrate_bn(model, setups[s], 'target', device)
        stage = out / f'setup_{s:03d}s'
        stage.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, stage / 'personalized.pt')
        rows[s] = evaluate_publication_fold(model, validation, view, stage, device=device, seed=seed, subject=user,
                                            validation_domain=domain, fixed_cutoffs=cutoffs, save_predictions=save)
    model.load_state_dict(original)
    usable = {k: len(v) for k, v in setups.items()}
    print(f'  common support: {len(view):,} blocks | usable personalization seconds {usable}', flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='configs/prosgaitnet.yaml')
    ap.add_argument('--protocol', choices=['main', 'common', 'transfer', 'horizon'], default='common')
    ap.add_argument('--checkpoint', help='explicit checkpoint or release file (otherwise located from the config)')
    ap.add_argument('--seeds', nargs='+', type=int)
    ap.add_argument('--held-out', nargs='+')
    ap.add_argument('--stage', choices=['source_pretrain', 'population', 'label_budget', 'horizon_source',
                                        'horizon_population'], help='override the config stage (which checkpoint to load)')
    ap.add_argument('--arm', choices=['target_only', 'joint_supervised', 'joint_population'])
    ap.add_argument('--budget', type=int, choices=[10, 50, 100])
    ap.add_argument('--personalize', nargs='+', type=int, default=[0, 10, 90], help='seconds for --protocol common')
    ap.add_argument('--data')
    ap.add_argument('--output-root')
    ap.add_argument('--results-root')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--save-predictions', action='store_true')
    args = ap.parse_args()

    config = load_config(args.config, {'stage': args.stage, 'arm': args.arm, 'budget': args.budget,
                                       'output_root': args.output_root})
    device = get_device(args.device)
    data = load_data(config, args.data)
    seeds = [None] if args.checkpoint and not args.seeds else parse_seeds(args.seeds, config)
    for seed in seeds:
        for user in parse_users(args.held_out, config):
            path = locate_checkpoint(config, seed, user, args)
            if not path.is_file():
                print(f'Skipped (missing checkpoint): {path}', flush=True)
                continue
            model, meta = load_model(path, device)
            seed_id = seed if seed is not None else int((meta.get('training') or meta.get('config') or {}).get('seed', 0))
            out = result_dir(config, seed_id, user, args, args.protocol)
            print(f'{args.protocol} | {path} | held-out {short_user(user)}', flush=True)

            if args.protocol == 'horizon':
                horizon = meta['forecast_steps'] * 10
                views = publication_horizon_datasets(data, horizon, user, eligibility_ms=500)
                validation, test = views['validation'], views['test']
                summaries = _publication_horizon_replay(
                    model, validation, test, publication_horizon_common_support(validation),
                    publication_horizon_common_support(test), out, horizon_ms=horizon, seed=seed_id, subject=user,
                    device=device, save_predictions=args.save_predictions)
                for band, s in enumerate(summaries):
                    print(f"  lead {100 * band + 10}-{100 * band + 100} ms | F1 +/-20 {s['event_macro_f1']:.4f} | "
                          f"F1 +/-50 {s['event_macro_f1_at_50ms']:.4f}", flush=True)
                continue

            validation, test, domain = evaluation_views(config, data, user)
            if args.protocol == 'main':
                s = evaluate_publication_fold(model, validation, test, out / 'evaluation', device=device, seed=seed_id,
                                              subject=user, validation_domain=domain,
                                              save_predictions=args.save_predictions)
                print(f"  F1 +/-20 {s['event_macro_f1']:.4f} | F1 +/-50 {s['event_macro_f1_at_50ms']:.4f}", flush=True)
            elif args.protocol == 'common':
                rows = run_common(model, data, user, validation, test, domain, out, seed_id, device,
                                  args.personalize, args.save_predictions)
                print('  ' + ' | '.join(f"{s:>2} s: F1 +/-20 {r['event_macro_f1']:.4f}, +/-50 {r['event_macro_f1_at_50ms']:.4f}"
                                        for s, r in rows.items()), flush=True)
            elif args.protocol == 'transfer':
                thresholds_path = out / 'thresholds.json'
                if not thresholds_path.is_file():
                    s = evaluate_publication_fold(model, validation, test, out / 'thresholds_selection', device=device,
                                                  seed=seed_id, subject=user, validation_domain=domain)
                    thresholds_path = out / 'thresholds_selection' / 'thresholds.json'
                cutoffs = np.array([json.loads(thresholds_path.read_text())[e] for e in LABEL_COLUMNS])
                family = 'population' if meta['population_bn'] else 'source_only'
                rows, _ = transfer_evaluation(model, data, user, cutoffs, family=family, seed=seed_id,
                                              output_dir=out, device=device)
                summary = rows[rows.tolerance_ms.eq(50)].groupby('relation')['event_macro_f1'].mean()
                print('  profile-mean F1 +/-50: ' + ', '.join(f'{k} {v:.4f}' for k, v in summary.items()), flush=True)


if __name__ == '__main__':
    main()
