"""Train ProsGaitNet models (source pretraining, population adaptation, label budgets, horizons).

Examples
--------
# 1) Source pretraining (one model per seed)
python scripts/train.py --config configs/source_pretrain.yaml --seeds 42 52 100

# 2) ProsGaitNet population adaptation (AdaBN + GRL), all three leave-one-user-out folds
python scripts/train.py --config configs/prosgaitnet.yaml --seeds 42 52 100 --held-out all

# 3) RQ4 labeled arm (semi-supervised JS + AdaBN + GRL with 10 % labels)
python scripts/train.py --config configs/label_budget.yaml --arm joint_population --budget 10 --held-out T01

Interrupted fits resume automatically from last.pt. Completed fits are skipped.
"""
import argparse
import time

from _common import budget_dir, fold_dir, load_config, load_data, parse_seeds, parse_users, resolve_path

from src.datasets import publication_budget_datasets, publication_datasets, publication_horizon_datasets
from src.training import fit_publication, fit_publication_budget, fit_publication_horizon
from src.utils.seed import get_device


def train_config(config, seed, **extra):
    """Configuration dictionary stored in every checkpoint (same keys as the notebooks)."""
    keys = ('architecture', 'epochs', 'minimum_epochs', 'patience', 'batch_size', 'learning_rate',
            'domain_learning_rate', 'weight_decay', 'gradient_clip_norm', 'grl_weight')
    out = {key: config['train'][key] for key in keys}
    out.update(extra)
    # Quick tests may cap epochs below the published minimum (10); published runs are unaffected (10 <= 50).
    out['minimum_epochs'] = min(out['minimum_epochs'], out['epochs'])
    out['seed'] = seed
    return out


def source_identity(data):
    return dict(stage='source_pretraining', source_train=data['source_train'],
                source_validation=data['source_validation'], source_fingerprint=data['data_fingerprints']['source'])


def fold_identity(data, user, stage='population_adaptation'):
    return dict(stage=stage, subject=user, splits=data['folds'][user], source_train=data['source_train'],
                source_validation=data['source_validation'], records=data['data_fingerprints'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--stage', choices=['source_pretrain', 'population', 'label_budget', 'horizon_source',
                                        'horizon_population'], help='override the config stage')
    ap.add_argument('--seeds', nargs='+', type=int)
    ap.add_argument('--held-out', nargs='+', help='T01 T02 T03 or all (adaptation stages)')
    ap.add_argument('--arm', choices=['target_only', 'joint_supervised', 'joint_population'])
    ap.add_argument('--budget', type=int, choices=[10, 50, 100])
    ap.add_argument('--init', help='initialization checkpoint (default: <source experiment>/seed_<s>/source_pretrain/best.pt)')
    ap.add_argument('--data', help='prepared_100hz folder or ZIP (overrides the config)')
    ap.add_argument('--output-root', help='where checkpoints are written (default: checkpoints/)')
    ap.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:1, ...')
    ap.add_argument('--epochs', type=int, help='override the epoch cap (quick tests only)')
    ap.add_argument('--max-epochs-pretrain', type=int, help='override the pretraining cap (quick tests only)')
    args = ap.parse_args()

    config = load_config(args.config, {'stage': args.stage, 'arm': args.arm, 'budget': args.budget,
                                       'output_root': args.output_root, 'train.epochs': args.epochs,
                                       'pretrain_epochs': args.max_epochs_pretrain})
    stage, device = config['stage'], get_device(args.device)
    data = load_data(config, args.data)
    seeds = parse_seeds(args.seeds, config)
    print(f"{config['name']} | stage={stage} | seeds={seeds} | device={device}", flush=True)
    started = time.time()

    for seed in seeds:
        source_name = config.get('source_experiment', config['name'])
        default_init = fold_dir(config, seed, name=source_name) / 'best.pt'

        if stage == 'source_pretrain':
            cfg = train_config(config, seed, epochs=config['pretrain_epochs'])
            fit_publication(fold_dir(config, seed), publication_datasets(data), cfg, source_identity(data), device)
            continue

        if stage == 'horizon_source':
            steps = config['horizon_ms'] // 10
            cfg = train_config(config, seed, forecast_steps=steps, epochs=config['pretrain_epochs'])
            views = publication_horizon_datasets(data, config['horizon_ms'])
            fit_publication_horizon(fold_dir(config, seed), views, cfg, source_identity(data), device)
            continue

        init = resolve_path(args.init) if args.init else default_init
        for user in parse_users(args.held_out, config):
            if stage == 'population':
                adaptation = config.get('adaptation', {})
                extra = {} if all(adaptation.get(k, True) for k in ('population_bn', 'gradient_reversal')) else dict(
                    population_bn=adaptation.get('population_bn', True),
                    gradient_reversal=adaptation.get('gradient_reversal', True))
                cfg = train_config(config, seed, **extra)
                views = publication_datasets(data, user)
                fit = {key: views[key] for key in ('source_train', 'validation', 'target_train')}
                _require(init)
                fit_publication(fold_dir(config, seed, user), fit, cfg, fold_identity(data, user), device,
                                initialization=init)

            elif stage == 'horizon_population':
                steps = config['horizon_ms'] // 10
                cfg = train_config(config, seed, forecast_steps=steps)
                views = publication_horizon_datasets(data, config['horizon_ms'], user)
                fit = {key: view for key, view in views.items() if key != 'test'}
                _require(init)
                fit_publication_horizon(fold_dir(config, seed, user), fit, cfg, fold_identity(data, user), device,
                                        initialization=init)

            elif stage == 'label_budget':
                arm, budget = config['arm'], int(config['budget'])
                suite = publication_budget_datasets(data, user, budget)
                cfg = train_config(config, seed, arm=arm)
                identity = dict(stage='label_budget_fitting', data_fingerprints=data['data_fingerprints'],
                                **suite['audit'])
                initialization = None if arm == 'target_only' else init
                if initialization is not None:
                    _require(initialization)
                fit_publication_budget(budget_dir(config, arm, budget, seed, user), suite, cfg, identity, device,
                                       initialization=initialization)
            else:
                raise SystemExit(f'Unknown stage {stage}')
    print(f'Done in {(time.time() - started) / 60:.1f} min', flush=True)


def _require(path):
    if not path.is_file():
        raise SystemExit(f'Initialization checkpoint not found: {path}\n'
                         'Train the source model first: python scripts/train.py --config configs/source_pretrain.yaml')


if __name__ == '__main__':
    main()
