"""Convert a training checkpoint (best.pt) + thresholds.json into a compact release file.

python scripts/export_pretrained.py --checkpoint checkpoints/prosgaitnet/seed_42/held_out_T02/best.pt \
    --thresholds results/main/prosgaitnet/seed_42/held_out_T02/evaluation/thresholds.json \
    --seed 42 --held-out T02 --out pretrained_models/prosgaitnet_seed42_heldout-T02.pt
"""
import argparse

import _common  # noqa: F401
from src.models.loading import export_release
from src.utils.ids import USER_ALIASES, resolve_user, short_user


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--thresholds', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--held-out', required=True)
    ap.add_argument('--description', default='ProsGaitNet population checkpoint (target-population AdaBN + GRL)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    held_out = resolve_user(args.held_out)
    adapted_with = [short_user(u) for u in USER_ALIASES.values() if u != held_out]
    export_release(args.checkpoint, args.thresholds, args.out, seed=args.seed, held_out_user=short_user(held_out),
                   adapted_with_users=adapted_with, description=args.description,
                   paper='ProsGaitNet: Unsupervised Domain Adaptation and Personalization for IMU-Based Gait '
                         'Event Forecasting in Prosthesis Users')
    print('Wrote', args.out)


if __name__ == '__main__':
    main()
