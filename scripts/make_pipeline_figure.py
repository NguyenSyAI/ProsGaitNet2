"""Draw figures/data_pipeline.png (raw CSV -> prepared_100hz -> splits -> model)."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import _common  # noqa: F401
from src.utils.config import resolve_path

BLUE, GREEN, ORANGE, GRAY = '#e8f0f8', '#e7f4ea', '#fbeedd', '#f2f2f2'


def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.02',
                                fc=color, ec='#4a5560', lw=1.1))
    ax.text(x + w / 2, y + h - 0.035, title, ha='center', va='top', fontsize=10.5, weight='bold')
    ax.text(x + w / 2, y + h - 0.085, body, ha='center', va='top', fontsize=8.2, linespacing=1.35)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=14, lw=1.3, color='#4a5560'))


def main():
    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.set(xlim=(0, 1.3), ylim=(0.18, 1))
    ax.axis('off')
    box(ax, 0.01, 0.70, 0.26, 0.26, 'soft_label_healthy_dataset',
        'Unimpaired source, 9 participants\n26 CSV (slow / normal / fast)\n~83 Hz (median 12 ms), Time in ms\n'
        '16 IMU channels + HS P1 P2 P3 P4 TO', BLUE)
    box(ax, 0.01, 0.30, 0.26, 0.30, 'prosthesis_dataset',
        'Prosthesis target, 3 users (data1-3)\n3 prostheses (target_data1-3)\n3 speeds -> 29 CSV\n'
        '1 file marked _nouse is excluded\n~100 Hz (median 10 ms)', ORANGE)
    box(ax, 0.34, 0.26, 0.30, 0.72, 'Notebook 01 / scripts/prepare_data.py',
        '1. Read 16 channels (float32) + 6 labels\n\n2. Linear resampling to 100 Hz\n    per recording (no extrapolation)\n\n'
        '3. Recompute |acc| and |gyro|\n    after interpolation\n\n4. Event centre = middle row of each\n'
        '    label==1 run -> nearest 10-ms bin\n    (exact times kept as references)\n\n'
        '5. Soft targets 0.1 0.3 0.7 1 0.7 0.3 0.1\n\n6. QC masks: sampling gaps > 30 ms,\n'
        '    ambiguous gait cycles\n\n7. Save one .npz per recording\n    + manifest.json (SHA-256 fingerprints)', GRAY)
    box(ax, 0.71, 0.70, 0.26, 0.28, 'prepared_100hz/',
        'source/001-026.npz\ntarget/001-028.npz\nmanifest.json\n\n'
        'time_ms, imu [N,16], event_hard/soft [N,6],\nlong_gap_mask, annotation_ambiguous_mask,\n'
        'event references (exact times)', GREEN)
    box(ax, 0.71, 0.22, 0.26, 0.41, 'Splits and windows',
        'Source: 21 train / 5 validation recordings\n(scaler fitted on the 21)\n\n'
        'Target: leave-one-user-out (T01-T03)\n  2 users -> unlabeled adaptation\n  held-out user -> test\n'
        '  (10-s prefixes reserved for\n   personalization, excluded from scoring)\n\n'
        'Input 1 s (100 x 16) -> forecast\n100 ms (10 x 6), stride 100 ms', GREEN)
    box(ax, 1.03, 0.36, 0.26, 0.36, 'ProsGaitNet',
        'Source pretraining (labeled)\n\nPopulation adaptation\n(AdaBN + GRL, unlabeled)\n\n'
        'Personalization\n(AdaBN on 10-90 s walk)\n\nBlock decoding -> event triggers', BLUE)
    arrow(ax, (0.27, 0.83), (0.34, 0.80))
    arrow(ax, (0.27, 0.45), (0.34, 0.50))
    arrow(ax, (0.64, 0.84), (0.71, 0.84))
    arrow(ax, (0.84, 0.70), (0.84, 0.63))
    arrow(ax, (0.97, 0.45), (1.03, 0.54))
    fig.tight_layout()
    out = resolve_path('figures/data_pipeline.png')
    fig.savefig(out, dpi=170)
    print('Wrote', out)


if __name__ == '__main__':
    main()
