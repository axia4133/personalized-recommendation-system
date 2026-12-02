"""Render documentation figures from committed aggregates; never access model data."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/research/2026-11-28-v1/comparison.csv'
OUTPUT = ROOT / 'docs/figures'
MODELS = [
    ('popularity_positive_count', 'Popularity'),
    ('mf_d16', 'Logistic MF'),
    ('cosine_n40_w0.9', 'Item cosine'),
    ('no_ids_seed42', 'Feature-only tower'),
]
ABLATIONS = [
    ('full', 'Full inputs'),
    ('no_genres', 'No explicit genres'),
    ('no_user_history', 'No user history'),
    ('no_item_statistics', 'No movie statistics'),
    ('no_ids', 'No learned IDs'),
]


def save(figure, name):
    figure.savefig(OUTPUT / f'{name}.png', dpi=180)
    svg_path = OUTPUT / f'{name}.svg'
    figure.savefig(svg_path, metadata={'Date': None})
    svg_path.write_text('\n'.join(line.rstrip() for line in svg_path.read_text().splitlines()) + '\n')
    plt.close(figure)


def main():
    with SOURCE.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'svg.hashsalt': 'recsys-m10'})
    OUTPUT.mkdir(exist_ok=True)
    confirm = [row for row in rows if row['stage'] == 'confirmatory_2022' and row['k'] == '20']
    assert len(confirm) == 4 and {int(row['users']) for row in confirm} == {5576}
    values = [float(next(row for row in confirm if row['model_id'] == key)['ndcg'])
              for key, _ in MODELS]
    fig, ax = plt.subplots(figsize=(9, 4.7))
    fig.subplots_adjust(left=0.25, right=0.96, top=0.78, bottom=0.23)
    fig.suptitle('Reserved 2022 confirmation · NDCG@20', x=0.06, ha='left', fontsize=16)
    fig.text(0.06, 0.86, '5,576 users · identical exhaustive historical candidates · frozen recipes', fontsize=10)
    ax.barh([label for _, label in MODELS], values, color=['#78889a']*3 + ['#147d79'], height=0.58)
    for i, value in enumerate(values):
        ax.text(value + 0.002, i, f'{value:.6f}', va='center', fontsize=10)
    ax.set_xlim(0, 0.175)
    ax.set_xlabel('Macro NDCG@20 (higher is better)')
    ax.set_axisbelow(True)
    ax.grid(axis='x', alpha=0.18)
    fig.text(0.06, 0.06, 'Warm-history cohort covers 24.76% of observed positive labels.\nRecipe comparison; no causal or all-user claim. Source: M8 comparison.csv.', fontsize=9, color='#444444')
    save(fig, 'confirmation')

    validation = [row for row in rows if row['stage'] == 'validation' and row['k'] == '20']
    samples = []
    for recipe, _ in ABLATIONS:
        cell = [row for row in validation if row['model_id'] in
                {f'{recipe}_seed{seed}' for seed in (42, 43, 44)}]
        assert len(cell) == 3
        samples.append([float(next(row for row in cell if row['seed'] == str(seed))['ndcg'])
                        for seed in (42, 43, 44)])
    fig, ax = plt.subplots(figsize=(9, 5.3))
    fig.subplots_adjust(left=0.25, right=0.96, top=0.76, bottom=0.25)
    fig.suptitle('2020 validation · retrained feature ablations', x=0.06, ha='left', fontsize=16)
    fig.text(0.06, 0.86, '5,716 users · fixed one-epoch recipes · bars: three-seed mean', fontsize=10)
    ax.barh([label for _, label in ABLATIONS], np.mean(samples, axis=1), color='#dce9e9', height=0.65)
    for j, (seed, marker, color) in enumerate([(42, 'o', '#147d79'), (43, '^', '#b65e13'), (44, 's', '#5b4b8a')]):
        ax.scatter([row[j] for row in samples], np.arange(5) + (j-1)*0.15,
                   marker=marker, color=color, s=35, label=f'Seed {seed}', zorder=3)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.22)
    ax.set_xlabel('Macro NDCG@20 (higher is better)')
    ax.grid(axis='x', alpha=0.18)
    ax.set_axisbelow(True)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.01), ncol=3, frameon=False, fontsize=9)
    fig.text(0.06, 0.045, 'Individual points are fits, not confidence limits. No-ID reduces trainable capacity.\nValidation differs from the confirmation cohort. Source: M8 comparison.csv.', fontsize=9, color='#444444')
    save(fig, 'ablations')
    manifest = {
        'source': str(SOURCE.relative_to(ROOT)),
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'matplotlib': matplotlib.__version__, 'numpy': np.__version__,
        'figures_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in sorted(OUTPUT.iterdir()) if path.suffix in {'.png', '.svg'}},
        'scope': 'Plots of archived aggregate results only; no fitting, labels, or new quality evaluation',
    }
    (OUTPUT / 'provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Rendered confirmation and ablation PNG/SVG figures from committed CSV.')


if __name__ == '__main__':
    main()
