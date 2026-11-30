"""Builds the README figures in assets/ from results/*.csv."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'assets'; OUT.mkdir(exist_ok=True)
BLUE, BLUE_LIGHT, INK, INK2, GRID, BG = '#2a78d6', '#9ec3ee', '#0b0b0b', '#52514e', '#e6e5e1', '#fcfcfb'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'figure.facecolor': BG, 'axes.facecolor': BG})

# 1. how the honest CV improved, step by step
v2 = pd.read_csv(ROOT / 'results/stack_scores/k02v2.csv').set_index('name').auc
v4 = pd.read_csv(ROOT / 'results/stack_scores/k02v4.csv').set_index('name').auc
steps = [('Best single public model', v2['clean_best_single']),
         ('Mean of top-20 models', v2['clean_mean_top20']),
         ('Nested LR stack, all members', v2['clean_lr_nested_top226']),
         ('Nested LR stack, top-70', v2['clean_lr_nested_top70']),
         ('Average of 9 nested LR stacks', v4['clean_lr_grid_avg'])]
fig, ax = plt.subplots(figsize=(8.2, 3.4))
lab, val = zip(*steps[::-1])
cols = [BLUE] + [BLUE_LIGHT] * (len(val) - 1)
ax.barh(lab, val, color=cols, height=0.55, edgecolor=BG, linewidth=2)
for i, v in enumerate(val):
    ax.text(v + 0.00003, i, f'{v:.5f}', va='center', color=INK, fontsize=10)
ax.set_xlim(0.9512, 0.9530); ax.set_xticks([0.9512, 0.9516, 0.9520, 0.9524, 0.9528]); ax.set_xlabel('Out-of-fold ROC AUC (outer 5-fold CV)')
ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.tick_params(axis='y', length=0)
ax.set_title('Honest CV, from best single model to final stack', loc='left', color=INK, fontsize=12.5, pad=10)
fig.tight_layout(); fig.savefig(OUT / 'cv_progression.png', dpi=160); plt.close(fig)

# 2. CV vs public LB: clean stacks sit on the diagonal, the leaky one falls off it
s = pd.read_csv(ROOT / 'results/submissions.csv')
fig, ax = plt.subplots(figsize=(6.2, 4.4))
lo, hi = 0.9518, 0.9534
ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
ax.text(0.95305, 0.95318, 'CV = public', color=INK2, fontsize=9, rotation=36)
for _, r in s.iterrows():
    leak = 'leak' in str(r.final_pick)
    ax.scatter(r.cv_auc, r.public_lb, s=90, color=BG if leak else BLUE, edgecolor=BLUE, linewidth=2, zorder=3)
    note = {'s01': 's01 (CV slightly optimistic)', 's02': 's02 (final #2)', 's03': 's03: third-party stacks\nincluded (rejected)', 's04': 's04 (final #1)'}[r['sub']]
    dx, dy, ha = {'s01': (0.00004, -0.00010, 'left'), 's02': (-0.00005, 0.00006, 'right'),
                  's03': (-0.00005, -0.00002, 'right'), 's04': (0.00004, 0.00004, 'left')}[r['sub']]
    ax.text(r.cv_auc + dx, r.public_lb + dy, note, color=INK, fontsize=9.5, ha=ha)
ax.set_xlim(0.9522, 0.9532); ax.set_ylim(0.9518, 0.9534)
ax.set_xlabel('CV ROC AUC'); ax.set_ylabel('Public leaderboard ROC AUC')
ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.set_title('CV tracks the public board, except for the leaky stack', loc='left', color=INK, fontsize=12.5, pad=10)
fig.tight_layout(); fig.savefig(OUT / 'cv_vs_public.png', dpi=160); plt.close(fig)
print('saved', list(OUT.glob('*.png')))
