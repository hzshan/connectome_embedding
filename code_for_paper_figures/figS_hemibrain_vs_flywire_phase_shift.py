#%%
"""
Compare central complex round-trip phase shifts between hemibrain and FlyWire
(and between the left and right hemispheres within each dataset).

Uses the L/R-split CX embeddings for both datasets (Delta7, hDelta, and vDelta
are unsplit) and computes the fitted round-trip rotation R_AB R_BA
(utils.round_trip_rotation_deg) for same-side cell-type pairs, reporting
Spearman rank correlations across datasets and hemispheres.

Produces a compact 1 x 4 comparison figure:
  1. Hemibrain: left vs right hemisphere
  2. FlyWire: left vs right hemisphere
  3. Hemibrain vs FlyWire (L/R-averaged round-trip rotations, proportional fit)
  4. Rank comparison slope chart (top pairs in hemibrain vs FlyWire)

Run from code_for_paper_figures/.
"""
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from connectome_embedding import plots, utils

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
FIGURE_PATH = 'figures/'
EMBEDDINGS = {'hemibrain': 'embeddings/CX_LRsplit_embedding.pkl',
              'FlyWire': 'embeddings/flywire_CX_LRsplit_embedding.pkl'}
MIN_SYNAPSES = 50               # type pairs with fewer A -> B synapses are left out
TOP_ROTATIONS = 30              # number of type pairs printed per dataset
TOP_K_OVERLAP = (5, 10, 20)     # hemibrain vs FlyWire: overlap of the top k pairs
TOP_K_PLOT = 15                 # slope chart shows the top pairs of either dataset
LABEL_TOP_K = 5                 # label the top k pairs in each dataset on the slope chart
EXAMPLE_LABELS = {              # highlighted example pairs on the scatter plots
    'EPG - PEN_a(PEN1)': 'EPG–PEN1',
    'EPG - PEN_b(PEN2)': 'EPG–PEN2',
    'Delta7 - PEN_b(PEN2)': 'Delta7–PEN2',
    'EPG - PFL3': 'EPG–PFL3',
}


#%% Helper functions
def mirror(t):
    return t[:-2] + {'_L': '_R', '_R': '_L'}[t[-2:]] if t.endswith(('_L', '_R')) else t


def strip_lr(t):
    return t[:-2] if t.endswith(('_L', '_R')) else t


def pair_label(a, b):
    return f'{strip_lr(a)} - {strip_lr(b)}'


def short_pair_label(pair):
    if pair in EXAMPLE_LABELS:
        return EXAMPLE_LABELS[pair]
    return (pair.replace('PEN_a(PEN1)', 'PEN1')
                .replace('PEN_b(PEN2)', 'PEN2')
                .replace(' - ', '–'))


def n_left(*names):
    return sum(t.endswith('_L') for t in names) - sum(t.endswith('_R') for t in names)


def is_cross_side(a, b):
    return ((a.endswith('_L') and b.endswith('_R'))
            or (a.endswith('_R') and b.endswith('_L')))


def mirror_pairs(names):
    """(A, B, mirror A, mirror B) for each same-side or unsplit pair whose mirror
    is a different pair and also present; each pair of pairs once, left pair first."""
    names = list(names)
    present = set(names)
    seen, out = set(), []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if is_cross_side(a, b):
                continue
            ma, mb = mirror(a), mirror(b)
            key, mirror_key = frozenset((a, b)), frozenset((ma, mb))
            if key == mirror_key or ma not in present or mb not in present or key in seen:
                continue
            seen.update((key, mirror_key))
            out.append((a, b, ma, mb) if n_left(a, b) >= n_left(ma, mb) else (ma, mb, a, b))
    return out


#%% Load embeddings and compute fitted round-trip rotations
plots.set_rc_params()
results = {}
for name, path in EMBEDDINGS.items():
    loaded = pickle.load(open(path, 'rb'))
    data = loaded['data']
    J = data.J.numpy()
    onehot = data.onehot_types.numpy()
    rotation_rt = pd.DataFrame(
        utils.round_trip_rotation_deg(loaded['model'].get_rotation_mats().detach().numpy()),
        index=data.types, columns=data.types)
    type_synapses = pd.DataFrame(onehot.T @ J @ onehot, index=data.types, columns=data.types)
    connected = pd.DataFrame(np.maximum(type_synapses.values, type_synapses.values.T) >= MIN_SYNAPSES,
                             index=data.types, columns=data.types)
    results[name] = dict(rotation_rt=rotation_rt, connected=connected)

#%% Match shared pairs (L/R-averaged) between hemibrain and FlyWire
hb, fw = results['hemibrain'], results['FlyWire']
shared_types = [t for t in hb['rotation_rt'].index if t in fw['rotation_rt'].index]
conn_both = (hb['connected'].loc[shared_types, shared_types]
             & fw['connected'].loc[shared_types, shared_types])
rt_hb = hb['rotation_rt'].loc[shared_types, shared_types]
rt_fw = fw['rotation_rt'].loc[shared_types, shared_types]

seen, avg_rows = set(), []
for a, b, ma, mb in mirror_pairs(shared_types):
    seen.update((frozenset((a, b)), frozenset((ma, mb))))
    c1, c2 = conn_both.loc[a, b], conn_both.loc[ma, mb]
    if c1 and c2:
        avg_rows.append((pair_label(a, b),
                         0.5 * (rt_hb.loc[a, b] + rt_hb.loc[ma, mb]),
                         0.5 * (rt_fw.loc[a, b] + rt_fw.loc[ma, mb])))
    elif c1:
        avg_rows.append((pair_label(a, b), rt_hb.loc[a, b], rt_fw.loc[a, b]))
    elif c2:
        avg_rows.append((pair_label(ma, mb), rt_hb.loc[ma, mb], rt_fw.loc[ma, mb]))

# Include self-mirror unsplit pairs (skipping cross-side pairs)
for i, a in enumerate(shared_types):
    for b in shared_types[i + 1:]:
        key = frozenset((a, b))
        if not is_cross_side(a, b) and key not in seen and conn_both.loc[a, b]:
            seen.add(key)
            avg_rows.append((pair_label(a, b), rt_hb.loc[a, b], rt_fw.loc[a, b]))

ranked = pd.DataFrame(avg_rows, columns=['pair', 'hemibrain', 'FlyWire'])
for name in ('hemibrain', 'FlyWire'):
    ranked[f'{name} rank'] = ranked[name].rank(ascending=False).astype(int)
n_pairs = len(ranked)

rho, p_value = stats.spearmanr(ranked['hemibrain'], ranked['FlyWire'])
print(f'{len(shared_types)} shared types, {n_pairs} L/R-averaged pairs connected in both datasets')
print(f'Spearman rank correlation (L/R avg): {rho:.2f} (p = {p_value:.1g})')
for k in TOP_K_OVERLAP:
    overlap = ((ranked['hemibrain rank'] <= k) & (ranked['FlyWire rank'] <= k)).sum()
    print(f'top {k}: {overlap} pairs in both (chance: {k * k / n_pairs:.1f})')

#%% Plot: 1 x 4 comparison figure
fig, axes = plt.subplots(1, 2 + len(results), figsize=(6.5, 1.9), dpi=300)

# Panels 1-2: left vs right hemisphere within each dataset
for ax, (name, r) in zip(axes[:len(results)], results.items()):
    rt, conn = r['rotation_rt'], r['connected']
    rows = [(pair_label(a, b), rt.loc[a, b], rt.loc[ma, mb])
            for a, b, ma, mb in mirror_pairs(rt.index)
            if conn.loc[a, b] and conn.loc[ma, mb]]
    lr = pd.DataFrame(rows, columns=['base', 'left', 'right'])
    rho_lr, p_lr = stats.spearmanr(lr['left'], lr['right'])
    diff = np.abs(lr['left'] - lr['right'])
    print(f'{name}: {len(lr)} mirror pairs, Spearman {rho_lr:.2f} (p = {p_lr:.1g}), '
          f'median |diff| {np.median(diff):.2f} deg')
    print(lr.assign(larger=lr[['left', 'right']].max(axis=1))
            .sort_values('larger', ascending=False).head(TOP_ROTATIONS // 2)
            .drop(columns=['larger']).round(1).to_string(index=False))

    limit = lr[['left', 'right']].values.max() * 1.05
    ax.scatter(lr['left'], lr['right'], s=2, color='0.3', lw=0)
    ax.plot([0, limit], [0, limit], color='gray', lw=0.5, ls='--')
    for _, row in lr[lr['base'].isin(EXAMPLE_LABELS)].iterrows():
        ax.scatter(row['left'], row['right'], s=8, color='C3', zorder=5, lw=0)
        ax.annotate(EXAMPLE_LABELS[row['base']], (row['left'], row['right']),
                    color='C3', fontsize=4, xytext=(2, -2), textcoords='offset points', va='top')
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel('left-side pair (deg)')
    ax.set_ylabel('right-side pair (deg)')
    ax.set_title(f'{name}: L vs R\n{len(lr)} pairs, ρ = {rho_lr:.2f}')

# Panel 3: hemibrain vs FlyWire (L/R-averaged, proportional fit through origin)
x_hb, y_fw = ranked['hemibrain'].values, ranked['FlyWire'].values
slope = (x_hb @ y_fw) / (x_hb @ x_hb)
x_lim, y_lim = x_hb.max() * 1.05, y_fw.max() * 1.05
ax = axes[len(results)]
ax.scatter(x_hb, y_fw, s=2, color='0.3', lw=0)
ax.plot([0, x_lim], [0, slope * x_lim], color='gray', lw=0.5, ls='--')
for _, row in ranked[ranked['pair'].isin(EXAMPLE_LABELS)].iterrows():
    ax.scatter(row['hemibrain'], row['FlyWire'], s=8, color='C3', zorder=5, lw=0)
    ax.annotate(EXAMPLE_LABELS[row['pair']], (row['hemibrain'], row['FlyWire']),
                color='C3', fontsize=4, xytext=(2, -2), textcoords='offset points', va='top')
ax.set_xlim(0, x_lim)
ax.set_ylim(0, y_lim)
ax.set_xlabel('hemibrain (deg)')
ax.set_ylabel('FlyWire (deg)')
ax.set_title(f'hemibrain vs FlyWire (L/R avg)\n{n_pairs} pairs, ρ = {rho:.2f}')

# Panel 4: rank comparison slope chart (hemibrain vs FlyWire, L/R-averaged)
ax = axes[-1]
bottom_row = 2 * TOP_K_PLOT + 2
top = ranked[(ranked['hemibrain rank'] <= TOP_K_PLOT) | (ranked['FlyWire rank'] <= TOP_K_PLOT)]
y_position = {}
for col in ('hemibrain rank', 'FlyWire rank'):
    low = top[top[col] >= bottom_row].sort_values(col).index
    y_position[col] = top[col].astype(float).copy()
    y_position[col][low] = bottom_row + np.arange(len(low))
for i, row in top.iterrows():
    both = row['hemibrain rank'] <= TOP_K_PLOT and row['FlyWire rank'] <= TOP_K_PLOT
    is_ex = row['pair'] in EXAMPLE_LABELS
    y = [y_position['hemibrain rank'][i], y_position['FlyWire rank'][i]]
    ax.plot([0, 1], y, lw=1.0 if is_ex else 0.5,
            color='C3' if both else '0.7', marker='o', ms=2.0,
            zorder=4 if is_ex else 2)
    label = short_pair_label(row['pair'])
    txt_color = 'C3' if both else '0.3'
    if row['hemibrain rank'] <= LABEL_TOP_K:
        ax.text(-0.04, y[0], label, ha='right', va='center', color=txt_color, fontsize=4)
    if row['FlyWire rank'] <= LABEL_TOP_K:
        ax.text(1.04, y[1], label, ha='left', va='center', color=txt_color, fontsize=4)
ax.axhline(bottom_row - 1, color='0.8', lw=0.4, ls=':')
ax.set_ylim(max(y_position['hemibrain rank'].max(), y_position['FlyWire rank'].max()) + 1, 0)
ax.set_xlim(-0.95, 1.95)
ax.set_xticks([0, 1])
ax.set_xticklabels(['hemibrain', 'FlyWire'])
ax.set_yticks(list(range(1, bottom_row - 1, 5)) + [bottom_row])
ax.set_yticklabels([str(r) for r in range(1, bottom_row - 1, 5)] + ['lower'])
ax.set_ylabel('rank')
ax.set_title(f'rank (top {TOP_K_PLOT}, red: in both)\nρ = {rho:.2f}')
ax.spines['bottom'].set_visible(False)

plt.tight_layout(pad=0.6)
os.makedirs(FIGURE_PATH, exist_ok=True)
plt.savefig(os.path.join(FIGURE_PATH, 'figS_hemibrain_vs_flywire_phase_shift.svg'))
