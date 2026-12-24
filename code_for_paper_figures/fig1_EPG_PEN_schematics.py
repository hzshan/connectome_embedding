#%%
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from connectome_embedding import utils, models, anatomy
import pickle
from connectome_embedding import plots

plots.set_rc_params()

FIGURE_PATH = 'figures/'
embedding_name = 'embeddings/legacy/' + \
'embedding_AllCX_D5_LRsplit_woDelta7_031225.pkl'
# embedding_name = 'embeddings/legacy/embedding_AllCX_D5_noLRsplit_030625.pkl'
model_and_data = pickle.load(open(embedding_name, 'rb'))
model = model_and_data['model']
data = model_and_data['data']

sorted_inds = utils.sort_embeddings(model.embeddings, data)
sorted_Adj = data.J[sorted_inds][:, sorted_inds]

#%%
EPG_inds = np.hstack((data.neuron_hash['EPG_L'], 
                     data.neuron_hash['EPG_R']))
PEN_left_inds = np.hstack((data.neuron_hash['PEN_a(PEN1)_L'],
                           data.neuron_hash['PEN_b(PEN2)_L'],))
PEN_right_inds = np.hstack((data.neuron_hash['PEN_a(PEN1)_R'],
                            data.neuron_hash['PEN_b(PEN2)_R'],))

combined_inds = np.hstack((EPG_inds, PEN_left_inds, PEN_right_inds))
N_per_type = np.array([
    len(arr) for arr in [EPG_inds, PEN_left_inds, PEN_right_inds]])

# Sort each block (EPG, PEN left, PEN right) by anatomical PB glomerulus phase.
# Left PB is numbered in mirror order relative to right PB (negate L angles),
# and L/R EPG glomeruli are offset by half a wedge (~22.5 deg) in the EB, so
# applying that offset interleaves them smoothly into 16 EB phases.
labels = anatomy.anatomical_labels(data.neurons, pb_period=8)
is_left = (labels['pb_side'] == 'L').values
anat_angle = np.where(is_left, -labels['pb_angle_deg'].values - 22.5,
                      labels['pb_angle_deg'].values) % 360

sorted_inds = []
for i in range(3):
    start_ind = int(N_per_type[:i].sum())
    end_ind = int(N_per_type[:i + 1].sum())
    sub = combined_inds[start_ind:end_ind]
    # Break ties within each glomerulus by PB side, then cell type
    order = np.lexsort((data.neurons['type'].values[sub],
                        is_left[sub].astype(int),
                        anat_angle[sub]))
    sorted_inds += list(order + start_ind)
sorted_inds = np.array(sorted_inds)

np.random.seed(0)
total_shuffle_inds = np.random.permutation(len(combined_inds))
total_shuffled_J = data.J[combined_inds][:, combined_inds]

epg_inds_shuffled = EPG_inds[np.random.permutation(len(EPG_inds))]
PEN_left_inds_shuffled = PEN_left_inds[np.random.permutation(len(PEN_left_inds))]
PEN_right_inds_shuffled = PEN_right_inds[np.random.permutation(len(PEN_right_inds))]
within_type_shuffle_inds = np.concatenate([epg_inds_shuffled, PEN_left_inds_shuffled, PEN_right_inds_shuffled])
within_type_shuffled_J = data.J[within_type_shuffle_inds][:, within_type_shuffle_inds]

plt.figure(figsize=(2, 2))
plt.imshow(np.log(1 + total_shuffled_J[total_shuffle_inds][:, total_shuffle_inds].numpy()),
           aspect='equal', cmap='gray_r', interpolation='none')
cbar = plt.colorbar(ticks=[0, np.log(2), np.log(11), np.log(101)])
cbar.ax.set_yticklabels(labels=[0, 1, 10, 100], fontsize=6)
plt.tight_layout()
# plt.savefig('figures/epg_pen_fig1_full_shuffle.svg')

plt.figure(figsize=(2, 2))
plt.imshow(np.log(1 + within_type_shuffled_J),
           aspect='equal', cmap='gray_r', interpolation='none')
plt.xticks([N_per_type[0] // 2,
            N_per_type[0] + N_per_type[1] // 2,
            N_per_type[0] + N_per_type[1] + N_per_type[2] // 2],
           ['EPG', 'PEN\n(left)', 'PEN\n(right)'], fontsize=6)
plt.yticks([N_per_type[0] // 2,
            N_per_type[0] + N_per_type[1] // 2,
            N_per_type[0] + N_per_type[1] + N_per_type[2] // 2],
           ['EPG', 'PEN\n(left)', 'PEN\n(right)'], fontsize=6)
plt.axhline(y=N_per_type[0] - 0.5, color='gray', lw=0.5)
plt.axhline(y=N_per_type[0] + N_per_type[1] - 0.5, color='gray', lw=0.5)
plt.axvline(x=N_per_type[0] - 0.5, color='gray', lw=0.5)
plt.axvline(x=N_per_type[0] + N_per_type[1] - 0.5, color='gray', lw=0.5)

cbar = plt.colorbar(ticks=[0, np.log(2), np.log(11), np.log(101)])
cbar.ax.set_yticklabels(labels=[0, 1, 10, 100], fontsize=6)
plt.tight_layout()
plt.show()

sorted_J = data.J[combined_inds][:, combined_inds][sorted_inds][:, sorted_inds]

plt.figure(figsize=(2, 2))
plt.imshow(np.log(1 + sorted_J), cmap='gray_r', interpolation='none')
plt.xticks([N_per_type[0] // 2,
            N_per_type[0] + N_per_type[1] // 2,
            N_per_type[0] + N_per_type[1] + N_per_type[2] // 2],
           ['EPG', 'PEN\n(left)', 'PEN\n(right)'])
plt.yticks([N_per_type[0] // 2,
            N_per_type[0] + N_per_type[1] // 2,
            N_per_type[0] + N_per_type[1] + N_per_type[2] // 2],
           ['EPG', 'PEN\n(left)', 'PEN\n(right)'])
plt.axhline(y=N_per_type[0] - 0.5, color='gray', lw=0.5)
plt.axhline(y=N_per_type[0] + N_per_type[1] - 0.5, color='gray', lw=0.5)
plt.axvline(x=N_per_type[0] - 0.5, color='gray', lw=0.5)
plt.axvline(x=N_per_type[0] + N_per_type[1] - 0.5, color='gray', lw=0.5)

cbar = plt.colorbar(ticks=[0, np.log(2), np.log(11), np.log(101)])
cbar.ax.set_yticklabels(labels=[0, 1, 10, 100])
plt.tight_layout()
plt.show()
os.makedirs(FIGURE_PATH, exist_ok=True)
plt.savefig(os.path.join(FIGURE_PATH, 'epg_pen_fig1.svg'))