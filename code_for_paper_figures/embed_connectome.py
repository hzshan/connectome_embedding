#%%
"""
Unified connectome embedding script for hemibrain, FlyWire (CAVE), and maleCNS.

Select any config defined in embedding_configs.py (the config's 'source' key
chooses the loader from connectome_embedding.loaders):
  Hemibrain: 'central_complex', 'central_complex_LR_split', 'whole_hemibrain',
             'visual_projection', 'central_complex_null', 'whole_hemibrain_null'
  FlyWire:   'flywire_central_complex', 'flywire_central_complex_LR_split'
  maleCNS:   'malecns_brain'

Run from code_for_paper_figures/.
"""
import datetime
import os
import pickle

import numpy as np
import torch

from connectome_embedding import data_utils, loaders, models
import embedding_configs

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
CONFIG = 'central_complex_LR_split'
SHUFFLE_SEED = 0              # used only by *_null configs
EMBEDDING_DIR = 'embeddings/'

# Optional overrides forwarded to the selected loader (leave empty for defaults)
LOADER_KWARGS = {}


#%% Load config and connectome data
hp = embedding_configs.get_config(CONFIG, shuffle_seed=SHUFFLE_SEED)
print(CONFIG, hp)

save_path = os.path.join(EMBEDDING_DIR, hp['save_filename'])
load_if_exists = hp.get('load_if_exists', False)
if os.path.isfile(save_path) and not load_if_exists:
    raise ValueError(f'{save_path} already exists. Please delete it first.')

data = loaders.load_connectome(hp, **LOADER_KWARGS)
print(f'{data.N} neurons, {data.Ntype} types')

if hp.get('shuffle_within_blocks', False):
    shuffled_J = data_utils.shuffle_within_blocks(
        data.J.numpy(), data.onehot_types.numpy(), np.random.default_rng(hp['shuffle_seed']))
    data.J = torch.tensor(shuffled_J, dtype=data.J.dtype)
    print(f"Shuffled weights within blocks (seed {hp['shuffle_seed']})")


#%% Fit the embedding (or load existing when load_if_exists is True)
if os.path.isfile(save_path):
    saved = pickle.load(open(save_path, 'rb'))
    model, losses = saved['model'], saved['losses']
    if 'bodyId' in data.neurons.columns and 'bodyId' in saved['data'].neurons.columns:
        assert saved['data'].neurons['bodyId'].equals(data.neurons['bodyId']), (
            'saved embedding was fitted on a different selection of neurons'
        )
    if not hp.get('onehot_types_saved', True):
        model.onehot_types = data.onehot_types
    print(f'loaded {save_path}')
else:
    torch.manual_seed(hp['seed'])
    np.random.seed(hp['seed'])

    model = models.InteractionModel(
        N=data.N,
        Ntype=data.Ntype,
        D=hp['embedding_dim'],
        onehot_types=data.onehot_types,
        wrapper_fn=hp['wrapper_fn'],
    )

    def reg_fn(model: models.InteractionModel):
        return torch.mean(model.embeddings ** 2) * hp['embedding_regularizer']

    train_kwargs = {
        'loss_type': hp['loss_type'],
        'lr': hp['lr'],
        'steps': hp['steps'],
        'print_every': hp.get('print_every', 200),
        'reg_fn': reg_fn,
    }
    if 'lr_end' in hp:
        train_kwargs['lr_end'] = hp['lr_end']
    if 'pairs_per_step' in hp:
        train_kwargs['pairs_per_step'] = hp['pairs_per_step']
        train_kwargs['pair_seed'] = hp['seed']
    for key in ('tol', 'check_window', 'patience'):
        if key in hp:
            train_kwargs[key] = hp[key]

    model.use_transforms = False
    losses, embedding_norms, _ = models.train_model(model, target_mat=data.J, **train_kwargs)

    losses2 = None
    if hp.get('fit_rotations', False):
        def reg_fn_rotations(model: models.InteractionModel):
            return (torch.mean(model.rotation_params ** 2) * hp['rotation_regularizer']
                    + torch.mean(model.translation_vecs ** 2) * hp['translation_regularizer']
                    + torch.mean(model.embeddings ** 2) * hp['embedding_regularizer'])

        model.embeddings.requires_grad = False
        model.use_transforms = True
        losses2, embedding_norms2, rotation_norms2 = models.train_model(
            model, target_mat=data.J,
            loss_type=hp['loss_type'], lr=hp['lr'], print_every=100,
            reg_fn=reg_fn_rotations, steps=hp['rotation_steps'],
        )
    elif not hp.get('connectivity_saved', True):
        model.params = [
            p for p in model.params
            if p is not model.rotation_params and p is not model.translation_vecs
        ]
        model.rotation_params, model.translation_vecs = None, None

    model.embeddings = model.embeddings.detach()

    # Save pickle (optionally omitting large matrices for large connectomes)
    saved_J, saved_onehot = data.J, data.onehot_types
    if not hp.get('connectivity_saved', True):
        data.J = None
    if not hp.get('onehot_types_saved', True):
        data.onehot_types = None
        model.onehot_types = None

    results_to_save = {
        'time': datetime.datetime.now(),
        'model': model,
        'data': data,
        'hyperparams': hp,
        'losses': losses,
        'save_filename': hp['save_filename'],
    }
    if losses2 is not None:
        results_to_save['losses_rotations'] = losses2

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pickle.dump(results_to_save, open(save_path, 'wb'))
    data.J, data.onehot_types = saved_J, saved_onehot
    if not hp.get('onehot_types_saved', True):
        model.onehot_types = saved_onehot
    print(f'saved {save_path} ({os.path.getsize(save_path) / 1e6:.1f} MB)')

embeddings = model.embeddings.numpy()
# %%
