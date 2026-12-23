"""
Helpful plots to make.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import sklearn.decomposition
from matplotlib.colors import LogNorm

from . import data_utils
from . import models
from . import utils


def set_rc_params(for_slides=False):
    if for_slides:
        plt.rcParams['lines.linewidth'] = 2
        plt.rcParams['axes.linewidth'] = 2
        plt.rcParams['xtick.major.width'] = 2
        plt.rcParams['ytick.major.width'] = 2
        plt.rcParams['xtick.minor.width'] = 2
        plt.rcParams['ytick.minor.width'] = 2
        plt.rcParams['grid.linewidth'] = 2
        plt.rcParams['font.size'] = 24
        plt.rcParams['xtick.labelsize'] = 24
        plt.rcParams['ytick.labelsize'] = 24
        plt.rcParams['axes.labelsize'] = 24
        plt.rcParams['legend.fontsize'] = 24
        plt.rcParams['figure.dpi'] = 150
    else:
        plt.rcParams['lines.linewidth'] = 0.25
        plt.rcParams['axes.linewidth'] = 0.25
        plt.rcParams['xtick.major.width'] = 0.25
        plt.rcParams['ytick.major.width'] = 0.25
        plt.rcParams['xtick.minor.width'] = 0.25
        plt.rcParams['ytick.minor.width'] = 0.25
        plt.rcParams['grid.linewidth'] = 0.25
        plt.rcParams['font.size'] = 8
        plt.rcParams['xtick.labelsize'] = 5
        plt.rcParams['ytick.labelsize'] = 5
        plt.rcParams['axes.labelsize'] = 5
        plt.rcParams['legend.fontsize'] = 5
        plt.rcParams['axes.titlesize'] = 4
        plt.rcParams['figure.titlesize'] = 4
        plt.rcParams['figure.dpi'] = 150
    # set font to arial
    plt.rcParams['font.family'] = 'Arial'

    # set svg font type to none (so text is editable in Illustrator)
    plt.rcParams['svg.fonttype'] = 'none'

    # hide top and right spines by default (heatmap helpers re-enable them)
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False

    # make x and y ticks half the default length (idempotent)
    for key in ('xtick.major.size', 'ytick.major.size', 'xtick.minor.size', 'ytick.minor.size'):
        plt.rcParams[key] = plt.rcParamsDefault[key] / 2



def plot_embeddings_3d(types: list, data, model, scatter_kwargs={}, ax=None, dims_to_plot=None):

    embs = []
    for t in types:
        embs.append(model.embeddings[data.neuron_hash[t]].detach().numpy())
    embs = np.concatenate(embs)
    pca = sklearn.decomposition.PCA(n_components=embs.shape[1]).fit(embs)

    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
    
    max_range = 0
    for t in types:
        _embs = model.embeddings[data.neuron_hash[t]].detach().numpy()
        _embs = pca.transform(_embs)
        if dims_to_plot is not None:
            _embs = _embs[:, dims_to_plot]
        ax.scatter(_embs[:, 0], _embs[:, 1], _embs[:, 2], **scatter_kwargs, label=t)
        if np.max(np.abs(_embs)) > max_range:
            max_range = np.max(np.abs(_embs))  # add some padding
    
    ax.set_xlim(-max_range, max_range)
    ax.set_ylim(-max_range, max_range)
    ax.set_zlim(-max_range, max_range)
    ax.set_box_aspect([1, 1, 1])
    return ax


def plot_J_some_types(J: torch.Tensor,
                      types: list,
                      data:data_utils.ConnectivityData,
                      ax=None,
                      cell_count_in_ticks=False,
                      shuffle_within_types=False,
                      vmax=None):
    _, _, J_submatrix = plot_J(
        J,
        data,
        types=types,
        ax=ax,
        type_borders=False,
        tick_fontsize=5,
        vmax=vmax,
        dont_log=False,
        cell_count_in_ticks=cell_count_in_ticks,
        shuffle_within_types=shuffle_within_types,
        return_submatrix=True,
    )
    return J_submatrix



def stacked_bar_plot(labels: list,
                     bar_heights,
                     legends=None, ax=None, colors=None):
    """
    Make a stacked bar plot with len(labels) columns. Each column is a stack of
    bar_heights.shape[1] bars. legends are the labels for each bar in every
    column.
    """
    n_columns, n_bars_per_column = bar_heights.shape
    assert len(labels) == n_columns

    if legends is not None:
        assert len(legends) == n_bars_per_column
    
    if ax is None:
        ax = plt.gca()
    if colors is None:
        colors = plt.cm.coolwarm(np.linspace(0, 1, bar_heights.shape[1]))

    left = np.zeros(bar_heights.shape[0])

    for i in range(bar_heights.shape[1]):
        if legends is not None:
            ax.bar(labels, bar_heights[:, i], bottom=left, color=colors[i],
                   label=legends[i])
        else:
            ax.bar(labels, bar_heights[:, i], bottom=left, color=colors[i])
        left += bar_heights[:, i]

    # rotate xlabels
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=6)
    plt.legend()
    
    return ax


def summarize_adjacency_for_type(inquiry_type: str,
                                 data:data_utils.ConnectivityData,
                                 cutoff=0,
                                 log_scale=False,
                                 ax=None):
    """
    For cells of the given type, plot the number of synapses in and out of each other type.

    The "synapses per neuron" number for type A cells to type B cells is
    defined as the total number of synapses from A cells to B cells, divided by the number of A cells.

    Args:
        inquiry_type: the type of cells to summarize the connectivity for
        data: the ConnectivityData object
        cutoff: only show connections with more than this number of synapses per neuron
        ax: the axis to plot on
    """
    connected_types, in_out_counts = utils.get_adjacency_of_type(
        inquiry_type, data, cutoff=cutoff)

    if ax is None:
        ax = plt.figure().gca()
    else:
        plt.sca(ax)
    # print('connected types:', connected_types)
    # print('in_out_counts:', in_out_counts)
    if log_scale:
        in_out_counts = np.log10(1 + in_out_counts)
    stacked_bar_plot(connected_types, in_out_counts, colors=None, legends=['in', 'out'])
    plt.ylabel('synapses per neuron' + (' (log10 scale)' if log_scale else ''))
    plt.title(f'adjacency summary for {inquiry_type} (cutoff={cutoff})')
    plt.tight_layout()

    return connected_types, in_out_counts


def summarize_embeddings_for_types(list_of_types, model, typehash):
    _, _, V = torch.svd(model.embeddings.detach())

    sq_norm_on_top_PCs = []

    if list_of_types is None:
        list_of_types = model.type_names

    for type in list_of_types:
        type_ind = typehash[type]
        x = model.embeddings.detach()[model.onehot_types[:, type_ind].bool()].detach()
        sq_norm_on_top_PCs.append(torch.norm(x @ V, dim=0)**2 / torch.norm(x)**2)

    sq_norm_on_top_PCs = np.array(sq_norm_on_top_PCs)
    for type in list_of_types:
        ind = typehash[type]
        print(type)
        print(model.embeddings[model.onehot_types[:, ind].bool()].detach().numpy())

    sq_norm_on_top_PCs = np.array(sq_norm_on_top_PCs)

    plt.figure(figsize=(20, 3))
    _ = stacked_bar_plot(sq_norm_on_top_PCs, list_of_types, colors=None)
    _ = plt.xticks(rotation=45)


def plot_J(J, data: data_utils.ConnectivityData,
           types: list=None,
           N_per_type=None,
           ax=None,
           type_borders=True,
           tick_fontsize=5,
           vmax=None,
           dont_log=False,
           cell_count_in_ticks=False,
           shuffle_within_types=False,
           show_ticks=True,
           return_submatrix=False):
    if ax is None:
        ax = plt.figure().gca()

    plt.sca(ax)

    if types is None:
        types = data.types

    neuron_inds = []
    for t in types:
        if shuffle_within_types:
            neuron_inds.append(data.neuron_hash[t][np.random.permutation(len(data.neuron_hash[t]))])
        else:
            neuron_inds.append(data.neuron_hash[t])
    neuron_inds = np.concatenate(neuron_inds)

    if N_per_type is None:
        N_per_type = np.array([len(data.neuron_hash[t]) for t in types])
    if len(types) != len(N_per_type):
        raise ValueError('types and N_per_type must have the same length')

    all_type_inds = np.array([data.type_hash[t] for t in types])
    all_onehots = data.onehot_types[neuron_inds][:, all_type_inds]
    tick_inds, tick_labels = utils.tick_maker(
        types, all_onehots, include_counts=cell_count_in_ticks
    )

    J_subset = J[neuron_inds][:, neuron_inds]

    if dont_log:
        plt.imshow(J_subset, cmap='gray_r', interpolation='none', vmax=vmax)
    else:
        plt.imshow(np.log(1 + J_subset), cmap='gray_r', interpolation='none', vmax=vmax)
    plt.gca().spines[['top', 'right']].set_visible(True)

    if type_borders:
        sum_till_now = 0
        for i in range(0, len(N_per_type) - 1):
            sum_till_now += N_per_type[i]
            plt.axvline(sum_till_now - 0.5, color='k', lw=0.1, alpha=0.2)
            plt.axhline(sum_till_now - 0.5, color='k', lw=0.1, alpha=0.2)

    if show_ticks:
        plt.xticks(tick_inds, tick_labels, rotation=90, fontsize=tick_fontsize)
        plt.yticks(tick_inds, tick_labels, rotation=0, fontsize=tick_fontsize)
    else:
        plt.xticks([])
        plt.yticks([])

    if return_submatrix:
        return tick_inds, tick_labels, J_subset
    return tick_inds, tick_labels


def plot_J_from_to_types(J,
                         data: data_utils.ConnectivityData,
                         from_types: list,
                         to_types: list,
                         ax=None,
                         tick_fontsize=5,
                         vmax=None,
                         dont_log=False,
                         cell_count_in_ticks=False,
                         shuffle_within_types=False,
                         show_ticks=True,
                         type_borders=True,
                         return_submatrix=False):
    """
    Plot the submatrix of J with rows from from_types and columns from to_types.

    Args:
        J: full connectivity matrix
        data: ConnectivityData object
        from_types: list of source types (rows)
        to_types: list of target types (columns)
    """
    if ax is None:
        ax = plt.figure().gca()

    plt.sca(ax)

    row_inds = []
    for t in from_types:
        if shuffle_within_types:
            row_inds.append(data.neuron_hash[t][np.random.permutation(len(data.neuron_hash[t]))])
        else:
            row_inds.append(data.neuron_hash[t])
    row_inds = np.concatenate(row_inds)

    col_inds = []
    for t in to_types:
        if shuffle_within_types:
            col_inds.append(data.neuron_hash[t][np.random.permutation(len(data.neuron_hash[t]))])
        else:
            col_inds.append(data.neuron_hash[t])
    col_inds = np.concatenate(col_inds)

    n_from_per_type = np.array([len(data.neuron_hash[t]) for t in from_types])
    n_to_per_type = np.array([len(data.neuron_hash[t]) for t in to_types])

    from_type_inds = np.array([data.type_hash[t] for t in from_types])
    to_type_inds = np.array([data.type_hash[t] for t in to_types])
    from_onehots = data.onehot_types[row_inds][:, from_type_inds]
    to_onehots = data.onehot_types[col_inds][:, to_type_inds]
    y_tick_inds, y_tick_labels = utils.tick_maker(
        from_types, from_onehots, include_counts=cell_count_in_ticks
    )
    x_tick_inds, x_tick_labels = utils.tick_maker(
        to_types, to_onehots, include_counts=cell_count_in_ticks
    )

    J_subset = J[row_inds][:, col_inds]

    if dont_log:
        plt.imshow(J_subset, cmap='gray_r', interpolation='none', vmax=vmax, aspect='equal')
    else:
        plt.imshow(np.log(1 + J_subset), cmap='gray_r', interpolation='none', vmax=vmax, aspect='equal')
    plt.gca().spines[['top', 'right']].set_visible(True)

    if type_borders:
        sum_rows = 0
        for i in range(len(n_from_per_type) - 1):
            sum_rows += n_from_per_type[i]
            plt.axhline(sum_rows - 0.5, color='k', lw=0.1, alpha=0.2)

        sum_cols = 0
        for i in range(len(n_to_per_type) - 1):
            sum_cols += n_to_per_type[i]
            plt.axvline(sum_cols - 0.5, color='k', lw=0.1, alpha=0.2)

    if show_ticks:
        plt.xticks(x_tick_inds, x_tick_labels, rotation=90, fontsize=tick_fontsize)
        plt.yticks(y_tick_inds, y_tick_labels, rotation=0, fontsize=tick_fontsize)
    else:
        plt.xticks([])
        plt.yticks([])

    if return_submatrix:
        return x_tick_inds, x_tick_labels, y_tick_inds, y_tick_labels, J_subset
    return x_tick_inds, x_tick_labels, y_tick_inds, y_tick_labels


def plot_embeddings_in_2d(types, data, model, ax=None, center_embs=False, scatter_kwargs={}):

    if type(types) is str:
        types = [types]
    if ax is None:
        plt.gca()
    else:
        plt.sca(ax)
    for i, t in enumerate(types):
        embs = model.embeddings[data.neuron_hash[t]]
        if center_embs:
            embs = embs - torch.mean(embs)
        embs_2d, _, _ = utils.solve_shadowmatic2(embs, nseeds_to_try=50)
        
        plt.scatter(embs_2d[:, 0], embs_2d[:, 1], label=t, **scatter_kwargs)

    unit_circle = utils.make_circle(100, wrap=True)
    plt.plot(unit_circle[:, 0], unit_circle[:, 1], 'k')
    plt.gca().set_aspect('equal', adjustable='box')


def plot_J_between_types(J, data, typeA:str, typeB:str, log_J=False, combine=False):
    """
    Plot the connectivity matrix between two types of neurons.
    """
    A2B = J[data.neuron_hash[typeA]][:, data.neuron_hash[typeB]]
    B2A = J[data.neuron_hash[typeB]][:, data.neuron_hash[typeA]]

    def imshow(x):
        plt.imshow(x, cmap='gray_r', aspect='auto', interpolation='none')
        plt.gca().spines[['top', 'right']].set_visible(True)

    if combine and log_J:
        plt.figure()
        imshow(np.log(1 + A2B + B2A.T))
        plt.xlabel(f'{typeB} neuron idx')
        plt.ylabel(f'{typeA} neuron idx')
        plt.colorbar()
    elif combine and not log_J:
        plt.figure()
        imshow(A2B + B2A.T)
        plt.xlabel(f'{typeB} neuron idx')
        plt.ylabel(f'{typeA} neuron idx')
        plt.colorbar()
    else:
        _, axes = plt.subplots(1, 2, figsize=(4, 2))
        plt.sca(axes[0])
        imshow(np.log(1 + A2B)) if log_J else imshow(A2B)
        plt.title(f'{typeA} to {typeB}')
        plt.xlabel(f'{typeB} neuron idx')
        plt.ylabel(f'{typeA} neuron idx')
        plt.colorbar(label='log(1 + # synapses)' if log_J else '# synapses')
        plt.sca(axes[1])
        imshow(np.log(1 + B2A.T)) if log_J else imshow(B2A.T)
        plt.title(f'{typeB} to {typeA}')
        plt.xlabel(f'{typeB} neuron idx')
        plt.ylabel(f'{typeA} neuron idx')
        plt.colorbar(label='log(1 + # synapses)' if log_J else '# synapses')
        plt.tight_layout()
    return A2B, B2A