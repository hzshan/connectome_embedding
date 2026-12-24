"""
Dataset loaders returning ConnectivityData objects for connectome embedding.

Each loader takes a hyperparameter dict `hp` (see embedding_configs.py) and
optional dataset path/query keyword arguments:
  - load_hemibrain(hp, datapath='hemibrain_data/')
  - load_malecns(hp, datapath=..., annotation_file=..., weights_file=...)
  - load_flywire_cave(hp, cachepath=..., ...)
  - load_connectome(hp, **kwargs)   dispatches on hp['source']
"""
import os
import urllib.request

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from . import data_utils

DEFAULT_HEMIBRAIN_DATAPATH = 'hemibrain_data/'

DEFAULT_MALECNS_DATAPATH = os.path.expanduser('~/Dropbox/Data/data_maleCNS/')
DEFAULT_MALECNS_ANNOTATION_FILE = 'body-annotations-male-cns-v0.9-minconf-0.5.feather'
DEFAULT_MALECNS_WEIGHTS_FILE = 'connectome-weights-male-cns-v0.9-minconf-0.5.feather'

DEFAULT_FLYWIRE_DATASTACK = 'flywire_fafb_public'
DEFAULT_FLYWIRE_MATERIALIZATION = 783
DEFAULT_FLYWIRE_ANNOTATION_URL = (
    'https://raw.githubusercontent.com/flyconnectome/flywire_annotations/'
    'main/supplemental_files/Supplemental_file1_neuron_annotations.tsv'
)
DEFAULT_FLYWIRE_SYNAPSE_VIEW = 'valid_synapses_nt_np_v6'
DEFAULT_FLYWIRE_CACHEPATH = 'flywire_cave_cache/'
DEFAULT_FLYWIRE_PRE_CHUNK = 100
DEFAULT_FLYWIRE_MAX_ROWS = 500000


def load_hemibrain(hp, datapath=DEFAULT_HEMIBRAIN_DATAPATH):
    """Load hemibrain v1.2.1 CSVs from `datapath` and build ConnectivityData."""
    for fname in ('traced-neurons.csv', 'traced-total-connections.csv'):
        assert fname in os.listdir(datapath), (
            'Please download the hemibrain data from '
            'https://neuprint.janelia.org/?dataset=hemibrain:v1.2.1 and place it in '
            f'{datapath}.'
        )
    W_all, neuronsall = data_utils.get_W_all_neuronall(
        datapath, min_num_per_type=hp['min_num_per_type'])
    return data_utils.prep_connectivity_data(
        W_all, neuronsall, hp['types_wanted'], split_LR=hp['split_LR'])


def load_malecns(hp, datapath=DEFAULT_MALECNS_DATAPATH,
                 annotation_file=DEFAULT_MALECNS_ANNOTATION_FILE,
                 weights_file=DEFAULT_MALECNS_WEIGHTS_FILE):
    """Load maleCNS feather files from `datapath` and build sparse ConnectivityData."""
    ann = pd.read_feather(os.path.join(datapath, annotation_file))
    ann = ann[(ann['status'] == 'Traced') & ann['type'].notna()]
    ann = ann[~ann['type'].str.contains('_unclear')]
    neurons = ann[ann['superclass'].isin(hp['superclasses'])]

    type_counts = neurons['type'].value_counts()
    neurons = neurons[neurons['type'].isin(type_counts[type_counts >= hp['min_num_per_type']].index)]
    neurons = neurons.sort_values(['type', 'bodyId']).reset_index(drop=True)
    print(f'{len(neurons)} neurons in {neurons["type"].nunique()} types')
    print(neurons['superclass'].value_counts().to_string())

    conns = pd.read_feather(os.path.join(datapath, weights_file))
    J = data_utils.sparse_connectivity(neurons['bodyId'], conns)
    del conns
    J.setdiag(0)
    J.eliminate_zeros()

    data = data_utils.ConnectivityData(J, neurons, 'type')
    print(f'{data.N} neurons, {data.Ntype} types, {J.nnz} connected pairs, '
          f'{int(J.sum())} synapses, density {J.nnz / (data.N * (data.N - 1)):.2e}')
    return data


def load_flywire_cave(hp, datastack=DEFAULT_FLYWIRE_DATASTACK,
                      materialization=DEFAULT_FLYWIRE_MATERIALIZATION,
                      annotation_url=DEFAULT_FLYWIRE_ANNOTATION_URL,
                      synapse_view=DEFAULT_FLYWIRE_SYNAPSE_VIEW,
                      cachepath=DEFAULT_FLYWIRE_CACHEPATH,
                      pre_chunk=DEFAULT_FLYWIRE_PRE_CHUNK,
                      max_rows=DEFAULT_FLYWIRE_MAX_ROWS):
    """Load FlyWire annotations and synapses via CAVEclient (with local caching)."""
    from caveclient import CAVEclient

    os.makedirs(cachepath, exist_ok=True)
    client = CAVEclient(datastack)
    assert materialization in client.materialize.get_versions(), (
        f'Version {materialization} is not available: {client.materialize.get_versions()}'
    )

    annot_file = os.path.join(cachepath, 'neuron_annotations.tsv')
    if not os.path.isfile(annot_file):
        print('downloading', annotation_url)
        urllib.request.urlretrieve(annotation_url, annot_file)
    annot = pd.read_csv(annot_file, sep='\t', usecols=[
        'supervoxel_id', 'cell_class', hp['type_key'], 'side'])

    cx_neurons = annot[annot['cell_class'] == hp['neuron_class']].dropna(subset=[hp['type_key']])
    type_counts = cx_neurons[hp['type_key']].value_counts()
    cx_neurons = cx_neurons[cx_neurons[hp['type_key']].isin(
        type_counts[type_counts >= hp['min_num_per_type']].index)].reset_index(drop=True)

    root_file = os.path.join(cachepath, f"roots_{hp['neuron_class']}_{materialization}.npy")
    if os.path.isfile(root_file):
        roots = np.load(root_file)
    else:
        timestamp = client.materialize.get_timestamp(materialization)
        roots = np.asarray(client.chunkedgraph.get_roots(
            cx_neurons['supervoxel_id'].values, timestamp=timestamp), dtype=np.int64)
        np.save(root_file, roots)
    cx_neurons['root_id'] = roots

    cx_neurons = cx_neurons[cx_neurons['root_id'] != 0].drop_duplicates('root_id')
    cx_neurons = cx_neurons.reset_index(drop=True)
    print(f"{len(cx_neurons)} {hp['neuron_class']} neurons in "
          f"{cx_neurons[hp['type_key']].nunique()} types")

    root_ids = cx_neurons['root_id'].values
    conn_file = os.path.join(cachepath, f"synapses_{hp['neuron_class']}_{materialization}.pkl")
    if os.path.isfile(conn_file):
        conns = pd.read_pickle(conn_file)
    else:
        chunks = []
        for start in range(0, len(root_ids), pre_chunk):
            df = client.materialize.query_view(
                synapse_view,
                filter_in_dict={
                    'pre_pt_root_id': root_ids[start:start + pre_chunk],
                    'post_pt_root_id': root_ids,
                },
                select_columns=['pre_pt_root_id', 'post_pt_root_id'],
                materialization_version=materialization)
            assert len(df) < max_rows, (
                'Query hit the row limit and was truncated; lower pre_chunk.'
            )
            chunks.append(df.groupby(['pre_pt_root_id', 'post_pt_root_id']).size())
            print(f'queried {min(start + pre_chunk, len(root_ids))}/{len(root_ids)} '
                  'presynaptic neurons')
        conns = pd.concat(chunks).rename('syn_count').reset_index()
        conns.to_pickle(conn_file)

    conns = conns[conns['syn_count'] >= hp['min_syn_per_connection']]
    idx = pd.Series(np.arange(len(root_ids)), index=root_ids)
    # W[i, j] is the number of synapses from neuron j to neuron i
    cx_W = csr_matrix(
        (conns['syn_count'].values,
         (idx[conns['post_pt_root_id']].values, idx[conns['pre_pt_root_id']].values)),
        shape=(len(root_ids), len(root_ids)),
    ).toarray()
    print(f'{len(conns)} connections, {int(cx_W.sum())} synapses')

    return data_utils.prep_connectivity_data_flywire(
        cx_W, cx_neurons, hp['types_wanted'], split_LR=hp['split_LR'], type_key=hp['type_key'])


LOADERS = {
    'hemibrain': load_hemibrain,
    'malecns': load_malecns,
    'flywire_cave': load_flywire_cave,
}


def load_connectome(hp, **kwargs):
    """Load ConnectivityData for `hp` using the loader named by hp['source']."""
    source = hp['source']
    if source not in LOADERS:
        raise ValueError(f'unknown source {source!r}; one of {list(LOADERS)}')
    return LOADERS[source](hp, **kwargs)
