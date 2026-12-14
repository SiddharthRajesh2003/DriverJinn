"""
Checks that edge curvature reaches the right edges (bugs fixed 2026-12-09).

    python -m graph_builder.test_curvature_alignment

Linux only (run on the HPC before rebuilding pickles): GraphRicciCurvature's ORC workers rely on fork and
crash with an access violation on Windows.

Unweighted augmented Forman curvature has a closed form, 4 - deg(u) - deg(v) + 3 * triangles(u, v),
so any edge that receives another edge's value (or a default 0) is caught exactly.
"""
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from graph_builder.curvature_calculator import EdgeCurvature
from graph_builder.curvature_integration import CurvatureFeatureIntegrator
from graph_builder.curvature_pipeline import CurvaturePipeline
from graph_builder.schur_complement import SchurComplementAugmentation


def forman_identity(edge_index: np.ndarray, n: int) -> np.ndarray:
    deg = np.bincount(edge_index[0], minlength=n)
    A = sp.csr_matrix((np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])), shape=(n, n))
    tri = np.asarray((A @ A).multiply(A)[edge_index[0], edge_index[1]]).ravel()
    return 4 - deg[edge_index[0]] - deg[edge_index[1]] + 3 * tri


def graph(n=80, seed=0):
    G = nx.connected_watts_strogatz_graph(n, 6, 0.3, seed=seed)
    return G, pd.DataFrame(np.random.default_rng(seed).normal(size=(n, 4)), index=list(G.nodes()))


def check_original_graph():
    """Bug 1: curvature dict is keyed by node index; the old name lookup gave 0 for every edge."""
    G, df = graph()
    calc = EdgeCurvature(G, df)
    calc.calculate_edge_curvature(method='both')
    ei = np.array([[u, v] for e in G.edges() for u, v in (e, e[::-1])]).T
    data = {'edge_index': torch.tensor(ei), 'feature': torch.tensor(df.values),
            'feature_name': list(df.columns), 'node_name': [f"g{i}" for i in G.nodes()]}
    out = CurvatureFeatureIntegrator(calc, data).create_edge_features_dict()
    assert np.allclose(out['edge_forman_curvature'].numpy(), forman_identity(ei, len(G))), "original Forman misaligned"
    orc = out['edge_ollivier_curvature'].numpy()
    assert (orc != 0).mean() > 0.9 and orc.min() >= -2 and orc.max() <= 1, f"original ORC wrong: {orc.min()}..{orc.max()}"


def check_augmented_view():
    """Bugs 2 and 3: view curvature must follow edge_index order and ignore Schur strength weights."""
    G, df = graph(seed=1)
    aug_G, _, _, _ = SchurComplementAugmentation(0.2, random_seed=0, elimination_strategy='random').augment_random(
        G, torch.tensor(df.values, dtype=torch.float32), None)
    assert any(d.get('weight', 1.0) < 0.5 for *_, d in aug_G.edges(data=True)), "test needs weak fill-in edges"
    feats = torch.tensor(df.loc[sorted(aug_G.nodes())].values, dtype=torch.float32)
    curv = CurvaturePipeline.compute_augmented_curvature(SimpleNamespace(), aug_G, feats, method='both')
    ei, _, _ = SchurComplementAugmentation().to_pytorch_geometric(aug_G, None)
    forman = curv['forman_curvature'].repeat_interleave(2).numpy()     # what create_contrastive_network stores
    orc = curv['ollivier_curvature'].numpy()
    assert np.allclose(forman, forman_identity(ei.numpy(), aug_G.number_of_nodes())), "view Forman misaligned"
    assert orc.min() >= -2 and orc.max() <= 1, f"view ORC out of range: {orc.min()}..{orc.max()}"


def check_training_rejects_undirected():
    """Old pickles store one value per undirected edge; training must refuse them, not re-sort."""
    from model.train_model import preprocess_curvature_data
    ei = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    try:
        preprocess_curvature_data({'edge_index': ei, 'ollivier_curvature': torch.zeros(2)})
    except ValueError:
        return
    raise AssertionError("undirected curvature was accepted")


def check_view_diversity():
    """Priority/coarsening views used to be identical (fixed min-degree pick); they must differ, yet rebuild exactly from a seed."""
    G = nx.barabasi_albert_graph(300, 1, seed=0)                       # tree: many tied leaves, as in the real networks
    for strategy in ['priority', 'coarsening']:
        def views(seed):
            aug = SchurComplementAugmentation(0.2, random_seed=seed, elimination_strategy=strategy)
            return [set(aug.augment(G)[3]['eliminated_node_ids']) for _ in range(2)]
        a, b = views(0)
        assert a != b, f"{strategy}: both views eliminated the same nodes"
        assert views(0) == [a, b], f"{strategy}: same seed did not reproduce the views"


if __name__ == "__main__":
    check_view_diversity()                                             # Windows-safe; the ORC checks below need Linux
    check_original_graph()
    check_augmented_view()
    check_training_rejects_undirected()
    print("curvature alignment checks passed")
