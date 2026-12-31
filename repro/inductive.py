"""Strictly inductive fold construction for the inward-only MIMIC template graphs.

Shared nodes are message sources, never targets, so patients in a split cannot
exchange information. No validation/test node, triple, numeric value, or
unseen predicate contributes to training. Train-fitted numeric transformations
and fixed shared-node embeddings are reused at inference. Unknown shared
terms have zero vectors; unseen relation types fail closed rather than silently
change a graph's semantics.
"""
from dataclasses import dataclass
import numpy as np
from foldstd import node_owner, parse_literals, foldwise_numeric


@dataclass
class Graph:
    edge_index: np.ndarray
    edge_type: np.ndarray
    x: np.ndarray
    numeric: np.ndarray
    patients: np.ndarray


def make_fold(names, relations, triples, patient_nodes, tr, va, te, dim=32, seed=0):
    owner = node_owner(names)
    triples = np.asarray(triples, dtype=np.int64)
    tr, va, te = (np.asarray(a, dtype=np.int64) for a in (tr, va, te))
    patients = np.asarray(patient_nodes)
    all_ids = np.concatenate((tr, va, te))
    if sorted(all_ids.tolist()) != list(range(len(patients))):
        raise ValueError("splits must partition patients")
    if not np.array_equal(owner[patients], np.arange(len(patients))):
        raise ValueError("patient node ordering mismatch")
    so, oo = owner[triples[:, 0]], owner[triples[:, 2]]
    if np.any(so < 0) or np.any(so >= len(patients)) or np.any((oo >= 0) & (so != oo)):
        raise ValueError("only inward-only graphs with patient-owned subjects and no cross-patient edges are supported")
    train_rows = triples[np.isin(so, tr)]
    used_rel = sorted(set(train_rows[:, 1]), key=lambda i: relations[i])
    rel_map = {r: i for i, r in enumerate(used_rel)}
    if any(r not in rel_map for r in triples[:, 1]):
        raise ValueError("relation absent from training; define a schema-level policy before evaluating")
    # Fit on distinct training literals, in the original triple direction.
    z, _ = foldwise_numeric(len(names), parse_literals(names), owner, triples, tr)
    # Random vectors only for shared nonnumeric terms observed in training.
    # Sorted term order makes the draw invariant to held-out node order.
    train_nodes = np.unique(train_rows[:, [0, 2]])
    shared = sorted((i for i in train_nodes if owner[i] < 0 and '^^' not in str(names[i])),
                    key=lambda i: str(names[i]))
    rng = np.random.default_rng(seed)
    known = {i: v for i, v in zip(shared, rng.normal(size=(len(shared), dim)).astype(np.float32))}
    def graph(ids):
        rows = triples[np.isin(so, ids)]
        nodes = np.unique(np.concatenate((rows[:, [0, 2]].ravel(), patients[ids])))
        # canonical ordering, independent of global input IDs
        nodes = np.asarray(sorted(nodes, key=lambda i: str(names[i])))
        remap = {n: j for j, n in enumerate(nodes)}
        x = np.zeros((len(nodes), dim), dtype=np.float32)
        for j, n in enumerate(nodes):
            if n in known:
                x[j] = known[n]
        # Reversed edges only: shared nodes cannot receive patient messages.
        edge = np.asarray([[remap[o] for o in rows[:, 2]], [remap[s] for s in rows[:, 0]]], dtype=np.int64)
        return Graph(edge, np.asarray([rel_map[r] for r in rows[:, 1]], dtype=np.int64),
                     x, z[nodes].astype(np.float32).reshape(-1, 1),
                     np.asarray([remap[n] for n in patients[ids]], dtype=np.int64))
    return graph(tr), graph(va), graph(te), len(used_rel)
