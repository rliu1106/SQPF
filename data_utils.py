# -*- coding: utf-8 -*-
import numpy as np
import torch
import random


def size_split_idx(
    dataset,
    mode='large_to_small',
    seed=None,
    val_ratio=0.1,
    test_ratio=0.1,
):
    """Create the graph-size OOD split used by PrunE.

    By default, this intentionally uses Python's global ``random`` state, just
    like PrunE's ``size_split_idx``.  Because ``main.py`` seeds ``random`` with
    the current experiment seed before loading data, the validation/test split
    follows the current run seed.  Passing ``seed`` explicitly remains
    available as an optional fixed-split override.

    ``small_to_large`` trains on smaller graphs and evaluates on larger graphs;
    ``large_to_small`` does the reverse.  Short aliases are accepted for
    backwards compatibility.
    """
    num_graphs = len(dataset)
    num_val = int(val_ratio * num_graphs)
    num_test = int(test_ratio * num_graphs)
    if num_val < 1 or num_test < 1 or num_val + num_test >= num_graphs:
        raise ValueError(
            f'Invalid split sizes for {num_graphs} graphs: '
            f'val={num_val}, test={num_test}.'
        )

    num_node_list = [data.num_nodes for data in dataset]
    # Keep NumPy's default argsort behavior to match the reference code.
    sort_list = np.argsort(num_node_list)
    held_out_size = num_val + num_test

    normalized_mode = mode.lower().replace('-', '_')
    if normalized_mode in {'small_to_large', 'sl'}:
        train_idx = sort_list[:-held_out_size]
        held_out_idx = sort_list[-held_out_size:]
    elif normalized_mode in {'large_to_small', 'ls'}:
        train_idx = sort_list[held_out_size:]
        held_out_idx = sort_list[:held_out_size]
    else:
        raise ValueError(
            "size split mode must be 'small_to_large' or 'large_to_small', "
            f'got {mode!r}.'
        )

    held_out_idx = held_out_idx.copy()
    if seed is None:
        random.shuffle(held_out_idx)
    else:
        random.Random(seed).shuffle(held_out_idx)
    valid_idx = held_out_idx[:num_val]
    test_idx = held_out_idx[num_val:num_val + num_test]

    return {
        'train': torch.as_tensor(train_idx.copy(), dtype=torch.long),
        'valid': torch.as_tensor(valid_idx.copy(), dtype=torch.long),
        'test': torch.as_tensor(test_idx.copy(), dtype=torch.long),
    }
