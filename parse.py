# -*- coding: utf-8 -*-
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description=" Model configurations")

    # Dataset config
    parser.add_argument('--dataset', type=str, default='ec50')
    parser.add_argument('--root', default='./GOOD_data', type=str, help='directory for datasets.')
    parser.add_argument(
        '--domain', type=str, default='assay',
        help=(
            'Dataset domain. Graph-SST2: official or degree; '
            'GOOD-SST2: length.'
        ),
    )
    parser.add_argument('--shift', type=str, default='covariate')
    parser.add_argument(
        '--split_seed', type=int, default=None,
        help=(
            'Optional fixed dataset-split seed. By default the split follows '
            'the training seed, matching PrunE.'
        ),
    )
    parser.add_argument(
        '--size_split_mode', type=str, default='large_to_small',
        choices=['small_to_large', 'large_to_small'],
        help='Direction of the molecular graph-size OOD split.',
    )

    # Network config
    parser.add_argument('--nhid', type=int, default=32)
    parser.add_argument('--d', type=int, default=2, help='Polynomial degree for BWGNN')
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--weight_decay', type=float, default=1e-6)

    # Causal split and intervention objectives
    parser.add_argument('--lambda_intervention', type=float, default=0.2)
    parser.add_argument('--lambda_ratio', type=float, default=1.0)
    parser.add_argument('--initial_causal_ratio', type=float, default=0.7)
    parser.add_argument('--final_causal_ratio', type=float, default=0.5)
    parser.add_argument('--ratio_warmup_epochs', type=int, default=0)
    parser.add_argument('--ratio_anneal_epochs', type=int, default=25)
    parser.add_argument('--intervention_warmup_epochs', type=int, default=10)
    parser.add_argument('--intervention_ramp_epochs', type=int, default=20)

    # Class-prototype Flashback memory
    parser.add_argument('--memory_temperature', type=float, default=0.2)

    # Training config
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--project_layer_num', type=int, default=2)
    parser.add_argument('--runs', type=int, default=3, help='Number of independent experimental runs')  
    parser.add_argument(
        '--disable_class_balance',
        action='store_true',
        default=False,
        help='Disable inverse-frequency class weighting for classification losses.',
    )

    # System config
    return parser.parse_args()
