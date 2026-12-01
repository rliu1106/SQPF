# -*- coding: utf-8 -*-
import os
import json
import torch
from tqdm import tqdm
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from ogb.graphproppred import PygGraphPropPredDataset
from ogb.utils import smiles2graph  

try:
    from GOOD.data.good_datasets.good_cmnist import GOODCMNIST
    from GOOD.data.good_datasets.good_motif import GOODMotif
    from GOOD.data.good_datasets.good_hiv import GOODHIV
    from GOOD.data.good_datasets.good_sst2 import GOODSST2
except ImportError:
    pass

from data_utils import size_split_idx 
from sst2_dataset import load_graph_sst2

from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage

try:
    torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])
except AttributeError:
    pass


def compute_class_weights(dataset, num_classes):
    """Compute inverse-frequency class weights from training labels only."""
    counts = torch.zeros(num_classes, dtype=torch.long)
    for item in dataset:
        labels = torch.as_tensor(item.y).view(-1)
        if labels.is_floating_point():
            labels = labels[torch.isfinite(labels)]
        labels = labels.long()
        labels = labels[(labels >= 0) & (labels < num_classes)]
        if labels.numel() > 0:
            counts += torch.bincount(labels, minlength=num_classes)

    present = counts > 0
    if not present.any():
        return torch.ones(num_classes, dtype=torch.float), counts

    # sklearn-style "balanced" weighting: N / (C * N_c).  Cross entropy's
    # weighted mean keeps the overall loss scale stable.
    total = counts[present].sum().float()
    weights = torch.zeros(num_classes, dtype=torch.float)
    weights[present] = total / (
        present.sum().float() * counts[present].float()
    )
    return weights, counts


def load_drugood_json(json_path):
    print(f"Loading DrugOOD data from {json_path}...")
    with open(json_path, 'r') as f:
        raw_data = json.load(f)
    
    train_list, val_list, test_list = [], [], []
    split_dict = raw_data.get('split', raw_data)
    
    for split_name, mol_list in split_dict.items():
        if not isinstance(mol_list, list):
            continue
            
        if split_name not in ['train', 'ood_val', 'ood_test']:
            continue
            
        print(f"Found standard split: [{split_name}] with {len(mol_list)} samples.")
        
        for item in tqdm(mol_list, desc=f"Parsing {split_name} to PyG"):
            if not isinstance(item, dict):
                continue
            
            smiles = item.get('smiles', item.get('SMILES', ''))
            if not smiles:
                continue
            
            label = item.get('cls_label', item.get('label', 0))
            
            try:
                graph = smiles2graph(smiles)
                x = torch.tensor(graph['node_feat'], dtype=torch.long)
                edge_index = torch.tensor(graph['edge_index'], dtype=torch.long)
                edge_attr = torch.tensor(graph['edge_feat'], dtype=torch.long)
                y = torch.tensor([label], dtype=torch.long)
                
                data_obj = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
                
                if split_name == 'train':
                    train_list.append(data_obj)
                elif split_name == 'ood_val':
                    val_list.append(data_obj)
                elif split_name == 'ood_test':
                    test_list.append(data_obj)
            except Exception:
                continue
                
    print(f"Official OOD Split Loaded: Train({len(train_list)}), OOD_Val({len(val_list)}), OOD_Test({len(test_list)})")
    return train_list, val_list, test_list


def get_dataloaders(args_dict):
    dataset_name = args_dict['dataset'].lower()
    workers = args_dict.get('num_workers', 4)
    
    if dataset_name in {'sst2', 'graph-sst2', 'graph_sst2'}:
        train_dataset, val_dataset, test_dataset = load_graph_sst2(
            args_dict['root'], args_dict['domain']
        )
        args_dict.update({
            'nclass': 2,
            'nfeat': train_dataset[0].x.size(1),
            'valid_metric': 'acc',
            'mol_encoder': False,
        })

    elif dataset_name in {'goodsst2', 'good-sst2', 'good_sst2'}:
        if args_dict['domain'] != 'length':
            raise ValueError('GOOD-SST2 domain must be length.')
        if args_dict['shift'] not in {'covariate', 'concept'}:
            raise ValueError(
                'GOOD-SST2 shift must be covariate or concept for OOD runs.'
            )
        dataset, _ = GOODSST2.load(
            args_dict['root'],
            domain='length',
            shift=args_dict['shift'],
            generate=False,
        )
        train_dataset = dataset['train']
        val_dataset = dataset['val']
        test_dataset = dataset['test']
        args_dict.update({
            'nclass': 2,
            'nfeat': train_dataset[0].x.size(1),
            'valid_metric': 'acc',
            'mol_encoder': False,
        })

    elif 'cmnist' in dataset_name:
        args_dict.update({
            'nclass': 10,
            'nfeat': 3,
            'valid_metric': 'acc',
            'mol_encoder': True,
        })
        dataset, _ = GOODCMNIST.load(args_dict['root'], domain=args_dict['domain'], shift=args_dict['shift'], generate=False)
        train_dataset, val_dataset, test_dataset = dataset["train"], dataset["val"], dataset["test"]

    elif 'motif' in dataset_name:
        args_dict.update({
            'nclass': 3,
            'nfeat': 1,
            'valid_metric': 'acc',
            'mol_encoder': False,
        })
        dataset, _ = GOODMotif.load(args_dict['root'], domain=args_dict['domain'], shift=args_dict['shift'], generate=False)
        train_dataset, val_dataset, test_dataset = dataset["train"], dataset["val"], dataset["test"]

    elif 'goodhiv' in dataset_name:
        args_dict.update({
            'nclass': 2,
            'valid_metric': 'auc',
            'nfeat': 9,
            'mol_encoder': True,
        })
        dataset, _ = GOODHIV.load(args_dict['root'], domain=args_dict['domain'], shift=args_dict['shift'], generate=False)
        train_dataset, val_dataset, test_dataset = dataset["train"], dataset["val"], dataset["test"]

    elif 'bbbp' in dataset_name or 'bace' in dataset_name:
        name = 'ogbg-molbbbp' if 'bbbp' in dataset_name else 'ogbg-molbace'
        dataset = PygGraphPropPredDataset(name=name, root=args_dict['root'])
        args_dict.update({
            'nclass': 2,
            'valid_metric': 'auc',
            'nfeat': 9,
            'mol_encoder': True,
        })
        if args_dict['domain'] == "scaffold":
            split_idx = dataset.get_idx_split()
        else:
            split_idx = size_split_idx(
                dataset,
                mode=args_dict.get('size_split_mode', 'large_to_small'),
                seed=args_dict.get('split_seed', None),
            )
            split_seed = args_dict.get('split_seed', None)
            split_seed_msg = (
                str(split_seed)
                if split_seed is not None
                else f"training_seed={args_dict.get('seed', 1)} (PrunE-compatible)"
            )
            print(
                'Size split -> '
                f"mode={args_dict.get('size_split_mode', 'large_to_small')} | "
                f"split_seed={split_seed_msg} | "
                f"train={len(split_idx['train'])}, "
                f"valid={len(split_idx['valid'])}, "
                f"test={len(split_idx['test'])}"
            )
        
        train_dataset = dataset[split_idx["train"]]
        val_dataset = dataset[split_idx["valid"]]
        test_dataset = dataset[split_idx["test"]]

    elif 'ec50' in dataset_name:
        args_dict.update({'nclass': 2, 'valid_metric': 'auc', 'nfeat': 9, 'mol_encoder': True})
        json_file = f"lbap_core_ec50_{args_dict['domain']}.json"
        json_path = os.path.join(args_dict['root'], json_file)
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"找不到数据集文件: {json_path}。请确认文件已放在 root 目录下。")
        train_dataset, val_dataset, test_dataset = load_drugood_json(json_path)
    else:
        raise Exception("Invalid dataset name")

    class_weights, class_counts = compute_class_weights(
        train_dataset, args_dict['nclass']
    )
    args_dict['class_weights'] = class_weights.tolist()
    print(
        'Training class balance -> '
        f'counts={class_counts.tolist()} | '
        f'CE weights={[round(value, 4) for value in class_weights.tolist()]}'
    )

    return (
        DataLoader(train_dataset, batch_size=args_dict["batch_size"], num_workers=workers, pin_memory=True, shuffle=True, persistent_workers=(workers > 0)),
        DataLoader(val_dataset, batch_size=args_dict["batch_size"], num_workers=workers, pin_memory=True, shuffle=False, persistent_workers=(workers > 0)),
        DataLoader(test_dataset, batch_size=args_dict["batch_size"], num_workers=workers, pin_memory=True, shuffle=False, persistent_workers=(workers > 0))
    )
