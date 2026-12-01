# -*- coding: utf-8 -*-
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch_scatter import scatter_max, scatter_sum

from nets import AtomEncoder, BWGNN


class DualBranchModel(nn.Module):
    """ST 属性边权/硬拓扑双分支模型。"""

    def __init__(self, args):
        super().__init__()
        self.device = args.device
        self.hidden_dim = args.nhid
        self.mol_encoder = args.mol_encoder

        self.memory_temperature = getattr(args, 'memory_temperature', 0.2)
        if self.memory_temperature <= 0:
            raise ValueError('memory_temperature must be positive.')
        self.lambda_intervention = getattr(args, 'lambda_intervention', 0.2)
        if not 0.0 <= self.lambda_intervention <= 1.0:
            raise ValueError('lambda_intervention must be in [0, 1].')
        self.lambda_ratio = getattr(args, 'lambda_ratio', 1.0)
        self.initial_causal_ratio = getattr(args, 'initial_causal_ratio', 0.7)
        self.final_causal_ratio = getattr(args, 'final_causal_ratio', 0.5)
        self.ratio_warmup_epochs = getattr(args, 'ratio_warmup_epochs', 0)
        self.ratio_anneal_epochs = max(
            1, getattr(args, 'ratio_anneal_epochs', 25)
        )
        self.intervention_warmup_epochs = getattr(args, 'intervention_warmup_epochs', 10)
        self.intervention_ramp_epochs = max(1, getattr(args, 'intervention_ramp_epochs', 20))
        class_weights = torch.as_tensor(
            getattr(args, 'class_weights', [1.0] * args.nclass),
            dtype=torch.float,
        )
        if getattr(args, 'disable_class_balance', False):
            class_weights = torch.ones_like(class_weights)
        if class_weights.numel() != args.nclass:
            raise ValueError(
                f'Expected {args.nclass} class weights, got '
                f'{class_weights.numel()}.'
            )
        self.register_buffer('class_weights', class_weights)

        for name, value in (
            ('initial_causal_ratio', self.initial_causal_ratio),
            ('final_causal_ratio', self.final_causal_ratio),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f'{name} must be in [0, 1], got {value}.')

        self.current_target_ratio = self.initial_causal_ratio
        self.current_lambda_intervention = 0.0

        if self.mol_encoder:
            self.node_encoder = AtomEncoder(self.hidden_dim).to(self.device)
        else:
            self.node_encoder = nn.Sequential(
                nn.Linear(args.nfeat, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            ).to(self.device)

        # 该 GNN 只为边选择器产生上下文化的节点表示。
        self.selector_gnn = BWGNN(
            self.hidden_dim,
            self.hidden_dim,
            d=args.d,
            dropout=args.dropout,
            mol_encoder=args.mol_encoder,
        ).to(self.device)
        self.edge_selector = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 2),
        ).to(self.device)
        # 两个 logit 分别表示因果类和环境类，使用相等的初始偏置。
        with torch.no_grad():
            self.edge_selector[-1].bias.zero_()

        # 因果/环境属性分支共用同一个 BWGNN。两类 ST 边权会被合成一个
        # 不相连的大图并只执行一次前向，共享参数并逐节点进行 LayerNorm。
        self.attribute_gnn = BWGNN(
            self.hidden_dim,
            self.hidden_dim,
            d=args.d,
            dropout=args.dropout,
            mol_encoder=args.mol_encoder,
        ).to(self.device)
        # 纯拓扑统计直接拼在 D 维属性表示后面；名称也用于后续解释输出。
        self.topology_feature_names = (
            'active_node_ratio',
            'selected_edge_ratio',
            'active_node_count_bounded',
            'selected_edge_count_bounded',
            'max_degree_scaled',
            'mean_degree_scaled',
            'degree_variance_scaled',
            'density',
            'open_wedge_density',
            'triangle_density',
            'cycle4_density',
            'cycle5_density',
        )
        self.topology_dim = len(self.topology_feature_names)
        # 因果/环境拓扑共用无仿射 LayerNorm，逐图归一化结构特征。
        self.topology_norm = nn.LayerNorm(
            self.topology_dim, elementwise_affine=False
        ).to(self.device)
        self.structure_pool_gate = nn.Sequential(
            nn.Linear(self.topology_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
            nn.Sigmoid(),
        ).to(self.device)
        self.representation_dim = self.hidden_dim + self.topology_dim
        # 每类保存一个原始均值属性原型和一个原始均值拓扑原型。
        # 原型由每个 Epoch 结束时的完整训练集计算，不保存实例级表示。
        self.register_buffer(
            'attribute_prototypes',
            torch.zeros(args.nclass, self.hidden_dim, device=self.device),
        )
        self.register_buffer(
            'topology_prototypes',
            torch.zeros(args.nclass, self.topology_dim, device=self.device),
        )
        self.register_buffer(
            'prototype_counts',
            torch.zeros(args.nclass, dtype=torch.long, device=self.device),
        )
        # Two-slot shared classifier:
        #   base         = [causal representation, flashback memory]
        #   intervention = [causal representation, cross-label environment]
        self.classifier_input_dim = self.representation_dim * 2

        self.cls_header = self.create_mlp(
            self.classifier_input_dim,
            self.hidden_dim,
            args.nclass,
            args.project_layer_num,
            getattr(args, 'dropout', 0.0),
        ).to(self.device)

        self.best_states = None
        self.best_val_score = -float('inf')

    @staticmethod
    def create_mlp(input_dim, hidden_dim, output_dim, num_layers, dropout=0.0):
        if num_layers <= 1:
            return nn.Sequential(nn.Linear(input_dim, output_dim))
        layers = []
        current_dim = input_dim
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(current_dim, hidden_dim), nn.ReLU()])
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, output_dim))
        return nn.Sequential(*layers)

    def set_epoch(self, epoch):
        ratio_progress = min(
            1.0,
            max(
                0.0,
                (epoch - self.ratio_warmup_epochs) / self.ratio_anneal_epochs,
            ),
        )
        self.current_target_ratio = (
            self.initial_causal_ratio
            + ratio_progress
            * (self.final_causal_ratio - self.initial_causal_ratio)
        )
        intervention_progress = min(
            1.0,
            max(
                0.0,
                (epoch - self.intervention_warmup_epochs) / self.intervention_ramp_epochs,
            ),
        )
        self.current_lambda_intervention = self.lambda_intervention * intervention_progress

    def _encode_node_features(self, x):
        if self.mol_encoder:
            return self.node_encoder(x.long())
        return self.node_encoder(x.float())

    def _unique_undirected_logits(self, edge_index, directed_logits):
        row, col = edge_index
        valid = row != col
        row, col = row[valid], col[valid]
        valid_logits = directed_logits[valid]
        if row.numel() == 0:
            return (
                edge_index.new_empty((0, 2)),
                directed_logits.new_empty((0, 2)),
                edge_index.new_empty((0,), dtype=torch.long),
                valid,
            )

        pairs = torch.stack([torch.minimum(row, col), torch.maximum(row, col)], dim=-1)
        unique_pairs, inverse = torch.unique(
            pairs, dim=0, sorted=True, return_inverse=True
        )
        num_unique = unique_pairs.size(0)
        logit_sum = scatter_sum(
            valid_logits, inverse, dim=0, dim_size=num_unique
        )
        counts = scatter_sum(
            torch.ones_like(valid_logits[:, 0]),
            inverse,
            dim=0,
            dim_size=num_unique,
        )
        return (
            unique_pairs,
            logit_sum / counts.clamp_min(1.0).unsqueeze(-1),
            inverse,
            valid,
        )

    def _softmax_edge_assignments(self, edge_logits, edge_batch):
        """Soft probabilities and an exact per-graph Top-K hard partition."""
        if edge_logits.numel() == 0:
            empty = edge_logits.new_empty((0,))
            return empty, empty, empty, empty

        probabilities = F.softmax(edge_logits, dim=-1)
        causal_prob = probabilities[:, 0]
        environment_prob = probabilities[:, 1]
        causal_hard = torch.zeros_like(causal_prob)
        scores = edge_logits[:, 0] - edge_logits[:, 1]
        for graph_id in torch.unique(edge_batch):
            indices = torch.nonzero(edge_batch == graph_id, as_tuple=True)[0]
            budget = math.floor(self.current_target_ratio * indices.numel() + 0.5)
            if budget > 0:
                selected = torch.topk(scores[indices], k=budget).indices
                causal_hard[indices[selected]] = 1.0
        environment_hard = 1.0 - causal_hard
        return causal_prob, environment_prob, causal_hard, environment_hard

    def learn_edge_masks(self, data, x_encoded, edge_attr=None):
        selector_nodes = self.selector_gnn(
            x_encoded, data.edge_index, edge_attr=edge_attr
        )
        row, col = data.edge_index
        source, target = selector_nodes[row], selector_nodes[col]
        edge_fusion = torch.cat([source, target, source * target], dim=-1)
        directed_logits = self.edge_selector(edge_fusion)
        unique_pairs, edge_logits, inverse, valid = self._unique_undirected_logits(
            data.edge_index, directed_logits
        )
        edge_batch = data.batch[unique_pairs[:, 0]]
        (
            causal_prob,
            environment_prob,
            causal_hard,
            environment_hard,
        ) = self._softmax_edge_assignments(
            edge_logits, edge_batch
        )
        # ST：前向严格等于硬掩码，反向通过软概率传递梯度。
        causal_weight = causal_hard + (causal_prob - causal_prob.detach())
        environment_weight = 1.0 - causal_weight
        # 将无向边 ST 权重还原到 PyG 的有向边顺序，供 Attribute-BWGNN 使用。
        # 输入中若已有自环，则两个属性分支都保留该自环；其余自环由
        # PolyConv 统一补充，且权重同样为 1。
        directed_causal_weight = directed_logits.new_ones(directed_logits.size(0))
        directed_environment_weight = directed_logits.new_ones(directed_logits.size(0))
        if inverse.numel() > 0:
            directed_causal_weight[valid] = causal_weight[inverse]
            directed_environment_weight[valid] = environment_weight[inverse]
        return {
            'pairs': unique_pairs,
            'causal_prob': causal_prob,
            'environment_prob': environment_prob,
            'causal_hard': causal_hard,
            'environment_hard': environment_hard,
            'directed_causal_weight': directed_causal_weight,
            'directed_environment_weight': directed_environment_weight,
        }

    @staticmethod
    def _soft_node_gate(pairs, pair_weights, num_nodes):
        """由关联软边权生成连续的节点活跃门控。"""
        incident_mass = pair_weights.new_zeros(num_nodes)
        if pairs.size(0) > 0:
            incident_mass = incident_mass.index_add(0, pairs[:, 0], pair_weights)
            incident_mass = incident_mass.index_add(0, pairs[:, 1], pair_weights)
        return 1.0 - torch.exp(-incident_mass)

    def _attribute_pool(
        self,
        node_attr,
        node_batch,
        node_gate,
        batch_size,
        topology_context,
    ):
        """Use a structure-conditioned scalar to mix raw mean and sum pools."""
        gated_nodes = node_attr * node_gate.unsqueeze(-1)
        weighted_sum = scatter_sum(
            gated_nodes,
            node_batch,
            dim=0,
            dim_size=batch_size,
        )
        gate_mass = scatter_sum(
            node_gate,
            node_batch,
            dim=0,
            dim_size=batch_size,
        ).unsqueeze(-1)
        weighted_mean = weighted_sum / gate_mass.clamp_min(1e-6)
        mean_weight = self.structure_pool_gate(topology_context)
        pooled = (
            mean_weight * weighted_mean
            + (1.0 - mean_weight) * weighted_sum
        )
        return pooled

    def _attribute_branch_nodes(self, data, x_encoded, edge_attr, masks):
        """一次共享 BWGNN 前向同时计算因果与环境节点属性。"""
        num_nodes = x_encoded.size(0)
        combined_x = torch.cat([x_encoded, x_encoded], dim=0)
        combined_edge_index = torch.cat(
            [data.edge_index, data.edge_index + num_nodes], dim=1
        )
        combined_edge_weight = torch.cat(
            [
                masks['directed_causal_weight'],
                masks['directed_environment_weight'],
            ],
            dim=0,
        )
        combined_edge_attr = (
            torch.cat([edge_attr, edge_attr], dim=0)
            if edge_attr is not None
            else None
        )
        combined_nodes = self.attribute_gnn(
            combined_x,
            combined_edge_index,
            edge_attr=combined_edge_attr,
            edge_weight=combined_edge_weight,
        )
        return combined_nodes[:num_nodes], combined_nodes[num_nodes:]

    @staticmethod
    def _combination_count(n, k):
        value = torch.ones_like(n)
        for offset in range(k):
            value = value * (n - float(offset))
        return (value / float(math.factorial(k))).clamp_min(0.0)

    def _topology_stats(
        self,
        pairs,
        edge_batch,
        hard_weights,
        node_batch,
        batch_size,
    ):
        """由前向为 0/1、反向可导的 ST 子图计算 12 维拓扑统计。"""
        num_nodes = node_batch.numel()
        dtype, device = hard_weights.dtype, node_batch.device
        nodes_per_graph = scatter_sum(
            torch.ones(num_nodes, dtype=dtype, device=device),
            node_batch,
            dim=0,
            dim_size=batch_size,
        )
        original_edges = scatter_sum(
            torch.ones_like(hard_weights),
            edge_batch,
            dim=0,
            dim_size=batch_size,
        )

        degree_hard = torch.zeros(num_nodes, dtype=dtype, device=device)
        if pairs.size(0) > 0:
            degree_hard = degree_hard.index_add(0, pairs[:, 0], hard_weights)
            degree_hard = degree_hard.index_add(0, pairs[:, 1], hard_weights)

        node_mask = (degree_hard > 0).to(dtype)
        active_nodes = scatter_sum(
            node_mask, node_batch, dim=0, dim_size=batch_size
        )
        selected_edges = scatter_sum(
            hard_weights, edge_batch, dim=0, dim_size=batch_size
        )

        active_ratio = active_nodes / nodes_per_graph.clamp_min(1.0)
        edge_ratio = selected_edges / original_edges.clamp_min(1.0)
        active_node_count_bounded = active_nodes / (active_nodes + 1.0)
        selected_edge_count_bounded = selected_edges / (selected_edges + 1.0)
        mean_degree = 2.0 * selected_edges / active_nodes.clamp_min(1.0)
        max_degree = scatter_max(
            degree_hard, node_batch, dim=0, dim_size=batch_size
        )[0]
        centered = degree_hard - mean_degree[node_batch]
        degree_variance = scatter_sum(
            centered.pow(2) * node_mask,
            node_batch,
            dim=0,
            dim_size=batch_size,
        ) / active_nodes.clamp_min(1.0)
        density = 2.0 * selected_edges / (
            active_nodes * (active_nodes - 1.0)
        ).clamp_min(1.0)

        max_degree_scaled = max_degree / (max_degree + 1.0)
        mean_degree_scaled = mean_degree / (mean_degree + 1.0)
        degree_variance_scaled = degree_variance / (degree_variance + 1.0)

        # 将 batch 内变长图填充为稠密邻接批次，一次性完成小矩阵乘法；
        # 比逐图 Python 循环更适合服务器 GPU。
        node_counts_long = scatter_sum(
            torch.ones(num_nodes, dtype=torch.long, device=device),
            node_batch,
            dim=0,
            dim_size=batch_size,
        )
        node_offsets = torch.cat([
            node_counts_long.new_zeros(1), node_counts_long.cumsum(dim=0)
        ])
        max_nodes = int(node_counts_long.max().item())
        adjacency = hard_weights.new_zeros((batch_size, max_nodes, max_nodes))
        if pairs.size(0) > 0:
            local_source = pairs[:, 0] - node_offsets[edge_batch]
            local_target = pairs[:, 1] - node_offsets[edge_batch]
            adjacency = adjacency.index_put(
                (edge_batch, local_source, local_target),
                hard_weights,
                accumulate=True,
            )
            adjacency = adjacency.index_put(
                (edge_batch, local_target, local_source),
                hard_weights,
                accumulate=True,
            )

        a2 = torch.bmm(adjacency, adjacency)
        a3 = torch.bmm(a2, adjacency)
        a4 = torch.bmm(a3, adjacency)
        a5 = torch.bmm(a4, adjacency)
        local_degree = adjacency.sum(dim=-1)
        diagonal_a3 = torch.diagonal(a3, dim1=-2, dim2=-1)
        triangle_count = diagonal_a3.sum(dim=-1) / 6.0
        wedge_count = (
            local_degree * (local_degree - 1.0) / 2.0
        ).sum(dim=-1)
        open_wedge_count = (wedge_count - 3.0 * triangle_count).clamp_min(0.0)
        cycle4_count = (
            torch.diagonal(a4, dim1=-2, dim2=-1).sum(dim=-1)
            - 2.0 * selected_edges
            - 4.0 * wedge_count
        ).div(8.0).clamp_min(0.0)
        cycle5_count = (
            torch.diagonal(a5, dim1=-2, dim2=-1).sum(dim=-1)
            - 5.0 * diagonal_a3.sum(dim=-1)
            - 5.0 * ((local_degree - 2.0) * diagonal_a3).sum(dim=-1)
        ).div(10.0).clamp_min(0.0)

        comb3 = self._combination_count(active_nodes, 3).clamp_min(1.0)
        comb4 = self._combination_count(active_nodes, 4).clamp_min(1.0)
        comb5 = self._combination_count(active_nodes, 5).clamp_min(1.0)
        open_wedge_density = open_wedge_count / (3.0 * comb3)
        triangle_density = triangle_count / comb3
        cycle4_density = cycle4_count / comb4
        cycle5_density = cycle5_count / comb5

        stats = torch.stack(
            [
                active_ratio,
                edge_ratio,
                active_node_count_bounded,
                selected_edge_count_bounded,
                max_degree_scaled,
                mean_degree_scaled,
                degree_variance_scaled,
                density,
                open_wedge_density,
                triangle_density,
                cycle4_density,
                cycle5_density,
            ],
            dim=-1,
        )
        return torch.nan_to_num(stats, nan=0.0, posinf=1.0, neginf=0.0)

    def build_branch_representations(self, data):
        edge_attr = getattr(data, 'edge_attr', None)
        x_encoded = self._encode_node_features(data.x)
        masks = self.learn_edge_masks(data, x_encoded, edge_attr=edge_attr)
        pairs = masks['pairs']
        batch_size = data.y.view(-1).size(0)
        edge_batch = (
            data.batch[pairs[:, 0]] if pairs.size(0) > 0
            else data.batch.new_empty((0,))
        )

        causal_nodes, environment_nodes = self._attribute_branch_nodes(
            data, x_encoded, edge_attr, masks
        )
        causal_node_gate = self._soft_node_gate(
            pairs, masks['causal_prob'], x_encoded.size(0)
        )
        environment_node_gate = self._soft_node_gate(
            pairs, masks['environment_prob'], x_encoded.size(0)
        )
        causal_stats = self._topology_stats(
            pairs,
            edge_batch,
            masks['causal_hard'],
            data.batch,
            batch_size,
        )
        environment_stats = self._topology_stats(
            pairs,
            edge_batch,
            masks['environment_hard'],
            data.batch,
            batch_size,
        )

        stacked_topology = torch.cat([causal_stats, environment_stats], dim=0)
        normalized_topology = self.topology_norm(stacked_topology)
        causal_topology, environment_topology = normalized_topology.chunk(2, dim=0)
        # 门控只读取各自硬子图的结构统计，输出一个图级标量 alpha。
        # alpha 越大越偏向均值池化，越小越偏向规模校准的求和池化。
        causal_attr = self._attribute_pool(
            causal_nodes,
            data.batch,
            causal_node_gate,
            batch_size,
            causal_topology,
        )
        environment_attr = self._attribute_pool(
            environment_nodes,
            data.batch,
            environment_node_gate,
            batch_size,
            environment_topology,
        )
        topology_scale = math.sqrt(float(self.topology_dim))
        causal_topology_scaled = causal_topology / topology_scale
        environment_topology_scaled = environment_topology / topology_scale
        causal_repr = torch.cat(
            [causal_attr, causal_topology_scaled], dim=-1
        )
        environment_repr = torch.cat(
            [environment_attr, environment_topology_scaled], dim=-1
        )

        original_edges = scatter_sum(
            torch.ones_like(masks['causal_prob']),
            edge_batch,
            dim=0,
            dim_size=batch_size,
        )
        soft_causal_ratio = scatter_sum(
            masks['causal_prob'],
            edge_batch,
            dim=0,
            dim_size=batch_size,
        ) / original_edges.clamp_min(1.0)
        return {
            'causal': causal_repr,
            'environment': environment_repr,
            'causal_attribute': causal_attr,
            'causal_topology': causal_topology_scaled,
            'soft_causal_ratio': soft_causal_ratio,
            'edge_probabilities': masks['causal_prob'],
        }

    def retrieve_prototype_memory(self, causal_attribute, causal_topology):
        """Softly aggregate every initialized class prototype without labels."""
        valid_classes = self.prototype_counts > 0
        if not valid_classes.any():
            return causal_attribute.new_zeros(
                causal_attribute.size(0), self.representation_dim
            )

        attribute_prototypes = self.attribute_prototypes[valid_classes]
        topology_prototypes = self.topology_prototypes[valid_classes]
        attribute_similarity = (
            F.normalize(causal_attribute, p=2, dim=-1)
            @ F.normalize(attribute_prototypes, p=2, dim=-1).t()
        )
        topology_similarity = (
            F.normalize(causal_topology, p=2, dim=-1)
            @ F.normalize(topology_prototypes, p=2, dim=-1).t()
        )
        similarity = 0.5 * (attribute_similarity + topology_similarity)
        weights = F.softmax(
            similarity / self.memory_temperature, dim=-1
        )
        memory_attribute = weights @ attribute_prototypes
        memory_topology = weights @ topology_prototypes
        return torch.cat([memory_attribute, memory_topology], dim=-1)

    @torch.no_grad()
    def recompute_class_prototypes(self, loader):
        """Recompute raw per-class mean prototypes from the training set."""
        self.eval()
        attribute_sum = torch.zeros_like(self.attribute_prototypes)
        topology_sum = torch.zeros_like(self.topology_prototypes)
        counts = torch.zeros_like(self.prototype_counts)

        for data in loader:
            data = data.to(self.device)
            labels = data.y.view(-1).long()
            representations = self.build_branch_representations(data)
            attribute_sum.index_add_(
                0,
                labels,
                representations['causal_attribute'],
            )
            topology_sum.index_add_(
                0,
                labels,
                representations['causal_topology'],
            )
            counts.index_add_(
                0, labels, torch.ones_like(labels, dtype=torch.long)
            )

        valid_classes = counts > 0
        self.attribute_prototypes.zero_()
        self.topology_prototypes.zero_()
        attribute_means = (
            attribute_sum[valid_classes]
            / counts[valid_classes].unsqueeze(-1).to(attribute_sum.dtype)
        )
        topology_means = (
            topology_sum[valid_classes]
            / counts[valid_classes].unsqueeze(-1).to(topology_sum.dtype)
        )
        self.attribute_prototypes[valid_classes] = attribute_means
        self.topology_prototypes[valid_classes] = topology_means
        self.prototype_counts.copy_(counts)

    @staticmethod
    def cross_label_environment_pairs(environment_repr, y):
        """Randomly choose an available environment from another class."""
        batch_size = y.size(0)
        different_label = y.unsqueeze(1) != y.unsqueeze(0)
        valid = different_label.any(dim=1)
        scores = torch.rand(
            batch_size, batch_size, device=y.device
        ).masked_fill(~different_label, -torch.inf)
        pair_indices = scores.argmax(dim=1)
        fallback = torch.arange(batch_size, device=y.device)
        pair_indices = torch.where(valid, pair_indices, fallback)
        return environment_repr[pair_indices], valid

    def train_labelled_one_step(self, data):
        self.train()
        data = data.to(self.device)
        y = data.y.view(-1).long()
        representations = self.build_branch_representations(data)
        causal_repr = representations['causal']
        environment_repr = representations['environment']
        memory_context = self.retrieve_prototype_memory(
            representations['causal_attribute'],
            representations['causal_topology'],
        )

        base_input = torch.cat([causal_repr, memory_context], dim=-1)
        logits_base = self.cls_header(base_input)
        loss_cls = F.cross_entropy(
            logits_base, y, weight=self.class_weights
        )

        paired_environment, valid_intervention = self.cross_label_environment_pairs(
            environment_repr, y
        )
        if self.current_lambda_intervention > 0 and valid_intervention.any():
            # Replace the normal flashback context with an environment from a
            # different label. Both paths therefore share the same 2R head.
            intervention_input = torch.cat(
                [causal_repr, paired_environment], dim=-1
            )
            logits_intervention = self.cls_header(intervention_input)
            loss_intervention = F.cross_entropy(
                logits_intervention[valid_intervention],
                y[valid_intervention],
                weight=self.class_weights,
            )
        else:
            loss_intervention = logits_base.sum() * 0.0

        # 保留现有干预调度：当前干预权重为 1-lambda，warm-up 时为 0。
        lambda_cls = 1.0 - self.current_lambda_intervention
        total_loss = (
            lambda_cls * loss_cls
            + self.current_lambda_intervention * loss_intervention
        )

        return total_loss, loss_cls.item()

    @torch.no_grad()
    def evaluate_model(self, loader, metric_name='acc'):
        self.eval()
        y_true, y_scores, y_preds = [], [], []
        for data in loader:
            data = data.to(self.device)
            y = data.y.view(-1).long()
            representations = self.build_branch_representations(data)
            causal_repr = representations['causal']
            memory_context = self.retrieve_prototype_memory(
                representations['causal_attribute'],
                representations['causal_topology'],
            )
            model_input = torch.cat([causal_repr, memory_context], dim=-1)
            logits = self.cls_header(model_input)
            y_true.append(y.cpu().numpy())
            y_preds.append(logits.argmax(dim=1).cpu().numpy())
            if metric_name == 'auc':
                probabilities = F.softmax(logits, dim=-1)
                column = 1 if probabilities.shape[1] > 1 else 0
                y_scores.append(probabilities[:, column].cpu().numpy())

        y_true = np.concatenate(y_true)
        y_preds = np.concatenate(y_preds)
        if metric_name == 'auc':
            y_scores = np.concatenate(y_scores)
            try:
                return roc_auc_score(y_true, y_scores)
            except ValueError:
                return 0.5
        return accuracy_score(y_true, y_preds)
