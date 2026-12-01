# -*- coding: utf-8 -*-
import sympy
import scipy.special
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_remaining_self_loops
from torch_scatter import scatter_sum

# 导入分子图特征映射字典
try:
    from GOOD.utils.data import x_map, e_map
except ImportError:
    # DrugOOD/OGB 分子具有 9 个原子字段和 3 个化学键字段；使用 OGB
    # 官方维度作为无 GOOD 环境下的兼容后备，避免多字段 embedding 越界。
    from ogb.utils.features import get_atom_feature_dims, get_bond_feature_dims

    x_map = {
        index: list(range(feature_dim))
        for index, feature_dim in enumerate(get_atom_feature_dims())
    }
    e_map = {
        index: list(range(feature_dim))
        for index, feature_dim in enumerate(get_bond_feature_dims())
    }


def calculate_theta2(d):
    """计算 Beta 小波滤波器的多项式展开系数"""
    thetas = []
    x = sympy.symbols('x')
    for i in range(d + 1):
        f = sympy.poly((x / 2) ** i * (1 - x / 2) ** (d - i) / (scipy.special.beta(i + 1, d + 1 - i)))
        coeff = f.all_coeffs()
        inv_coeff = [float(coeff[d - i]) for i in range(d + 1)]
        thetas.append(inv_coeff)
    return thetas


class PolyConv(MessagePassing):
    """基于多项式逼近的图卷积层 (完美融合边特征与数值稳定性增强)"""
    def __init__(self, in_feats, out_feats, theta, activation=F.leaky_relu, lin=False, bias=False):
        super(PolyConv, self).__init__(aggr='add')
        self._theta = theta
        self._k = len(self._theta)
        self.activation = activation
        self.lin = lin
        if self.lin:
            self.linear = nn.Linear(in_feats, out_feats, bias)
            nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        num_nodes = x.size(0)
        edge_index, edge_weight = add_remaining_self_loops(edge_index, edge_weight, fill_value=1., num_nodes=num_nodes)
        
        # 补齐 edge_attr 的自环（自环的边特征用 0 向量填补）
        if edge_attr is not None:
            num_edges = edge_attr.size(0)
            num_self_loops = edge_index.size(1) - num_edges
            if num_self_loops > 0:
                self_loop_attr = torch.zeros((num_self_loops, edge_attr.size(1)), dtype=edge_attr.dtype, device=edge_attr.device)
                edge_attr = torch.cat([edge_attr, self_loop_attr], dim=0)

        if edge_weight is None:
            edge_weight = torch.ones((edge_index.size(1),), dtype=x.dtype, device=x.device)
            
        row, col = edge_index[0], edge_index[1]
        deg = scatter_sum(edge_weight, col, dim=0, dim_size=num_nodes)
        
        # 数值防除零增强
        deg_inv_sqrt = (deg + 1e-12).pow(-0.5)
        deg_inv_sqrt[deg == 0] = 0.0
        norm = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
        
        h = self._theta[0] * x
        feat = x
        for k in range(1, self._k):
            # 将 edge_attr 传入 propagate
            msg_pass = self.propagate(edge_index, x=feat, norm=norm, edge_attr=edge_attr)
            feat = feat - msg_pass
            h = h + self._theta[k] * feat
            
        return self.activation(self.linear(h)) if self.lin else h

    def message(self, x_j, norm, edge_attr):
        # 核心改进：在消息传递时完美融合化学键特征
        if edge_attr is not None:
            x_j = F.relu(x_j + edge_attr)
        return norm.view(-1, 1) * x_j


class AtomEncoder(torch.nn.Module):
    """分子节点（原子）特征编码器"""
    def __init__(self, nhid):
        super(AtomEncoder, self).__init__()
        self.atom_embedding_list = torch.nn.ModuleList()
        feat_dims = list(map(len, x_map.values()))
        for dim in feat_dims:
            emb = torch.nn.Embedding(dim, nhid)
            torch.nn.init.xavier_uniform_(emb.weight.data)
            self.atom_embedding_list.append(emb)

    def forward(self, x):
        x_embedding = 0
        for i in range(x.shape[1]):
            x_embedding += self.atom_embedding_list[i](x[:, i].long())
        return x_embedding


class BondEncoder(torch.nn.Module):
    """分子化学键特征编码器"""
    def __init__(self, nhid):
        super(BondEncoder, self).__init__()
        self.bond_embedding_list = torch.nn.ModuleList()
        edge_feat_dims = list(map(len, e_map.values()))
        for dim in edge_feat_dims:
            emb = torch.nn.Embedding(dim, nhid)
            torch.nn.init.xavier_uniform_(emb.weight.data)
            self.bond_embedding_list.append(emb)

    def forward(self, edge_attr):
        bond_embedding = 0
        for i in range(edge_attr.shape[1]):
            bond_embedding += self.bond_embedding_list[i](edge_attr[:, i].long())
        return bond_embedding


class BWGNN(nn.Module):
    """强化版 Beta 小波主干图神经网络 (支持化学键与Dropout)"""
    def __init__(
        self,
        in_feats,
        h_feats,
        d=2,
        dropout=0.5,
        mol_encoder=False,
    ):
        super(BWGNN, self).__init__()
        self.mol_encoder = mol_encoder
        self.dropout = dropout
        
        # AtomEncoder 已在 model.py 外部调用，内部仅需实例化 BondEncoder 处理边特征
        if self.mol_encoder:
            self.bond_encoder = BondEncoder(h_feats)

        self.thetas = calculate_theta2(d=d)
        self.conv = nn.ModuleList([PolyConv(h_feats, h_feats, self.thetas[i]) for i in range(len(self.thetas))])
        
        self.linear = nn.Linear(in_feats, h_feats)
        self.linear2 = nn.Linear(h_feats, h_feats)
        self.linear3 = nn.Linear(h_feats * len(self.conv), h_feats)
        
        self.ln1 = nn.LayerNorm(h_feats)
        self.ln2 = nn.LayerNorm(h_feats)
        self.ln3 = nn.LayerNorm(h_feats)
        
        self.act = nn.ReLU()

    def forward(self, x, edge_index, edge_attr=None, edge_weight=None):
        if self.mol_encoder and edge_attr is not None:
            edge_attr = self.bond_encoder(edge_attr)
        
        h = self.linear(x)
        h = self.ln1(h)
        h = self.act(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        residual = h

        h = self.linear2(h)
        h = self.ln2(h)
        h = self.act(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        h_final = [conv(h, edge_index, edge_weight=edge_weight, edge_attr=edge_attr) for conv in self.conv]
        
        h = self.linear3(torch.cat(h_final, dim=-1))
        h = self.ln3(h)
        h = self.act(h)
        
        h = h + residual
        return h


