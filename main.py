# -*- coding: utf-8 -*-
import torch
import random
import secrets
import warnings
import numpy as np
import copy 
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr

try:
    torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr])
except AttributeError:
    pass

from parse import parse_args
from logger import Logger
from dataset import get_dataloaders
from model import DualBranchModel

warnings.filterwarnings("ignore")
torch.cuda.empty_cache()

def run_single_experiment(args):
    """单次完整的端到端训练与评估流程"""
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    config_msg = (
        f"\n========== Experiment Configuration ==========\n"
        f"Dataset        : {args.dataset}\n"
        f"Domain         : {args.domain}\n"
        f"==============================================\n"
    )
    Logger.info(config_msg)

    train_loader, valid_loader, test_loader = get_dataloaders(vars(args))

    model = DualBranchModel(args).to(args.device) 
    
    model.optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=args.lr, 
        weight_decay=args.weight_decay
    )

    Logger.info("Start Training ...")

    patience = getattr(args, 'patience', 50)
    patience_counter = 0
    best_epoch = -1
    valid_metric = getattr(args, 'valid_metric', 'acc')

    for e in range(args.epochs):
        Logger.epoch_start(e)
        model.set_epoch(e)
        
        # ----------------- 训练阶段 -----------------
        model.train()
        epoch_loss = 0.0
        epoch_task_loss = 0.0  
        steps = 0
        
        for data in train_loader:
            model.optimizer.zero_grad()
            
            loss, t_loss = model.train_labelled_one_step(data)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            model.optimizer.step()
            
            epoch_loss += loss.item()
            epoch_task_loss += t_loss  
            steps += 1

        avg_loss = epoch_loss / steps if steps > 0 else 0.0
        avg_task_loss = epoch_task_loss / steps if steps > 0 else 0.0
        
        Logger.epoch_end(e, total_loss=avg_loss, task_loss=avg_task_loss)

        # 使用当前 Epoch 结束时的同一组模型参数重新遍历训练集，按类别
        # 计算因果属性/拓扑均值，供评估和下一 Epoch 的 Flashback 使用。
        model.recompute_class_prototypes(train_loader)

        # ----------------- 训练集、验证集与测试集评估 -----------------
        # 测试结果仅用于逐轮观察；模型保存和早停始终只依据验证集。
        train_score = model.evaluate_model(
            train_loader,
            metric_name=valid_metric,
        )
        val_score = model.evaluate_model(valid_loader, metric_name=valid_metric)
        test_score = model.evaluate_model(test_loader, metric_name=valid_metric)
        
        Logger.metric('train', valid_metric.upper(), train_score)
        Logger.metric('valid', valid_metric.upper(), val_score)
        Logger.metric('test', valid_metric.upper(), test_score)
        
        # ----------------- 最佳模型保存与早停 -----------------
        if val_score > model.best_val_score:
            model.best_val_score = val_score
            model.best_states = copy.deepcopy(model.state_dict())
            best_epoch = e
            patience_counter = 0  
        else:
            patience_counter += 1  
        
        if patience_counter >= patience:
            Logger.early_stop(patience_counter)
            break

    # ================= 训练结束，返回最佳结果 =================
    if model.best_states is not None:
        model.load_state_dict(model.best_states)
        # Restore all epoch-dependent coefficients to the selected checkpoint.
        model.set_epoch(best_epoch)
        Logger.info(f"Best model weights loaded from epoch {best_epoch}.")
    else:
        return 0.0

    final_val_score = model.evaluate_model(valid_loader, metric_name=valid_metric)
    final_test_score = model.evaluate_model(test_loader, metric_name=valid_metric)
    Logger.info(
        f"Final Valid perf: {final_val_score:.4f}, "
        f"Final Test perf: {final_test_score:.4f}"
    )
    Logger.best_result(final_val_score, final_test_score)
    return final_test_score

def main():
    args = parse_args()
    
    Logger.info(f"Global Init -> Dataset: {args.dataset} | Domain: {args.domain}")
    
    runs = args.runs
    test_scores = []
    run_seeds = []
    
    for r in range(runs):
        print(f"\n====================  {r+1} / {runs}  ====================")
        # 每轮从操作系统随机源独立生成，不再由命令行指定固定种子。
        args.seed = secrets.randbelow(2**31 - 1) + 1
        run_seeds.append(args.seed)
        Logger.info(f"Random Run Seed: {args.seed}")
        score = run_single_experiment(args)
        test_scores.append(score)
        
    summary_msg = (
        f"\n================ Multi-Runs Summary ================\n"
        f"Total Runs     : {runs}\n"
        f"Run Seeds      : {run_seeds}\n"
        f"Test Scores    : {[round(s, 4) for s in test_scores]}\n"
        f"Average Test   : {np.mean(test_scores):.4f} ± {np.std(test_scores):.4f}\n"
        f"==============================================\n"
    )
    Logger.info(summary_msg)

if __name__ == '__main__':
    main()
