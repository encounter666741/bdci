# DGraph 金融反欺诈竞赛解决方案

## 目录
- [项目简介](#项目简介)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [最佳实践（第5轮 0.8191）](#最佳实践第5轮-08191)
- [后续优化建议](#后续优化建议)
- [经验总结](#经验总结)
- [文档索引](#文档索引)

## 项目简介
本项目为 2025 CCF BDCI "信也科技 DGraph 金融反欺诈图算法挑战赛" 的完整解决方案。

**当前最佳成绩**：0.81910（Stacking 集成）

## 快速开始

### 环境配置
```bash
# 创建虚拟环境
python -m venv .venv
# Windows: .venv\Scripts\activate
.venv\Scripts\activate

# 安装依赖
pip install torch==2.4.0+cu121 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
pip install torch-geometric pandas scikit-learn pyyaml loguru
```

### 训练与推理流程
```bash
# 1) 预训练（可选，GraphSAGE/DyGFormer 使用）
python -m src.training.pretrain_mae --config configs/dgraph_phase1_graphsage.yaml

# 2) 监督训练
python -m src.training.train_temporal --config configs/dgraph_phase1.yaml            # TGN
python -m src.training.train_temporal --config configs/dgraph_phase1_graphsage.yaml # GraphSAGE
python -m src.training.train_temporal --config configs/dgraph_phase1_dygformer.yaml # DyGFormer

# 3) 推理
python -m src.inference.predict --config configs/dgraph_phase1.yaml

# 4) Stacking 集成
python -m src.inference.predict_stacking --config configs/dgraph_phase1.yaml
```

## 项目结构
```
├── configs/          # 配置文件
├── src/
│   ├── data/         # 数据加载
│   ├── features/     # 特征工程
│   ├── models/       # 模型实现
│   ├── training/     # 训练脚本
│   ├── inference/    # 推理脚本
│   └── utils/        # 工具函数
├── data/             # 数据目录（raw/processed/features）
├── models/checkpoints/  # 模型权重（.gitignore）
└── outputs/submissions/ # 提交文件（.gitignore）
```

## 最佳实践（第5轮 0.8191）
**特征**：17 维原始特征 + 23 维统计特征（度数、时间、边类型分布），合计 40 维。

**模型**：
- TGN（从头训练）：val_auc ~0.824
- GraphSAGE（预训练）：val_auc ~0.823
- DyGFormer（预训练）：val_auc ~0.825

**集成**：Logistic Regression 元学习器；验证集 AUC ~0.826，测试得分 **0.8191**。

## 后续优化建议
**稳妥方案（风险低）**
1. 多随机种子：训练 5 个不同种子，简单平均（+0.003-0.008）。
2. 超参微调：learning_rate、positive_multiplier（+0.002-0.006）。
3. 集成权重优化：调整 TGN/GraphSAGE/DyGFormer 比例（+0.001-0.003）。

**探索方案（风险中）**
1. 新模型架构：GATv2、HGT（+0.005-0.012）。
2. 精选特征：只用 7 天/30 天时间窗（+0.003-0.008）。
3. 子图方法：只对关键节点做精细建模（+0.005-0.010）。

## 经验总结
**成功经验**
- 自监督预训练有效（GraphSAGE/DyGFormer）。
- 简单 Stacking 优于单模型。
- 早停和学习率调度必不可少。
- 40 维精选特征优于盲目扩展。

**失败教训**
- 大图全局特征计算不可行（太慢）。
- 稀疏时间窗特征引入噪声。
- 树模型在图数据上容易过拟合。
- 复杂集成（LGB 元学习器）反而下降。

## 文档索引
- [PROJECT_HANDOVER.md](PROJECT_HANDOVER.md)：交接与赛题记录。
- RESTORE_FIFTH_AND_FINAL.md：快速恢复指南（如需可在 docs/ 中补充）。

**最后更新**：2025-11-09  
**项目状态**：回滚到稳定版本（第 5 轮配置）

