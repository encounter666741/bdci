# 项目交接文档

## 📊 项目现状

**比赛**：2025 CCF BDCI - 信也科技DGraph金融反欺诈图算法挑战赛  
**当前排名**：~86名  
**最高得分**：0.81910（第5轮）  
**第一名得分**：0.89  
**差距**：0.0709（7.09个百分点）

---

## ✅ 已验证有效的配置（第5轮）

### 模型架构
1. **TGN**（TemporalGraphClassifier）：TransformerConv + 时间编码
   - 从头训练（无预训练）
   - hidden_dim=256, num_layers=3, num_heads=4
   
2. **GraphSAGE**（GraphSAGEClassifier）：邻居聚合
   - 使用预训练（GraphMAE）
   - hidden_dim=256, num_layers=3
   
3. **DyGFormer**（简化版）：Encoder + Transformer Block
   - 使用预训练
   - batch_size=4096（因显存限制）

### 特征工程
- **维度**：40（17原始 + 23统计）
- **统计特征**：度数log、时间均值/方差、近期活跃度、边类型直方图

### 集成策略
- **Stacking**：Logistic Regression 元学习器
- **权重**：TGN 0.6 + GraphSAGE 0.4

### 训练参数
- epochs: 12-15
- lr: 0.0005-0.0007
- early_stopping: patience=8
- Cosine Annealing LR

---

## ❌ 已验证无效/有害的方向

### 失败的优化（导致得分下降）
1. **时间窗特征**（sixth）：稀疏性太高，引入噪声 → 0.8175 ↓
2. **图中心性**（sixth）：计算太慢（60分钟），信息增益小
3. **LightGBM树模型**（fifth_2）：元学习器过拟合 → 0.8114 ↓↓
4. **复杂Stacking**（LGB元学习器）：验证集0.904，测试集0.811

### 原因分析
- 验证集太小（8万样本），复杂模型容易过拟合
- 大图（400万节点）特征工程需要特殊处理
- 树模型在图数据上表现不如深度模型

---

## 🚀 推荐的后续优化方向

### 优先级1：多随机种子 Bagging（最稳妥）
```bash
# 训练3-5个不同随机种子的模型
for seed in 2025 2026 2027 2028 2029; do
    # 修改配置 experiment.seed
    python -m src.training.train_temporal --config configs/seed${seed}.yaml
done

# 简单平均
ensemble = mean([pred_seed2025, pred_seed2026, ...])
```

**预期提升**：+0.003-0.008  
**风险**：极低  
**耗时**：每个种子1小时，共5小时

### 优先级2：超参微调（基于第5轮）
```yaml
# 尝试的参数
hidden_dim: [256, 320, 384]
num_layers: [3, 4]
learning_rate: [0.0003, 0.0005, 0.0007]
positive_multiplier: [8, 10, 12, 15]
```

**预期提升**：+0.002-0.008  
**风险**：中等  
**耗时**：手动调参3-5轮，每轮1小时

### 优先级3：模型架构多样化
- **GATv2**：图注意力网络
- **HGT**：异构图Transformer
- **更深的MLP**：纯特征模型

**预期提升**：+0.005-0.012  
**风险**：中等  
**耗时**：2-3天

---

## 📦 GitHub 提交清单

### 核心代码文件
```
src/
├── data/dataset.py          # 数据加载（已稳定）
├── features/temporal.py     # 特征工程（回滚到40维）
├── models/
│   ├── temporal_gnn.py      # TGN/DyGFormer（回滚）
│   └── graph_sage.py        # GraphSAGE
├── training/
│   ├── pretrain_mae.py      # 预训练（已稳定）
│   └── train_temporal.py    # 监督训练（已稳定）
└── inference/
    ├── predict.py           # 单模型推理
    └── predict_stacking.py  # Stacking集成
```

### 配置文件
```
configs/
├── dgraph_phase1.yaml          # TGN（回滚到fifth）
├── dgraph_phase1_graphsage.yaml  # GraphSAGE（回滚）
└── dgraph_phase1_dygformer.yaml  # DyGFormer（回滚）
```

### 最佳checkpoint（若存在保留）
```
models/checkpoints/
├── .gitkeep
└── （历史 checkpoint 已清空，需重新训练或从 git 历史恢复）
```

### 文档
```
README.md                # 项目总结与快速开始
PROJECT_HANDOVER.md      # 本交接文档
docs/checkpoint_mapping.md   # 文件映射（如存在）
```

---

## 🎯 给队友的建议

### 立即可尝试的方向
1. **多随机种子**：最安全，几乎必然提升
2. **微调 positive_multiplier**：8, 10, 12, 15 各试一次
3. **调整集成权重**：TGN/GraphSAGE/DyGFormer 不同比例

### 需要验证的方向
1. **精选时间窗特征**：只保留最近7天/30天，不用90/180
2. **子图中心性**：只对训练集节点计算，不计算全图
3. **伪标签**：高置信测试样本加入训练

### 不建议的方向（已验证失败）
- ❌ 全图中心性（太慢）
- ❌ 复杂树模型（过拟合）
- ❌ LightGBM元学习器（过拟合）

如有问题，请参考：
- `README_FINAL.md` - 快速复现指南
- `RESTORE_FIFTH_AND_FINAL.md` - 紧急恢复方案
- `docs/checkpoint_mapping.md` - 历史记录



