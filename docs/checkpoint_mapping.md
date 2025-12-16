# Checkpoint 与输出文件映射表

## 第四轮训练（forth目录）文件映射

### 预训练 checkpoint 映射
| 模型 | 实际保存名 | 应使用名 | 说明 |
|------|-----------|---------|------|
| TGN | `dgraph_phase1_mae.pt` (被覆盖) | `dgraph_phase1_tgn_mae.pt` | TGN编码器预训练权重 |
| GraphSAGE | `dgraph_phase1_graphsage_mae.pt` | `dgraph_phase1_graphsage_mae.pt` | GraphSAGE编码器预训练权重 |
| DyGFormer | `dygformer_mae.pt.pt`* | `dgraph_phase1_dygformer_mae.pt` | DyGFormer编码器预训练权重 |

*注：`dygformer_mae.pt.pt` 文件名有误（双重.pt后缀），需重命名。

### 监督训练 checkpoint 映射
| 模型 | 保存名 | 输入特征维度 | 可复用性 |
|------|--------|-------------|---------|
| TGN | `dgraph_phase1_tgn_best.pt` | 40维（17原始+23增强） | ✅ 可用 |
| GraphSAGE | `dgraph_phase1_graphsage_best.pt` | 40维 | ✅ 可用 |
| DyGFormer | 未生成（训练中OOM） | - | ❌ 需重新训练 |

### 推理输出映射
| 模型 | 输出文件 | 格式 | 状态 |
|------|---------|------|------|
| TGN | `phase1_tgn.npy` | (N, 2) float32 | ✅ 已生成 |
| GraphSAGE | `phase1_graphsage.npy` | (N, 2) float32 | ✅ 已生成 |
| 集成 | `phase1_ensemble.npy` | (N, 2) float32 | ✅ 已生成（TGN+GraphSAGE） |

---

## 配置文件更新后的路径规范

### 预训练权重路径
```yaml
# configs/dgraph_phase1.yaml (TGN)
pretrain:
  output_path: models/checkpoints/dgraph_phase1_tgn_mae.pt
model:
  pretrained_encoder_path: models/checkpoints/dgraph_phase1_tgn_mae.pt

# configs/dgraph_phase1_graphsage.yaml (GraphSAGE)
pretrain:
  output_path: models/checkpoints/dgraph_phase1_graphsage_mae.pt
model:
  pretrained_encoder_path: models/checkpoints/dgraph_phase1_graphsage_mae.pt

# configs/dgraph_phase1_dygformer.yaml (DyGFormer)
pretrain:
  output_path: models/checkpoints/dgraph_phase1_dygformer_mae.pt
model:
  pretrained_encoder_path: models/checkpoints/dgraph_phase1_dygformer_mae.pt
```

### 监督训练输出
```yaml
# 所有模型按 experiment.name 自动生成
# models/checkpoints/{experiment.name}_best.pt
```

### 推理输出路径
```yaml
# TGN
inference:
  output_path: outputs/submissions/phase1_tgn.npy

# GraphSAGE
inference:
  output_path: outputs/submissions/phase1_graphsage.npy

# DyGFormer
inference:
  output_path: outputs/submissions/phase1_dygformer.npy

# 集成
ensemble:
  output_path: outputs/submissions/phase1_ensemble.npy
```

---

## 第四轮训练问题总结

### 问题 1：预训练权重被覆盖
**原因**：TGN 和 DyGFormer 的 `pretrain.output_path` 都指向 `dgraph_phase1_mae.pt`。  
**后果**：先跑的 TGN 预训练权重被 DyGFormer 覆盖；监督训练时 TGN 无法加载正确权重。  
**解决**：已修改配置，各模型使用独立的 `*_tgn_mae.pt`、`*_graphsage_mae.pt`、`*_dygformer_mae.pt`。

### 问题 2：特征维度不匹配
**原因**：第三轮 checkpoint（17维）→ 第四轮启用 feature_engineering（40维）。  
**表现**：DyGFormer 推理时报 `size mismatch for encoder.node_encoder.0.weight: torch.Size([256, 17]) from checkpoint, the shape in current model is torch.Size([256, 40])`。  
**解决**：必须用第四轮**新训练的预训练权重**，旧 checkpoint 不兼容。

### 问题 3：DyGFormer 监督训练 OOM
**原因**：`batch_size=24000`、`num_neighbors=[12,12]` 导致 Attention 层计算显存爆炸（尝试分配160GiB）。  
**临时方案**：已将 `batch_size` 下调至 9000、`num_neighbors=[8,6]`、`transformer_layers=1`。  
**长期方案**：若仍 OOM，继续降至 `batch_size=4096`、`num_neighbors=[6,4]`。

---

## 云端重新训练指令

### 步骤 1：清理并重命名旧文件（避免误用）
```bash
cd /root/autodl-tmp/2025_BDCI_Analysis/models/checkpoints
# 重命名已有的 forth 目录文件
mv forth/dygformer_mae.pt.pt forth/dgraph_phase1_dygformer_mae.pt
# 若有旧的 dgraph_phase1_mae.pt 未明确归属，备份
[ -f dgraph_phase1_mae.pt ] && mv dgraph_phase1_mae.pt dgraph_phase1_mae_old.pt
```

### 步骤 2：上传更新后的配置文件
- `configs/dgraph_phase1.yaml`
- `configs/dgraph_phase1_graphsage.yaml`
- `configs/dgraph_phase1_dygformer.yaml`

### 步骤 3：重新预训练（按正确路径）
```bash
cd /root/autodl-tmp/2025_BDCI_Analysis
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# TGN 预训练 → dgraph_phase1_tgn_mae.pt
python -m src.training.pretrain_mae --config configs/dgraph_phase1.yaml

# GraphSAGE 预训练 → dgraph_phase1_graphsage_mae.pt
python -m src.training.pretrain_mae --config configs/dgraph_phase1_graphsage.yaml

# DyGFormer 预训练 → dgraph_phase1_dygformer_mae.pt
python -m src.training.pretrain_mae --config configs/dgraph_phase1_dygformer.yaml
```

### 步骤 4：监督训练
```bash
# TGN 主干
python -m src.training.train_temporal --config configs/dgraph_phase1.yaml

# GraphSAGE 主干
python -m src.training.train_temporal --config configs/dgraph_phase1_graphsage.yaml

# DyGFormer（若预训练成功）
python -m src.training.train_temporal --config configs/dgraph_phase1_dygformer.yaml
```

### 步骤 5：推理与集成
```bash
# 单模型推理
python -m src.inference.predict --config configs/dgraph_phase1.yaml
python -m src.inference.predict --config configs/dgraph_phase1_graphsage.yaml
python -m src.inference.predict --config configs/dgraph_phase1_dygformer.yaml  # 若训练成功

# 集成推理
python -m src.inference.predict_ensemble --config configs/dgraph_phase1.yaml
```

---

## 检查清单

- [ ] 确认 `models/checkpoints/` 下有三个独立的 `*_mae.pt` 文件
- [ ] 确认 `outputs/submissions/` 下有三个独立的 `phase1_*.npy` 文件
- [ ] 验证集成脚本 `predict_ensemble.py` 引用的 checkpoint 路径正确
- [ ] 记录各模型最佳 `val_auc` 并与前几轮对比

---

## 已修正的配置差异

| 配置项 | TGN (dgraph_phase1.yaml) | GraphSAGE (dgraph_phase1_graphsage.yaml) | DyGFormer (dgraph_phase1_dygformer.yaml) |
|--------|--------------------------|------------------------------------------|------------------------------------------|
| `pretrain.output_path` | `dgraph_phase1_tgn_mae.pt` | `dgraph_phase1_graphsage_mae.pt` | `dgraph_phase1_dygformer_mae.pt` |
| `model.pretrained_encoder_path` | `dgraph_phase1_tgn_mae.pt` | `dgraph_phase1_graphsage_mae.pt` | `dgraph_phase1_dygformer_mae.pt` |
| `inference.output_path` | `phase1_tgn.npy` | `phase1_graphsage.npy` | `phase1_dygformer.npy` |
| `training.loss.type` | `cross_entropy` | `cross_entropy` | `cross_entropy` ✅ (已从focal改回) |
| `training.batch_size` | 20000 | 20000 | 9000 (因OOM调低) |
| `training.lr_scheduler` | `cosine` | `cosine` | `cosine` ✅ 新增 |
| `training.patience` | 8 | 8 | 8 ✅ 新增 |

所有配置现已统一遵循**独立路径**原则，避免互相覆盖。

