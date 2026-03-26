# FunRec 项目使用指南和注意事项

## 📌 项目概述

### 项目定位
**FunRec（小麦书）** 是一个系统性的深度推荐算法实践教育项目，涵盖从传统级联架构到生成式推荐范式的完整演进过程。

### 核心特点
- **完整的技术体系**：从协同过滤、向量召回到生成式推荐的全栈覆盖
- **生产级实践**：不仅有理论框架，还有完整的工业级系统实现
- **即插即用的框架**：FunRec 库提供统一的 Python API，支持一行代码训练多个模型
- **多个数据集支持**：MovieLens、KuaiRand 等多个推荐系统基准数据集
- **教学友好**：清晰的代码结构、详细的配置管理、丰富的模型选择

---

## 🏗️ 项目架构

### 整体结构
```
├── src/funrec/              # FunRec 核心框架库
│   ├── models/              # 推荐算法模型实现（30+ 模型）
│   ├── config/              # 模型配置管理
│   ├── features/            # 特征工程模块
│   ├── training/            # 模型训练模块
│   ├── evaluation/          # 评估指标模块
│   ├── data/                # 数据加载器
│   └── experiment.py        # 实验管理（核心 API）
├── web_project/             # 生产级电影推荐系统
│   ├── backend/             # 离线训练 + 在线服务
│   ├── frontend/            # 前端交互界面
│   └── docker-compose.yaml  # 容器化部署
└── docs/                    # 在线文档和教学资源
```

### 模块职责划分

#### 1. **Models（模型层）** - 30+ 推荐算法

**召回模型：**
- DSSM: 双塔模型，用户和物品分别编码
- I2I: 物品相似度召回
- Item2Vec: 物品向量表示
- YoutubeDNN: Youtube 推荐系统的 DNN 召回部分

**排序模型：**
- DeepFM: 深度分解机，同时学习一阶和高阶特征交互
- Wide & Deep: 结合线性记忆和非线性泛化
- Din: 深度兴趣网络，注意力机制
- Dien: 动态兴趣演化网络
- DSIN: 双序列兴趣网络
- DCN: 深度交叉网络
- AutoInt: 自动特征交互
- XDeepFM: 极深分解机
- 等等（PNN、AFM、NFM 等）

**经典模型：**
- 协同过滤（User CF、Item CF）
- 矩阵分解（FunkSVD、BiasSVD）

#### 2. **Config（配置层）** - 模型超参数管理
- 每个模型对应一个 `config_*.py` 文件
- 统一的 YAML 配置 → Python 字典的映射
- 包含：数据集、特征定义、模型参数、训练超参数、评估指标

#### 3. **Features（特征工程层）**
- `FeatureColumn`: 特征列定义类（支持稀疏、稠密、变长特征）
- `processors`: 特征预处理和转换
- 嵌入维度、词汇表大小、L2 正则化等可配置

#### 4. **Training（训练层）**
- 统一的训练接口
- 支持神经网络模型（Keras/TensorFlow）和经典模型（Sklearn）
- 自动的数据预处理和模型保存

#### 5. **Evaluation（评估层）**
- CTR 预测指标：AUC、RMSE、MAE
- 排序指标：Precision@K、Recall@K、NDCG
- 多目标学习指标

---

## 🚀 快速开始

### 环境配置

#### 1. 安装依赖
```bash
# 使用 pip 安装
pip install -r requirements.txt

# 或使用 conda
conda create -n funrec python=3.8+
conda activate funrec
pip install -r requirements.txt
```

#### 2. 设置环境变量
```bash
# 创建 .env 文件（参考 .env.example）
# 设置两个关键路径：
FUNREC_RAW_DATA_PATH=/path/to/raw/data      # 原始数据目录
FUNREC_PROCESSED_DATA_PATH=/path/to/tmp     # 处理后的数据缓存目录
```

#### 3. 数据准备
- 项目支持的数据集：MovieLens（小规模、百万级）、KuaiRand 等
- 数据自动处理：模型会自动加载、预处理和缓存数据
- 数据路径在 `src/funrec/config/data_config.py` 中定义

### 核心 API 使用

#### 方式 1：一行代码运行完整实验
```python
import funrec

# 运行完整的训练-评估流程，返回评估指标
metrics = funrec.run_experiment('wide_deep', return_metrics=True)
print(metrics)
```

#### 方式 2：比较多个模型
```python
# 同时训练和评估多个模型
models = ['wide_deep', 'deepfm', 'din', 'dssm']
results = funrec.compare_models(models, return_results=True)
```

#### 方式 3：自定义流程
```python
from funrec.config import load_config
from funrec.data.loaders import load_data
from funrec.features.processors import prepare_features
from funrec.training.trainer import train_model
from funrec.evaluation import evaluate_model

# 1. 加载配置
config = load_config('deepfm')

# 2. 加载数据
train_data, test_data = load_data(config.data)

# 3. 准备特征
feature_columns, processed_data = prepare_features(
    config.features, train_data, test_data
)

# 4. 训练模型
models = train_model(
    config.training, 
    feature_columns, 
    processed_data
)

# 5. 评估模型
metrics = evaluate_model(
    models, 
    processed_data, 
    config.evaluation, 
    feature_columns
)
```

### 可用模型列表
```python
# 调用时使用这些名称：
# 召回模型：dssm, item_cf, user_cf, item2vec, fm_recall
# 排序模型：deepfm, wide_deep, din, dien, dsin, autoint, dcn, pnn
#          afm, nfm, fibinet, xdeepfm, apg, m2m, prm, prs, sdm, star
# 其他：youtubednn, dssm, sasrec, mind, hmoe, mmoe, ple, hstu
```

---

## ⚙️ 配置系统详解

### 配置三层结构

#### 第一层：数据配置 (`data_config.py`)
```python
DATASET_CONFIG = {
    "ml_latest_small_youtubednn": {
        "dataset_name": "ml_latest_small",
        "ratings": "path/to/ratings.csv",
        "movies": "path/to/movies.csv",
        # ...
    },
    "kuairand_data": { ... }
}
```

#### 第二层：特征配置 (`config_*.py`)
```python
CONFIG = {
    "data": {
        "dataset_name": "kuairand_data",
    },
    "features": {
        "dataset_name": "kuairand_data",
        "emb_dim": 8,
        "task_names": ["is_click"],
        "features": [
            {
                "name": "user_id",
                "group": ["deepfm", "linear"],
            },
            # ... 更多特征定义
        ]
    },
    "training": {
        "build_function": "funrec.models.deepfm.build_deepfm_model",
        "model_params": {
            "dnn_units": [64, 32],
            "dropout_rate": 0.1,
        },
        "optimizer": "adam",
        "loss": ["binary_crossentropy"],
        "batch_size": 1024,
        "epochs": 2,
    }
}
```

#### 第三层：模型参数
- **嵌入维度 (emb_dim)**：特征的向量表示维度，通常 4-64
- **DNN 层配置 (dnn_units)**：隐藏层节点数，如 [128, 64, 32]
- **正则化 (l2_reg, dropout_rate)**：防止过拟合
- **优化器和损失函数**：支持 adam, sgd 等，支持多任务学习

### 特征列定义细节

```python
from funrec.features.feature_column import FeatureColumn

# 稀疏特征（类别特征）
FeatureColumn(
    name="user_id",
    type="sparse",
    vocab_size=6041,  # 词汇表大小
    emb_dim=8,        # 嵌入维度
    group=["deepfm", "linear"]  # 只使用这些特征组
)

# 稠密特征（数值特征）
FeatureColumn(
    name="age",
    type="dense",
    dimension=1,
    group=["deepfm"]
)

# 变长特征（序列特征）
FeatureColumn(
    name="hist_item_ids",
    type="varlen_sparse",
    vocab_size=1000,
    emb_dim=8,
    max_len=10,       # 序列最大长度
    combiner="mean"   # 聚合方式：mean, sum, concat 等
)
```

---

## 📊 生产级系统实践（web_project）

### 项目架构
这是一个完整的电影推荐系统，涵盖：
- **离线流水线**：特征工程 → 模型训练 → 模型部署
- **在线流水线**：多路召回 → 精排 → 多样性重排 → 结果返回
- **前端展示**：推荐首页、电影详情、个人中心等

### 核心功能

#### 1. 多路召回融合
- **YoutubeDNN 召回**：基于深度神经网络的用户-物品匹配
- **I2I 相似度召回**：基于物品特征的相似物品推荐
- **偏好类目召回**：基于用户历史行为的类目推荐
- **Snake Merge 融合**：多路召回结果并行处理和融合

#### 2. 精排模型
- **DeepFM**：点击率预测
- **特征使用**：用户特征、物品特征、上下文特征

#### 3. 冷启动处理
- **UCB 算法**：平衡探索与利用
- **随机推荐**：新用户时的冷启动策略

#### 4. 多样性重排
- **打散机制**：避免连续推荐同一类型的电影
- **年代和类型多样化**：提升推荐质量

### 存储架构
- **PostgreSQL**：用户、物品、交互数据
- **Redis**：特征缓存（加速在线预测）
- **Elasticsearch**：电影搜索索引

### 本地运行

```bash
# 1. 下载数据并设置路径（见 web_project/README.md）
# 2. 启动基础设施
cd web_project
docker compose up -d

# 3. 加载数据
cd backend
pip install -e .
make ingest-data-to-database

# 4. 启动离线流水线
make train-models

# 5. 启动在线服务
make run-api

# 6. 启动前端
cd ../frontend
npm install
npm run dev
```

---

## 🎯 常见使用场景

### 场景 1：学习推荐算法
```python
# 用一行代码学习每个模型的完整流程
funrec.run_experiment('dssm')      # 双塔模型
funrec.run_experiment('deepfm')    # 精排模型
funrec.run_experiment('din')       # 注意力机制
```

### 场景 2：模型对比研究
```python
# 对比不同模型的效果
results = funrec.compare_models([
    'wide_deep', 'deepfm', 'dssm', 'din', 'autoint'
], return_results=True)
```

### 场景 3：定制化模型开发
```python
# 修改某个模型的配置，训练定制化版本
config = load_config('deepfm')
config.training['model_params']['dnn_units'] = [256, 128, 64]
config.training['epochs'] = 5
# 然后运行自定义流程...
```

### 场景 4：生产部署
```bash
# 使用 web_project 快速搭建推荐系统
# 包含完整的离线训练、在线服务、前端展示
```

---

## ⚠️ 重要注意事项

### 1. 数据路径配置（常见错误）
```python
# ❌ 错误：未设置环境变量
funrec.run_experiment('deepfm')  # 抛出 ValueError: 路径未设置

# ✅ 正确：
# 方案 1：设置 .env 文件
# FUNREC_RAW_DATA_PATH=/path/to/raw
# FUNREC_PROCESSED_DATA_PATH=/path/to/processed

# 方案 2：程序中设置
import os
os.environ['FUNREC_RAW_DATA_PATH'] = '/path/to/raw'
os.environ['FUNREC_PROCESSED_DATA_PATH'] = '/path/to/processed'
funrec.run_experiment('deepfm')
```

### 2. 数据集兼容性
```python
# 不同模型支持的数据集不同
# 检查 config_*.py 中的 dataset_name
CONFIG_DEEPFM = {
    "data": {"dataset_name": "kuairand_data"},  # 使用 KuaiRand 数据
}
CONFIG_YOUTUBEDNN = {
    "data": {"dataset_name": "ml_latest_small_youtubednn"},  # 使用 MovieLens
}
```

### 3. 内存优化
```python
# 对于大数据集，注意内存使用
# 调整批次大小避免 OOM
training_config = {
    "batch_size": 512,    # 减小批次
    "validation_split": 0.1,
}
```

### 4. 特征组使用原则
```python
# 特征必须添加到 group 中才能被模型使用
FeatureColumn(
    name="feature_name",
    group=["deepfm", "linear"]  # ✅ 指定使用的模型
)

FeatureColumn(
    name="feature_name",
    group=[]  # ❌ 不会被使用
)
```

### 5. 经典模型 vs 神经网络模型
```python
# 经典模型（不需要 GPU）：
# - item_cf, user_cf, funksvd, biassvd, fm_recall

# 神经网络模型（需要 TensorFlow）：
# - deepfm, din, dssm, wide_deep 等

# 从 training_config 区分：
training_config = {
    "classical_model": True,   # 经典模型
    # vs
    "classical_model": False,  # 神经网络
}
```

### 6. 多任务学习
```python
# 某些模型支持多个预测任务
config = {
    "features": {
        "task_names": ["click", "like", "collect"],  # 多个任务
    },
    "training": {
        "loss": ["binary_crossentropy"] * 3,  # 每个任务一个损失
    }
}
```

### 7. 变长特征处理
```python
# 变长特征必须指定 max_len 和 combiner
FeatureColumn(
    name="hist_items",
    type="varlen_sparse",
    max_len=10,              # ✅ 必须指定
    combiner="mean",         # ✅ 聚合方式
    att_key_name="items"     # DIN 使用：注意力键名
)
```

### 8. 评估指标的含义
```python
# 对于推荐问题中的 K 值评估
precision_at_k    # K 个推荐中有多少是有关的
recall_at_k       # 有关的物品中被推荐的比例
ndcg              # 考虑排序位置的评估指标
auc               # 对于 CTR 预测的判别能力

# 例如：precision@10 = 8 表示推荐 10 个物品中 8 个用户感兴趣
```

### 9. 模型训练调参建议
```python
# 初始参数配置步骤
1. 从默认参数开始（见 config_*.py）
2. 调整嵌入维度（通常 8-64）
3. 调整 DNN 层数和宽度（如 [128, 64, 32]）
4. 调整学习率和正则化
5. 增加 epochs 直到验证集不再改进

# 常见参数范围
emb_dim: [4, 8, 16, 32, 64]
dnn_units: [64, 128], [128, 64], [256, 128, 64], [512, 256, 128, 64]
dropout_rate: [0.0, 0.1, 0.3, 0.5]
batch_size: [256, 512, 1024, 2048]
epochs: [1, 2, 5, 10]
```

### 10. 扩展新模型的步骤
```python
# 如果要添加新模型：
1. 在 src/funrec/models/ 中创建 my_model.py
2. 实现 build_my_model_model(feature_columns, model_config)
3. 在 src/funrec/models/__init__.py 中导入
4. 在 src/funrec/config/ 中创建 config_my_model.py
5. 使用 funrec.run_experiment('my_model')
```

---

## 🔧 常见问题排查

| 问题 | 原因 | 解决方案 |
|------|------|--------|
| `ValueError: FUNREC_*_PATH 未设置` | 环境变量未配置 | 设置 .env 文件或在代码中设置 os.environ |
| `FileNotFoundError: 数据不存在` | 数据路径错误 | 检查 FUNREC_PROCESSED_DATA_PATH 指向的目录 |
| `KeyError: 模型名称` | 模型名拼写错误 | 查看 src/funrec/config/ 中的文件名 |
| `OOM 错误` | 批次过大或数据太多 | 减小 batch_size 或使用数据抽样 |
| `模型精度低` | 特征或参数不合适 | 检查特征定义、增加 epochs、调整 emb_dim |
| `训练时间长` | 模型过大或数据过多 | 减小 dnn_units、减小数据量、使用 GPU |

---

## 📚 简历描述模板

### 项目标题
**深度推荐系统框架设计与实现 (FunRec)**

### 项目描述
该项目是一个系统性的推荐算法学习框架和生产级实现，涵盖：

**技术亮点：**
1. **完整的算法体系**：实现了 30+ 推荐模型，包括协同过滤、向量召回、特征交叉、多目标学习等
2. **统一训练框架**：设计了配置驱动的模型训练管道，支持一行代码运行完整实验
3. **生产级系统**：构建了电影推荐系统，包含离线训练流水线和在线实时服务
4. **工程最佳实践**：使用 Docker 容器化、Redis 缓存、多路召回融合等

**核心贡献：**
- 实现了 DeepFM、DSSM、DIN 等 SOTA 模型，用 TensorFlow/Keras 构建
- 设计特征工程和配置管理系统，支持灵活的模型参数配置
- 开发多路召回融合策略和多样性重排算法
- 完整的离线-在线一体化系统架构设计

**使用技术：**
Python、TensorFlow/Keras、PyTorch (可选)、PostgreSQL、Redis、Elasticsearch、Docker

### 可以突出的具体工作
- 模型训练优化：从 XXX 提升到 XXX (AUC/NDCG)
- 离线处理性能：特征工程加速 XX 倍
- 在线推荐延迟：从 XXXms 优化到 XXms
- 系统可用性：从零开始构建完整的推荐系统

---

## 🎓 学习路径建议

### 第一阶段：基础学习（1-2 周）
```python
# 学习不同类型的模型
funrec.run_experiment('fm')           # 因子分解机基础
funrec.run_experiment('wide_deep')    # Wide & Deep 经典模型
funrec.run_experiment('deepfm')       # DeepFM 进阶
```

### 第二阶段：序列建模（1-2 周）
```python
# 学习序列和注意力机制
funrec.run_experiment('din')      # 深度兴趣网络
funrec.run_experiment('dien')     # 动态兴趣演化
funrec.run_experiment('sasrec')   # 自注意力序列
```

### 第三阶段：系统实践（2-4 周）
```bash
# 部署完整的推荐系统
cd web_project
# 跟随 README.md 从数据加载 → 训练 → 部署 → 前端测试
```

---

## 📖 参考资源

- **项目 Github**: https://github.com/datawhalechina/fun-rec
- **微信交流群 & 知识星球**：见主 README.md
- **B 站视频资源**：https://space.bilibili.com/431850986/channel/collectiondetail?sid=339597
- **论文参考**：各模型都源于学术论文（DeepFM, DIN, DIEN 等）

---

## 📝 总结

FunRec 是一个**从教学到实战**的完整推荐系统框架：
- 🎓 **教学友好**：清晰的代码结构和统一 API，适合学习推荐算法
- 🚀 **生产就绪**：完整的系统实现，可直接部署使用
- 💪 **工程能力**：展示数据处理、模型训练、线上系统等全栈能力
- 📚 **持续成长**：支持扩展新模型，值得长期维护和改进

祝你找实习顺利！💡
