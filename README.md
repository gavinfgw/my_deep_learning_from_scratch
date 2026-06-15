# 深度学习从零实现：纯 NumPy 手写 CNN

> 基于《深度学习入门：基于Python的理论与实现》第8章，使用纯 NumPy 从零实现深层卷积神经网络（DeepConvNet）并训练 MNIST 数据集。

## 项目结构

```
my_deep_learning_from_scratch/
├── train.py                     # 训练脚本（入口文件）
├── test_metrics.py              # 评价指标交互推演工具
├── question.md                  # 学习笔记与常见问题解答
├── deep_convnet_params.pkl      # 训练好的模型参数
├── training_curves.png          # 训练曲线（Loss + Accuracy）
├── common/
│   ├── functions.py             # 基础函数（softmax, cross_entropy_error, im2col, col2im）
│   ├── layers.py                # 神经网络层（Conv, Pooling, Relu, Affine, Dropout, SoftmaxWithLoss）
│   └── optimizer.py             # 优化器（Adam）
├── networks/
│   └── deep_convent.py          # DeepConvNet 网络定义
└── dataset/
    └── download_mnist.py        # MNIST 数据集下载与加载
```

## 网络架构：DeepConvNet

```
输入: (1, 28, 28) 灰度图像

[Conv1] 16个 3×3 滤波器, pad=1, stride=1 → (16, 28, 28)
[ReLU]
[Conv2] 16个 3×3 滤波器, pad=1, stride=1 → (16, 28, 28)
[ReLU]
[Pool]  2×2, stride=2                   → (16, 14, 14)

[Conv3] 32个 3×3 滤波器, pad=1, stride=1 → (32, 14, 14)
[ReLU]
[Conv4] 32个 3×3 滤波器, pad=2, stride=1 → (32, 14, 14)
[ReLU]
[Pool]  2×2, stride=2                   → (32, 7, 7)

[Conv5] 64个 3×3 滤波器, pad=1, stride=1 → (64, 7, 7)
[ReLU]
[Conv6] 64个 3×3 滤波器, pad=1, stride=1 → (64, 7, 7)
[ReLU]
[Pool]  2×2, stride=2                   → (64, 3, 3)

[Affine] 64×3×3=576 → 50               → (50,)
[ReLU]
[Dropout]
[Affine] 50 → 10                         → (10,)
[Dropout]
[SoftmaxWithLoss]                         → Loss
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行训练

```bash
python train.py
```

训练 5 个 epoch 大约需要 20-30 分钟（纯 CPU，NumPy 实现）。

### 3. 查看结果

训练完成后会生成：
- `deep_convnet_params.pkl` — 训练好的模型参数
- `training_curves.png` — Loss 曲线和准确率曲线

## 技术要点

### 为什么从零实现？
- 深入理解 CNN 每一层的数学运算
- 理解 im2col（图像到列展开）如何加速卷积运算
- 理解反向传播在卷积层和池化层中的实现

### 关键实现

| 模块 | 说明 |
|------|------|
| **im2col / col2im** | 将卷积运算转化为矩阵乘法，是手写 CNN 的核心加速技巧 |
| **卷积层反向传播** | 通过 col2im 将梯度还原回输入形状 |
| **Adam 优化器** | 结合动量和自适应学习率，比 SGD 收敛更快更稳 |
| **He 初始化** | 权重按 `sqrt(2/fan_in)` 初始化，配合 ReLU 防止梯度消失 |

## 参考

- 《深度学习入门：基于Python的理论与实现》（斋藤康毅 著）
- 原书 GitHub 仓库