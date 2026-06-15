# coding: utf-8
"""
DeepConvNet 训练脚本（单文件版）
所有训练逻辑都在这个文件中，不需要额外的 trainer.py
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from dataset.download_mnist import load_mnist
from networks.deep_convent import DeepConvNet
from common.optimizer import Adam

# ============================================================
# 1. 超参数设置
# ============================================================
epochs = 5            # 训练轮数：整个训练集被完整遍历多少次
mini_batch_size = 100  # 批大小：每次随机抽 100 个样本组成一批
lr = 0.001             # 学习率：Adam 默认用 0.001
evaluate_sample_num = 1000  # 每个 epoch 结束时，用多少样本评估准确率（加速评估）

# ============================================================
# 2. 加载数据
# ============================================================
# flatten=False 表示不把图像展平成一维，保持 (1, 28, 28) 的 3D 形状
# 因为 CNN 需要 4D 输入：(batch_size, channel, height, width)
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, flatten=False)
print(f"训练集: {x_train.shape}, 测试集: {x_test.shape}")

# ============================================================
# 3. 创建网络和优化器
# ============================================================
network = DeepConvNet()
optimizer = Adam(lr=lr)

# ============================================================
# 4. 训练循环（这就是 trainer.py 里 Trainer 类做的事情）
# ============================================================
train_size = x_train.shape[0]  # 60000
iter_per_epoch = max(train_size // mini_batch_size, 1)  # 每个 epoch 有多少次迭代: 60000/100 = 600
max_iter = epochs * iter_per_epoch  # 总迭代次数: 5 * 600 = 3000

current_iter = 0
current_epoch = 0

# 记录训练过程，用于最后画图
train_loss_list = []
train_acc_list = []
test_acc_list = []

print(f"开始训练: 共 {epochs} 个 epoch, 每个 epoch {iter_per_epoch} 次迭代, 总计 {max_iter} 次迭代")
print("=" * 60)

for i in range(max_iter):
    # ---------- 4.1 随机采样一个 mini-batch ----------
    # 从 60000 个训练样本中随机选 100 个的索引
    batch_mask = np.random.choice(train_size, mini_batch_size)
    x_batch = x_train[batch_mask]   # (100, 1, 28, 28)
    t_batch = t_train[batch_mask]   # (100,)

    # ---------- 4.2 计算梯度 ----------
    # gradient() 内部做了：forward → 计算 loss → backward → 返回各参数的梯度
    grads = network.gradient(x_batch, t_batch)

    # ---------- 4.3 更新参数 ----------
    # Adam 优化器根据梯度更新网络的所有权重和偏置
    optimizer.update(network.params, grads)

    # ---------- 4.4 记录当前 loss ----------
    loss = network.loss(x_batch, t_batch)
    train_loss_list.append(loss)

    # ---------- 4.5 每个 epoch 结束，评估准确率 ----------
    if (i + 1) % iter_per_epoch == 0:
        current_epoch += 1

        # 用一部分样本快速评估（避免全量评估太慢）
        if evaluate_sample_num is not None:
            t = evaluate_sample_num
            x_train_sample, t_train_sample = x_train[:t], t_train[:t]
            x_test_sample, t_test_sample = x_test[:t], t_test[:t]
        else:
            x_train_sample, t_train_sample = x_train, t_train
            x_test_sample, t_test_sample = x_test, t_test

        train_acc = network.accuracy(x_train_sample, t_train_sample)
        test_acc = network.accuracy(x_test_sample, t_test_sample)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)

        print(f"epoch {current_epoch:2d} | train acc: {train_acc:.4f} | test acc: {test_acc:.4f}")

    current_iter += 1

# ============================================================
# 5. 最终评估（用全部测试集）
# ============================================================
print("=" * 60)
final_test_acc = network.accuracy(x_test, t_test)
print(f"最终测试集准确率: {final_test_acc:.4f}")

# ============================================================
# 6. 保存模型参数
# ============================================================
network.save_params("deep_convnet_params.pkl")
print("模型参数已保存到 deep_convnet_params.pkl")

# ============================================================
# 7. 可视化训练过程
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# 左图：Loss 曲线
ax1.plot(train_loss_list)
ax1.set_title("Train Loss")
ax1.set_xlabel("Iteration")
ax1.set_ylabel("Loss")

# 右图：准确率曲线
epochs_range = range(1, len(train_acc_list) + 1)
ax2.plot(epochs_range, train_acc_list, label="train acc")
ax2.plot(epochs_range, test_acc_list, label="test acc", linestyle="--")
ax2.set_title("Accuracy per Epoch")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.legend()

plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
print("训练曲线已保存到 training_curves.png")
plt.show()