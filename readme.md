# CNN on MNIST 手写数字识别

使用卷积神经网络（CNN）替代全连接网络，在 MNIST 数据集上达到更高准确率。

## 技术栈

- Python 3.12+
- PyTorch + torchvision
- matplotlib

## 快速开始

```bash
# 1. 安装依赖
pip install torch torchvision matplotlib

# 2. 运行训练
python cnn_mnist_train.py
```

首次运行自动下载 MNIST 数据集到 `data/` 目录。

## 项目结构

```
phase1_cnn_mnist/
  README.md                项目说明
  cnn_mnist_train.py       训练脚本（含可视化）
  data/                    数据集（自动下载）
  models/                  模型与可视化输出
    cnn_mnist.pth          训练好的模型权重
    loss_acc_curve.png     损失与准确率曲线
    predictions.png        测试样本预测结果
```

## 网络结构

```
Conv2d(1,32,3) -> ReLU -> MaxPool(2)
Conv2d(32,64,3) -> ReLU -> MaxPool(2) -> Dropout(0.25)
Linear(64*7*7, 128) -> ReLU
Linear(128, 10)
```

相比全连接网络，CNN 利用卷积核提取局部特征，参数量更少但准确率更高。
