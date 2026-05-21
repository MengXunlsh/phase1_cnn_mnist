"""
CNN on MNIST — 卷积神经网络手写数字识别
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 固定路径
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE, "data")
MODEL_DIR = os.path.join(BASE, "models")


# ===== ① 加载数据 =====
print("加载 MNIST 数据...")
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_data = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)
test_data  = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=1000, shuffle=False)

print(f"  训练集: {len(train_data)} 张, 测试集: {len(test_data)} 张")


# ===== ② 搭建 CNN 网络 =====
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        # 卷积层：自动提取图像特征
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)   # 1->32通道, 28x28不变
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # 32->64通道
        self.pool = nn.MaxPool2d(2, 2)                             # 尺寸减半
        self.dropout = nn.Dropout(0.25)

        # 全连接层：分类
        self.fc1 = nn.Linear(64 * 7 * 7, 128)   # 两次池化后 28->14->7
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))   # (B,1,28,28) -> (B,32,28,28)
        x = self.pool(x)               # -> (B,32,14,14)
        x = self.relu(self.conv2(x))   # -> (B,64,14,14)
        x = self.pool(x)               # -> (B,64,7,7)
        x = self.dropout(x)
        x = x.view(-1, 64 * 7 * 7)     # 展平
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = CNN()
print(f"\n网络结构:\n{model}")
print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")


# ===== ③ 损失函数 & 优化器 =====
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# ===== ④ 训练 + 测试 =====
print("\n开始训练...")
epochs = 5
train_losses = []
test_accs    = []

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for data, target in train_loader:
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    train_losses.append(avg_loss)

    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()

    acc = 100. * correct / len(test_data)
    test_accs.append(acc)
    print(f"  Epoch {epoch+1}: Loss={avg_loss:.4f}, Test Acc={acc:.2f}%")


# ===== ⑤ 保存模型 =====
os.makedirs(MODEL_DIR, exist_ok=True)
save_path = os.path.join(MODEL_DIR, "cnn_mnist.pth")
torch.save(model.state_dict(), save_path)
print(f"\n训练完成，模型已保存: models/cnn_mnist.pth")
print(f"  最终准确率: {acc:.2f}%")


# ===== ⑥ 可视化 =====
print("\n生成可视化图表...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(range(1, epochs+1), train_losses, marker='o', color='#2c7fb8', linewidth=2)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training Loss')
ax1.grid(True, alpha=0.3)

ax2.plot(range(1, epochs+1), test_accs, marker='s', color='#e31a1c', linewidth=2)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Test Accuracy')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "loss_acc_curve.png"), dpi=150)
plt.close()
print("  已保存: models/loss_acc_curve.png")

# 预测样本
sample_loader = DataLoader(test_data, batch_size=10, shuffle=True)
images, labels = next(iter(sample_loader))

model.eval()
with torch.no_grad():
    outputs = model(images)
    preds = outputs.argmax(dim=1)

fig, axes = plt.subplots(2, 5, figsize=(10, 5))
axes = axes.flatten()
for i in range(10):
    img = images[i].squeeze().numpy()
    true_label = labels[i].item()
    pred_label = preds[i].item()
    color = '#2ca02c' if true_label == pred_label else '#d62728'
    axes[i].imshow(img, cmap='gray')
    axes[i].set_title(f'True: {true_label}  Pred: {pred_label}', color=color, fontsize=10)
    axes[i].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "predictions.png"), dpi=150)
plt.close()
print("  已保存: models/predictions.png")

print("\n全部完成!")
