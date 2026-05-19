![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4de9668639af46229262e984c4bc41fa.png)
遥感智慧能源（煤炭，石油，太阳能等）发电厂遥感分割数据集，4400余对遥感影像（每对影像包含1m分辨率与30m分辨率），19GB数据量，分割类别按照电厂燃料类别区分，共区分为煤炭，石油，天然气，其他化石燃料，核能，水利发电，太阳能，风能，地热能，废热，生物质11种类型，并分割出具体发电厂区域

处理大规模遥感影像数据集以进行能源发电厂的分类和分割是一个复杂但非常有价值的项目。您提到的数据集包括4400余对不同分辨率（1m和30m）的遥感影像，总共19GB，并且已经标注了11种不同的能源类型。以下是处理这个数据集的步骤，从数据准备到模型训练和评估。

### 1. 数据集准备

假设您的数据集目录结构如下：

```
energy_power_plants_dataset/
├── images_1m/
│   ├── train/
│   └── val/
├── images_30m/
│   ├── train/
│   └── val/
├── masks/
│   ├── train/
│   └── val/
└── energy_power_plants_data.yaml
```

- `images_1m/` 和 `images_30m/`：包含1米和30米分辨率的图像文件。
- `masks/`：包含分割掩码文件（.png格式）。

### 2. 创建数据集配置文件

创建一个 `energy_power_plants_data.yaml` 文件，内容如下：

```yaml
train:
  images_1m: ../energy_power_plants_dataset/images_1m/train
  images_30m: ../energy_power_plants_dataset/images_30m/train
  masks: ../energy_power_plants_dataset/masks/train

val:
  images_1m: ../energy_power_plants_dataset/images_1m/val
  images_30m: ../energy_power_plants_dataset/images_30m/val
  masks: ../energy_power_plants_dataset/masks/val

nc: 11  # 总共有11个类别
names: ['coal', 'oil', 'natural_gas', 'other_fossil', 'nuclear', 'hydroelectric', 'solar', 'wind', 'geothermal', 'waste_heat', 'biomass']
```

### 3. 准备数据加载器

我们需要自定义数据加载器来读取图像和掩码，并进行必要的预处理。

```python
import os
from torch.utils.data import Dataset
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2
import albumentations as A

class EnergyPowerPlantsDataset(Dataset):
    def __init__(self, images_1m_dir, images_30m_dir, mask_dir, transform=None):
        self.images_1m_dir = images_1m_dir
        self.images_30m_dir = images_30m_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images_1m = sorted(os.listdir(images_1m_dir))

    def __len__(self):
        return len(self.images_1m)

    def __getitem__(self, idx):
        img_name = self.images_1m[idx]
        img_1m_path = os.path.join(self.images_1m_dir, img_name)
        img_30m_path = os.path.join(self.images_30m_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace('.jpg', '.png'))  # 假设掩码是PNG格式

        image_1m = cv2.imread(img_1m_path)
        image_1m = cv2.cvtColor(image_1m, cv2.COLOR_BGR2RGB)
        image_30m = cv2.imread(img_30m_path)
        image_30m = cv2.cvtColor(image_30m, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if self.transform is not None:
            transformed = self.transform(image=image_1m, mask=mask)
            image_1m = transformed['image']
            mask = transformed['mask']

        return image_1m, image_30m, mask

# 数据增强
transform = A.Compose([
    A.Resize(512, 512),  # 根据需要调整尺寸
    A.Rotate(limit=35, p=1.0),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Normalize(
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        max_pixel_value=255.0,
    ),
    ToTensorV2(),
])

# 创建数据加载器
train_dataset = EnergyPowerPlantsDataset(train_images_1m_dir, train_images_30m_dir, train_mask_dir, transform=transform)
val_dataset = EnergyPowerPlantsDataset(val_images_1m_dir, val_images_30m_dir, val_mask_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=4)
```

### 4. 定义模型

我们可以使用U-Net或其他语义分割模型来进行发电厂区域的分割。这里我们继续使用U-Net模型，并且考虑到输入有两组不同分辨率的图像，我们需要对模型进行一些修改。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class UNet(nn.Module):
    def __init__(self, in_channels_1m=3, in_channels_30m=3, out_channels=11, init_features=32):
        super(UNet, self).__init__()
        features = init_features

        # 1m 分辨率分支
        self.encoder1_1m = self._block(in_channels_1m, features)
        self.pool1_1m = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2_1m = self._block(features, features * 2)
        self.pool2_1m = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3_1m = self._block(features * 2, features * 4)
        self.pool3_1m = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder4_1m = self._block(features * 4, features * 8)
        self.pool4_1m = nn.MaxPool2d(kernel_size=2, stride=2)

        # 30m 分辨率分支
        self.encoder1_30m = self._block(in_channels_30m, features)
        self.pool1_30m = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2_30m = self._block(features, features * 2)
        self.pool2_30m = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3_30m = self._block(features * 2, features * 4)
        self.pool3_30m = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder4_30m = self._block(features * 4, features * 8)
        self.pool4_30m = nn.MaxPool2d(kernel_size=2, stride=2)

        # 瓶颈层
        self.bottleneck = self._block(features * 16, features * 16)

        # 解码器
        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decoder4 = self._block((features * 8) * 2, features * 8)
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = self._block((features * 4) * 2, features * 4)
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = self._block((features * 2) * 2, features * 2)
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = self._block(features * 2, features)

        self.conv = nn.Conv2d(in_channels=features, out_channels=out_channels, kernel_size=1)

    def forward(self, x_1m, x_30m):
        # 1m 分辨率分支
        enc1_1m = self.encoder1_1m(x_1m)
        enc2_1m = self.encoder2_1m(self.pool1_1m(enc1_1m))
        enc3_1m = self.encoder3_1m(self.pool2_1m(enc2_1m))
        enc4_1m = self.encoder4_1m(self.pool3_1m(enc3_1m))

        # 30m 分辨率分支
        enc1_30m = self.encoder1_30m(x_30m)
        enc2_30m = self.encoder2_30m(self.pool1_30m(enc1_30m))
        enc3_30m = self.encoder3_30m(self.pool2_30m(enc2_30m))
        enc4_30m = self.encoder4_30m(self.pool3_30m(enc3_30m))

        # 融合两个分支
        bottleneck = self.bottleneck(torch.cat([enc4_1m, enc4_30m], dim=1))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat([dec4, enc3_1m, enc3_30m], dim=1)
        dec4 = self.decoder4(dec4)
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat([dec3, enc2_1m, enc2_30m], dim=1)
        dec3 = self.decoder3(dec3)
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc1_1m, enc1_30m], dim=1)
        dec2 = self.decoder2(dec2)
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, x_1m, x_30m], dim=1)
        dec1 = self.decoder1(dec1)
        return torch.softmax(self.conv(dec1), dim=1)

    def _block(self, in_channels, features):
        return nn.Sequential(
            nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True)
        )

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = UNet(in_channels_1m=3, in_channels_30m=3, out_channels=11).to(device)
```

### 5. 训练模型

编写训练循环来训练模型。

```python
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

writer = SummaryWriter(f"runs/{datetime.now().strftime('%Y%m%d-%H%M%S')}")

num_epochs = 50
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for i, (images_1m, images_30m, masks) in enumerate(train_loader):
        images_1m, images_30m, masks = images_1m.to(device), images_30m.to(device), masks.to(device).long()
        optimizer.zero_grad()
        outputs = model(images_1m, images_30m)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        if (i + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')
            writer.add_scalar('Training Loss', loss.item(), epoch * len(train_loader) + i)

    # 验证阶段
    model.eval()
    with torch.no_grad():
        total_val_loss = 0
        for images_1m, images_30m, masks in val_loader:
            images_1m, images_30m, masks = images_1m.to(device), images_30m.to(device), masks.to(device).long()
            outputs = model(images_1m, images_30m)
            loss = criterion(outputs, masks)
            total_val_loss += loss.item()
        avg_val_loss = total_val_loss / len(val_loader)
        print(f'Validation Loss: {avg_val_loss:.4f}')
        writer.add_scalar('Validation Loss', avg_val_loss, epoch)

    scheduler.step()

    # 保存模型
    torch.save(model.state_dict(), f'models/energy_power_plants_segmentation_epoch_{epoch+1}.pth')

writer.close()
```

### 6. 评估模型

训练完成后，您可以使用以下代码来评估模型在验证集上的性能。

```python
def evaluate_model(model, dataloader, device):
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for images_1m, images_30m, masks in dataloader:
            images_1m, images_30m, masks = images_1m.to(device), images_30m.to(device), masks.to(device).long()
            outputs = model(images_1m, images_30m)
            _, predicted_masks = torch.max(outputs, dim=1)
            total += masks.numel()
            correct += (predicted_masks == masks).sum().item()
        accuracy = 100 * correct / total
        print(f'Accuracy: {accuracy:.2f}%')

evaluate_model(model, val_loader, device)
```

### 7. 可视化结果

您可以使用以下代码来可视化分割结果。

```python
import matplotlib.pyplot as plt

def visualize_predictions(model, dataloader, device, n_images=5):
    model.eval()
    with torch.no_grad():
        for i, (images_1m, images_30m, masks) in enumerate(dataloader):
            if i >= n_images:
                break
            images_1m, images_30m, masks = images_1m.to(device), images_30m.to(device), masks.to(device).long()
            outputs = model(images_1m, images_30m)
            _, predicted_masks = torch.max(outputs, dim=1)

            for j in range(images_1m.size(0)):
                fig, axs = plt.subplots(1, 3, figsize=(15, 5))
                axs[0].imshow(images_1m[j].permute(1, 2, 0).cpu().numpy())
                axs[0].set_title('1m Image')
                axs[1].imshow(masks[j].cpu().numpy(), cmap='gray')
                axs[1].set_title('Ground Truth Mask')
                axs[2].imshow(predicted_masks[j].cpu().numpy(), cmap='gray')
                axs[2].set_title('Predicted Mask')
                plt.show()

visualize_predictions(model, val_loader, device)
```

### 8. 总结

以上步骤展示了如何使用U-Net模型对遥感影像中的能源发电厂进行分割。通过结合1米和30米分辨率的图像，模型可以更好地捕捉不同尺度的信息。您可以根据需要调整模型架构、数据增强策略和训练参数，以获得更好的性能
