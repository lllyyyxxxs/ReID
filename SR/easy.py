import cv2
import numpy as np
import matplotlib.pyplot as plt

# 读取240x240的图片
image_path = 'D:\\Desktop\\SR\\001376_s055.png'  # 请替换为你的图片路径
image = cv2.imread(image_path)

# 将图像从BGR转为RGB（OpenCV默认读取为BGR）
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 使用双三次插值方法将图像放大至480x480
image_resized = cv2.resize(image, (480, 480), interpolation=cv2.INTER_CUBIC)

# 显示原图和放大后的图像
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# 显示原始240x240图像
axes[0].imshow(image)
axes[0].set_title("Original 240x240")
axes[0].axis('off')

# 显示放大后的480x480图像
axes[1].imshow(image_resized)
axes[1].set_title("Resized 480x480")
axes[1].axis('off')

plt.show()

# 保存结果
cv2.imwrite('001376_s055.png', cv2.cvtColor(image_resized, cv2.COLOR_RGB2BGR))  # 保存放大的图片
