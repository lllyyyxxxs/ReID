import os
import shutil
from PIL import Image

# 定义路径
# src_train_dir = 'datasets/Market-1501-v15.09.15/bounding_box_train'
# gt_dir = 'datasets/Market-SR/bounding_box_train/Market_GTmod2'
# lr_dir = 'datasets/Market-SR/bounding_box_train/Market_LRbicx2'
# src_train_dir = 'datasets/Market-1501-v15.09.15/bounding_box_test'
# gt_dir = 'datasets/Market-SR/bounding_box_test/Market_GTmod2'
# lr_dir = 'datasets/Market-SR/bounding_box_test/Market_LRbicx2'
src_train_dir = 'datasets/Market-1501-v15.09.15/query'
gt_dir = 'datasets/Market-SR/query/Market_GTmod2'
lr_dir = 'datasets/Market-SR/query/Market_LRbicx2'

# 创建目录
os.makedirs(gt_dir, exist_ok=True)
os.makedirs(lr_dir, exist_ok=True)

# 复制原始图片到GT目录
for filename in os.listdir(src_train_dir):
    if filename.endswith('.jpg'):
        src_path = os.path.join(src_train_dir, filename)
        gt_path = os.path.join(gt_dir, filename)
        shutil.copy(src_path, gt_path)

# 生成LR图像
for filename in os.listdir(gt_dir):
    if filename.endswith('.jpg'):
        img_path = os.path.join(gt_dir, filename)
        img = Image.open(img_path)
        width, height = img.size
        lr_img = img.resize((width//2, height//2), Image.Resampling.BICUBIC)
        lr_path = os.path.join(lr_dir, filename)
        lr_img.save(lr_path)
print(f"处理完成！共生成：")
print(f"GT图像：{len(os.listdir(gt_dir))} 张")
print(f"LR图像：{len(os.listdir(lr_dir))} 张")