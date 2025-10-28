import os
import random
from PIL import Image

# 配置路径
src_dir = "HAT/datasets/Market-1501-v15.09.15/bounding_box_test"
gt_dir = "HAT/datasets/Market/Market_GTmod2"
lr_dir = "HAT/datasets/Market/Market_LRbicx2"
target_size = (60, 120)  # 目标分辨率 (width, height)

# 创建输出目录
os.makedirs(gt_dir, exist_ok=True)
os.makedirs(lr_dir, exist_ok=True)

# 步骤1：过滤并收集有效文件
valid_files = []
for filename in os.listdir(src_dir):

    # 仅处理图像文件
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        valid_files.append(filename)

# 步骤2：随机抽取100张
selected_files = random.sample(valid_files, min(10000, len(valid_files)))

# 步骤3：处理并保存图像
for idx, filename in enumerate(selected_files, 1):
    # 原始路径
    src_path = os.path.join(src_dir, filename)

    # 新文件名生成
    new_name = f"{idx:06d}.jpg"

    try:
        # 调整分辨率并保存GT
        with Image.open(src_path) as img:
            # 转换为RGB模式（处理可能存在的Alpha通道）
            if img.mode != 'RGB':
                img = img.convert('RGB')

            # 调整分辨率
            resized_img = img.resize(target_size, Image.Resampling.BICUBIC)

            # 保存调整后的GT图像
            gt_path = os.path.join(gt_dir, new_name)
            resized_img.save(gt_path, "JPEG", quality=95)

            # 生成LR图像（缩小到1/2）
            lr_size = (target_size[0] // 2, target_size[1] // 2)
            lr_img = resized_img.resize(lr_size, Image.Resampling.BICUBIC)

            # 保存LR图像
            lr_path = os.path.join(lr_dir, new_name)
            lr_img.save(lr_path, "JPEG", quality=95)

    except Exception as e:
        print(f"处理文件 {filename} 时出错: {str(e)}")
        continue

print(f"处理完成！共生成：")
print(f"GT图像：{len(os.listdir(gt_dir))} 张")
print(f"LR图像：{len(os.listdir(lr_dir))} 张")