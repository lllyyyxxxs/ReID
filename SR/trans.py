import os
import random
import shutil
from PIL import Image
import numpy as np

# 配置路径
src_dir = "HAT/datasets/Market-1501-v15.09.15/bounding_box_train"
hr_dir = "HAT/datasets/Market_train_HR_sub"
lr_dir = "HAT/datasets/Market_train_LR_bicubic"
meta_info = "HAT/HAT/data/meta_info/meta_info_Marketsub_GT.txt"
meta_info_name=""
os.makedirs(hr_dir, exist_ok=True)
os.makedirs(lr_dir, exist_ok=True)

# 步骤1：解析原始文件结构
id_dict = {}

# 遍历原始文件
for filename in os.listdir(src_dir):
    if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue

    # 解析人物ID（前4位）
    person_id = filename.split('_')[0]

    if person_id not in id_dict:
        id_dict[person_id] = []
    id_dict[person_id].append(filename)

# 步骤2：随机抽取k个不同的人物ID
selected_ids = random.sample(list(id_dict.keys()), k=400)

# 步骤3：生成映射关系并复制HR文件
id_mapping = {}
current_new_id = 1  # 新ID从000001开始

for old_id in selected_ids:
    # 生成6位新ID
    new_id = f"{current_new_id:06d}"
    id_mapping[old_id] = new_id

    # 复制该人物所有图片
    for idx, filename in enumerate(id_dict[old_id], start=1):
        src_path = os.path.join(src_dir, filename)

        # 生成新文件名
        new_filename = f"{new_id}_s{idx:03d}.jpg"
        dst_path = os.path.join(hr_dir, new_filename)

        # 转换并保存为jpg格式
        img = Image.open(src_path)
        img.save(dst_path)

    current_new_id += 1

# 步骤4：生成LR文件
for hr_filename in os.listdir(hr_dir):
    if not hr_filename.lower().endswith('.jpg'):
        continue

    # 解析新ID和序号
    base_name = hr_filename.split('.')[0]
    new_id, seq = base_name.split('_')
    seq_num = seq[1:]  # 去除's'字符

    # 处理HR图像
    hr_path = os.path.join(hr_dir, hr_filename)
    with Image.open(hr_path) as img:
        # 双三次下采样（缩小到1/2）
        width, height = img.size
        lr_size = (width // 2, height // 2)
        lr_img = img.resize(lr_size, Image.Resampling.BICUBIC)

        # 保存LR图像
        lr_filename = f"{new_id}_{seq}.jpg"
        meta_info_name =meta_info_name + lr_filename+" ("+str(width)+","+str(height)+",3)"+"\n"
        lr_path = os.path.join(lr_dir, lr_filename)
        lr_img.save(lr_path)
with open(meta_info, 'w') as f:
    f.write(meta_info_name)
print(meta_info_name)
print(f"处理完成！共生成：")
print(f"HR图像：{len(os.listdir(hr_dir))} 张")
print(f"LR图像：{len(os.listdir(lr_dir))} 张")