import os

# 定义需要处理的文件夹路径（根据实际情况修改）
dirs = [
    "data/datasets/DukeMTMC-reID-sr/bounding_box_test",
    "data/datasets/DukeMTMC-reID-sr/bounding_box_train",
    "data/datasets/DukeMTMC-reID-sr/query"
]

for dir_path in dirs:
    # 遍历文件夹中的所有文件
    for filename in os.listdir(dir_path):
        if "_HAT_SRx2_ImageNet-pretrain" in filename:
            # 生成新文件名（直接替换后缀）
            new_filename = filename.replace("_HAT_SRx2_ImageNet-pretrain", "")
            # 生成完整的旧路径和新路径
            old_path = os.path.join(dir_path, filename)
            new_path = os.path.join(dir_path, new_filename)
            # 重命名文件
            os.rename(old_path, new_path)
            print(f"Renamed: {filename} -> {new_filename}")