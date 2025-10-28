import os
import shutil
import random

# 输入和输出路径
src_dir = "data/cuhk03/images_detected"
train_dir = "data/cuhk03/bounding_box_train"
test_dir = "data/cuhk03/bounding_box_test"
query_dir = "data/cuhk03/query"

os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)
os.makedirs(query_dir, exist_ok=True)

# 解析所有文件名并提取行人ID
all_files = os.listdir(src_dir)
id_list = sorted(list(set([int(f.split('_')[1]) for f in all_files])))
total_ids = len(id_list)
split_idx = total_ids // 2  # 按50%划分训练和测试

train_ids = id_list[:split_idx]
test_ids = id_list[split_idx:]

# 遍历所有文件并分类
for file in all_files:
    if not file.endswith(".png"):
        continue

    # 解析原始文件名
    parts = file.split('_')
    batch = parts[0]
    pid = int(parts[1])
    cam = parts[2]
    seq = parts[3].split('.')[0]  # 去掉后缀

    # 转换为Market-1501格式
    new_pid = f"{pid:04d}"
    new_cam = f"c{cam}"
    new_timestamp = f"{int(batch):06d}"
    new_filename = f"{new_pid}_{new_cam}_{new_timestamp}_{seq}.jpg"

    # 划分训练集和测试集
    if pid in train_ids:
        dest = train_dir
    else:
        dest = test_dir

    # 复制文件并重命名
    shutil.copy(
        os.path.join(src_dir, file),
        os.path.join(dest, new_filename))

    # 生成Query集（从测试集的每个行人ID中选择一张）
    test_files = os.listdir(test_dir)
    pid_cam_map = {}

    for file in test_files:
        pid = int(file.split('_')[0])
    cam = file.split('_')[1]
    if (pid, cam) not in pid_cam_map:
        pid_cam_map[(pid, cam)] = []
    pid_cam_map[(pid, cam)].append(file)

    for (pid, cam), files in pid_cam_map.items():
        if files:
            query_file = random.choice(files)
            shutil.move(
                os.path.join(test_dir, query_file),
                os.path.join(query_dir, query_file))