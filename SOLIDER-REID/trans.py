import os
import shutil

# 源目录与目标目录
src_root = "data-sr-64/Market1501"
dst_root = "data-sr-64-2/Market1501"

# 需要处理的子目录
subfolders = ["bounding_box_train", "bounding_box_test", "query"]

# 要删除的后缀部分
remove_suffix = "_HAT_SRx2_ImageNet-pretrain"

for subfolder in subfolders:
    src_dir = os.path.join(src_root, subfolder)
    dst_dir = os.path.join(dst_root, subfolder)
    os.makedirs(dst_dir, exist_ok=True)

    for root, _, files in os.walk(src_dir):
        # 保留原有子目录结构
        rel_path = os.path.relpath(root, src_dir)
        save_path = os.path.join(dst_dir, rel_path)
        os.makedirs(save_path, exist_ok=True)

        for file in files:
            if file.lower().endswith(".png"):
                src_path = os.path.join(root, file)
                # 去掉指定后缀部分
                if remove_suffix in file:
                    new_name = file.replace(remove_suffix, "")
                else:
                    new_name = file

                dst_path = os.path.join(save_path, new_name)

                # 复制文件到目标目录
                shutil.copy2(src_path, dst_path)

                print(f"✅ {src_path} → {dst_path}")
