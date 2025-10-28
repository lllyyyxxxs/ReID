import os
import glob


def clean_and_rename_files():
    base_dir = 'data/cuhk03'
    target_dirs = ['images_detected-sr', 'images_labeled-sr']
    # target_dirs = ['images_labeled-sr']

    for dir_name in target_dirs:
        dir_path = os.path.join(base_dir, dir_name)

        # 第二部分：处理超分文件重命名
        rename_pattern = os.path.join(dir_path, '*_HAT_SRx2_ImageNet-pretrain.png')
        for old_path in glob.glob(rename_pattern):
            # 提取基础文件名（保留原始格式）
            base_name = os.path.basename(old_path)
            new_name = base_name.split('_HAT')[0] + '.png'
            new_path = os.path.join(dir_path, new_name)

            os.rename(old_path, new_path)
            print(f'Renamed: {old_path} -> {new_path}')


if __name__ == '__main__':
    clean_and_rename_files()
    print("Operation completed!")