import os


def compare_directories(dir1, dir2):
    # 获取两个目录下的所有文件名（不包括子目录）
    files_in_dir1 = set(os.listdir(dir1))
    files_in_dir2 = set(os.listdir(dir2))

    # 找出在 dir1 中有而 dir2 中没有的文件
    missing_in_dir2 = files_in_dir1 - files_in_dir2
    # 找出在 dir2 中有而 dir1 中没有的文件
    missing_in_dir1 = files_in_dir2 - files_in_dir1

    # 如果有不同的文件，输出
    if missing_in_dir2:
        print(f"Files in {dir1} but not in {dir2}:")
        for file in missing_in_dir2:
            print(file)

    if missing_in_dir1:
        print(f"Files in {dir2} but not in {dir1}:")
        for file in missing_in_dir1:
            print(file)


# 示例目录路径
dir1 = 'D:\\Desktop\\SR\\HAT\\datasets\\DF2K_train_HR_sub'
dir2 = 'D:\\Desktop\\SR\\HAT\\datasets\\DF2K_train_LR_bicubic\\X2_sub'

# 调用比较函数
compare_directories(dir1, dir2)
