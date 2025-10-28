from PIL import Image
import os

# 定义GTmod3文件夹路径
input_folder = 'D:\\Desktop\\SR\\HAT\\datasets\\Set5\\GTmod2'  # 输入图像所在的文件夹路径
output_folder = 'D:\\Desktop\\SR\\HAT\\datasets\\Set5\\GTmod3'  # 输出图像保存的文件夹路径

# 遍历GTmod3文件夹中的所有图片文件
for filename in os.listdir(input_folder):
    if filename.endswith('.png'):  # 支持PNG和JPG格式的图像
        img_path = os.path.join(input_folder, filename)
        img = Image.open(img_path)

        # 获取原始图像的尺寸
        width, height = img.size

        # 将图像的分辨率调整为原来的两倍
        new_width = width * 2
        new_height = height * 2

        # 调整图像大小
        resized_img = img.resize((new_width, new_height), Image.BICUBIC)

        # 保存调整后的图像到输出文件夹
        resized_img.save(os.path.join(output_folder, filename))

print(f"所有图片已处理并保存到 '{output_folder}' 文件夹.")
