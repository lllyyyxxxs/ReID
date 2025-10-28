
import argparse
import sys
sys.path.append('../..')
sys.path.append('.')
import torch
import lightreid
import yaml
import time
import numpy as np



def main():
    # ------------------- 参数解析与配置加载 -------------------
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', type=str, default='path/to/config.yaml', help='配置文件路径')
    parser.add_argument('--model_path', type=str, default='path/to/model.pth', help='模型权重路径')
    args = parser.parse_args()

    # 加载配置文件
    with open(args.config_file) as file:
        config = yaml.load(file, Loader=yaml.FullLoader)

    # ------------------- 初始化推理模型 -------------------
    inference = lightreid.build_inference(config, model_path=args.model_path, use_gpu=False)

    # ------------------- 处理图像并提取特征 -------------------
    img_paths = [
        './imgs/3006_c1s1_f000.jpg',
        './imgs/3006_c2s1_f000.jpg',
        './imgs/3007_c1s1_f000.jpg',
        './imgs/3007_c2s1_f000.jpg',
        './imgs/3008_c1s1_f000.jpg',
        './imgs/3008_c2s1_f000.jpg',
        './imgs/3013_c1s1_f000.jpg',
        './imgs/3013_c2s1_f000.jpg',
    ]
    features = inference.process(img_paths, return_type='numpy')

    # ------------------- 计算特征相似度矩阵 -------------------
    print('feature shape: {}'.format(features.shape))
    cosine_similarity = np.matmul(features, features.transpose([1,0]))
    print('cosine similarity as below: ')
    print(cosine_similarity)

if __name__ == '__main__':
    # 添加项目路径（根据实际需要调整）
    main()