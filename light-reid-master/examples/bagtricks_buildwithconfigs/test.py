import argparse
import sys
sys.path.append('../..')
sys.path.append('.')
import yaml
import lightreid
import torch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', type=str, required=True, help='Path to config file')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    args = parser.parse_args()

    # 加载配置文件
    with open(args.config_file, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    # 初始化引擎
    solver = lightreid.build_engine(config)

    # 加载训练好的模型
    checkpoint = torch.load(args.model_path)
    if 'model' in checkpoint:  # 检查是否是完整检查点
        solver.model.load_state_dict(checkpoint['model'])
    else:  # 直接加载模型权重
        solver.model.load_state_dict(checkpoint)

    # 执行多数据集评估
    solver.smart_eval(onebyone=True, mode='normal')

if __name__ == '__main__':
    main()