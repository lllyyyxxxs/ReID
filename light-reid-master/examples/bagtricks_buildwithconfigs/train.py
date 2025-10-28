import argparse, ast
import sys
sys.path.append('../..')
sys.path.append('.')
import torch
import lightreid
import time
import argparse
import lightreid
import yaml

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', type=str, default='./configs/base_config.yaml', help='')
    args = parser.parse_args()

    with open(args.config_file) as file:
        config = yaml.load(file, Loader=yaml.FullLoader)
    solver = lightreid.build_engine(config)

    # 训练
    solver.train(eval_freq=10)

    # 测试
    # solver.resume_latest_model()
    # solver.smart_eval(onebyone=True, mode='normal')

    # 可视化
    solver.resume_latest_model()
    solver.visualize()

if __name__ == '__main__':
    main()  # 确保主逻辑在保护块内执行