import argparse
import os.path as osp
from config import cfg
from basicsr.utils import get_root_logger, init_tb_loggers
from basicsr.data import build_dataset
from model import build_joint_model  # 新增联合模型构建函数
from solver import make_optimizer
from processor import do_train_joint  # 修改后的训练流程


def main():
    # 配置文件加载（兼容HAT参数）
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/joint_config.yml")
    args = parser.parse_args()

    # 加载并冻结配置
    cfg.merge_from_file(args.config)
    cfg.freeze()

    # 初始化日志
    logger = get_root_logger(log_level=logging.INFO)

    # 构建联合数据加载器
    train_loader = build_dataset({
        'reid': cfg.DATASETS.REID,
        'sr': cfg.DATASETS.SR
    })

    # 构建联合模型（保留ReID损失）
    model = build_joint_model(cfg)

    # 优化器仅修改学习率参数
    optimizer = make_optimizer(cfg, model, lr=cfg.SOLVER.BASE_LR)

    # 启动联合训练（复用ReID损失函数）
    do_train_joint(
        cfg,
        model,
        train_loader,
        optimizer,
        logger=logger
    )


if __name__ == '__main__':
    main()