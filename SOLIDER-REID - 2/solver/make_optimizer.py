import torch


def make_optimizer(cfg, model, center_criterion):
    base_lr = cfg.SOLVER.BASE_LR
    weight_decay = cfg.SOLVER.WEIGHT_DECAY
    hat_lr_mult = getattr(cfg.MODEL, "HAT_LR_MULT", 0.1)  # 若没配置则默认0.1

    params = []

    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue

        # 默认学习率和权重衰减
        lr = base_lr
        wd = weight_decay

        # --- 原有 bias / fc 特殊规则 ---
        if "bias" in key:
            lr = base_lr * cfg.SOLVER.BIAS_LR_FACTOR
            wd = cfg.SOLVER.WEIGHT_DECAY_BIAS

        if cfg.SOLVER.LARGE_FC_LR:
            if "classifier" in key or "arcface" in key:
                lr = base_lr * 2
                print('Using two times learning rate for fc')

        # --- 新增：HAT 模块使用单独 lr 缩放 ---
        if key.startswith("hat.") or key.split('.')[0] == "hat":
            lr = base_lr * hat_lr_mult

        params += [{"params": [value], "lr": lr, "weight_decay": wd}]

    # --- 构造优化器 ---
    if cfg.SOLVER.OPTIMIZER_NAME == 'SGD':
        optimizer = torch.optim.SGD(params, lr=base_lr,
                                    momentum=cfg.SOLVER.MOMENTUM)
    elif cfg.SOLVER.OPTIMIZER_NAME == 'AdamW':
        optimizer = torch.optim.AdamW(params, lr=base_lr,
                                      weight_decay=weight_decay)
    else:
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(
            params, lr=base_lr)

    # --- Center Loss 优化器（原样保留） ---
    optimizer_center = torch.optim.SGD(center_criterion.parameters(),
                                       lr=cfg.SOLVER.CENTER_LR)

    return optimizer, optimizer_center
