# Swin Base
#CUDA_VISIBLE_DEVICES=0 python train.py --config_file configs/msmt17/swin_base.yml MODEL.PRETRAIN_CHOICE 'self' MODEL.PRETRAIN_PATH 'path/to/SOLIDER/log/lup/swin_base/checkpoint_tea.pth' OUTPUT_DIR './log/msmt17/swin_base' SOLVER.BASE_LR 0.0002 SOLVER.OPTIMIZER_NAME 'SGD' MODEL.SEMANTIC_WEIGHT 0.2

# Swin Small
#CUDA_VISIBLE_DEVICES=0 python train.py --config_file configs/msmt17/swin_small.yml MODEL.PRETRAIN_CHOICE 'self' MODEL.PRETRAIN_PATH 'path/to/SOLIDER/log/lup/swin_small/checkpoint_tea.pth' OUTPUT_DIR './log/msmt17/swin_small' SOLVER.BASE_LR 0.0002 SOLVER.OPTIMIZER_NAME 'SGD' MODEL.SEMANTIC_WEIGHT 0.2

# Swin Tiny
#python train.py --config_file configs/market/swin_tiny.yml MODEL.PRETRAIN_CHOICE "self" MODEL.PRETRAIN_PATH "swin/swin_tiny_tea.pth" OUTPUT_DIR "output/market/swin_tiny_market" SOLVER.BASE_LR 0.0008 SOLVER.OPTIMIZER_NAME "SGD" MODEL.SEMANTIC_WEIGHT 0.2
#
#python train.py --config_file configs/market/swin_tiny_sr.yml MODEL.PRETRAIN_CHOICE "self" MODEL.PRETRAIN_PATH "swin/swin_tiny_tea.pth" OUTPUT_DIR "output/market/swin_tiny_market_sr" SOLVER.BASE_LR 0.0008 SOLVER.OPTIMIZER_NAME "SGD" MODEL.SEMANTIC_WEIGHT 0.2
#
#python train.py --config_file configs/market/swin_tiny_sr2.yml MODEL.PRETRAIN_CHOICE "self" MODEL.PRETRAIN_PATH "swin/swin_tiny_tea.pth" OUTPUT_DIR "output/market/swin_tiny_market_sr2" SOLVER.BASE_LR 0.0008 SOLVER.OPTIMIZER_NAME "SGD" MODEL.SEMANTIC_WEIGHT 0.2
#
#
#python train.py --config_file configs/market/swin_tiny_sr3.yml MODEL.PRETRAIN_CHOICE "self" MODEL.PRETRAIN_PATH "swin/swin_tiny_tea.pth" OUTPUT_DIR "output/market/swin_tiny_market_sr3" SOLVER.BASE_LR 0.0008 SOLVER.OPTIMIZER_NAME "SGD" MODEL.SEMANTIC_WEIGHT 0.2

python train.py --config_file configs/market/swin_tiny_hat.yml MODEL.PRETRAIN_CHOICE "self" MODEL.PRETRAIN_PATH "swin/swin_tiny_tea.pth" OUTPUT_DIR "output/market/swin_tiny_hat_market" SOLVER.BASE_LR 0.0008 SOLVER.OPTIMIZER_NAME "SGD" MODEL.SEMANTIC_WEIGHT 0.2

python train.py   --config_file configs/market/swin_tiny_hat.yml   MODEL.PRETRAIN_CHOICE "self" MODEL.PRETRAIN_PATH "swin/swin_tiny_tea.pth" OUTPUT_DIR "output/market/swin_tiny_hat_e2e" SOLVER.BASE_LR 0.0008  SOLVER.OPTIMIZER_NAME "SGD" MODEL.SEMANTIC_WEIGHT 0.2  MODEL.FINETUNE_HAT True  MODEL.HAT_LR_MULT 0.1


shutdown -s -t 30