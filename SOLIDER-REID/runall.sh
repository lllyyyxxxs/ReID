# Swin Base
#CUDA_VISIBLE_DEVICES=0 python train.py --config_file configs/msmt17/swin_base.yml MODEL.PRETRAIN_CHOICE 'self' MODEL.PRETRAIN_PATH 'path/to/SOLIDER/log/lup/swin_base/checkpoint_tea.pth' OUTPUT_DIR './log/msmt17/swin_base' SOLVER.BASE_LR 0.0002 SOLVER.OPTIMIZER_NAME 'SGD' MODEL.SEMANTIC_WEIGHT 0.2

# Swin Small
#CUDA_VISIBLE_DEVICES=0 python train.py --config_file configs/msmt17/swin_small.yml MODEL.PRETRAIN_CHOICE 'self' MODEL.PRETRAIN_PATH 'path/to/SOLIDER/log/lup/swin_small/checkpoint_tea.pth' OUTPUT_DIR './log/msmt17/swin_small' SOLVER.BASE_LR 0.0002 SOLVER.OPTIMIZER_NAME 'SGD' MODEL.SEMANTIC_WEIGHT 0.2

# Swin Tiny
python train.py --config_file configs/market/swin_tiny.yml MODEL.PRETRAIN_CHOICE "self" MODEL.PRETRAIN_PATH "swin/swin_tiny_tea.pth" OUTPUT_DIR "output/market/swin_tiny_market" SOLVER.BASE_LR 0.0008 SOLVER.OPTIMIZER_NAME "SGD" MODEL.SEMANTIC_WEIGHT 0.2

python train.py --config_file configs/market/swin_tiny_sr.yml MODEL.PRETRAIN_CHOICE "self" MODEL.PRETRAIN_PATH "swin/swin_tiny_tea.pth" OUTPUT_DIR "output/market/swin_tiny_market_sr" SOLVER.BASE_LR 0.0008 SOLVER.OPTIMIZER_NAME "SGD" MODEL.SEMANTIC_WEIGHT 0.2

python train.py --config_file configs/market/swin_tiny_sr2.yml MODEL.PRETRAIN_CHOICE "self" MODEL.PRETRAIN_PATH "swin/swin_tiny_tea.pth" OUTPUT_DIR "output/market/swin_tiny_market_sr2" SOLVER.BASE_LR 0.0008 SOLVER.OPTIMIZER_NAME "SGD" MODEL.SEMANTIC_WEIGHT 0.2

python train.py --config_file configs/market/swin_tiny_sr3.yml MODEL.PRETRAIN_CHOICE "self" MODEL.PRETRAIN_PATH "swin/swin_tiny_tea.pth" OUTPUT_DIR "output/market/swin_tiny_market_sr3" SOLVER.BASE_LR 0.0008 SOLVER.OPTIMIZER_NAME "SGD" MODEL.SEMANTIC_WEIGHT 0.2



python test.py --config_file configs/market/swin_tiny.yml TEST.WEIGHT 'output/market/swin_tiny_market/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/swin_tiny_market_test" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr.yml TEST.WEIGHT 'output/market/swin_tiny_market/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/imgsr_swin_tiny_market_test" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr2.yml TEST.WEIGHT 'output/market/swin_tiny_market/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/imgsr2_swin_tiny_market_test" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr3.yml TEST.WEIGHT 'output/market/swin_tiny_market/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/imgsr3_tiny_market_test" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2

python test.py --config_file configs/market/swin_tiny.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/swin_tiny_market_test_sr" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/imgsr_swin_tiny_market_test_sr" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr2.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/imgsr2_swin_tiny_market_test_sr" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr3.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/imgsr3_tiny_market_test_sr" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2

python test.py --config_file configs/market/swin_tiny.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr2/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/swin_tiny_market_test_sr2" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr2/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/imgsr_swin_tiny_market_test_sr2" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr2.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr2/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/imgsr2_swin_tiny_market_test_sr2" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr3.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr2/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/imgsr3_tiny_market_test_sr2" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2

python test.py --config_file configs/market/swin_tiny.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr3/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/swin_tiny_market_test_sr3" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr3/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/imgsr_swin_tiny_market_test_sr3" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr2.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr3/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/imgsr2_swin_tiny_market_test_sr3" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr3.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr3/transformer_120.pth' OUTPUT_DIR "output/market_test_norerank/imgsr3_tiny_market_test_sr3" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2


python test.py --config_file configs/market/swin_tiny.yml TEST.WEIGHT 'output/market/swin_tiny_market/transformer_120.pth' OUTPUT_DIR "output/market_test/swin_tiny_market_test" TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr.yml TEST.WEIGHT 'output/market/swin_tiny_market/transformer_120.pth' OUTPUT_DIR "output/market_test/imgsr_swin_tiny_market_test" TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr2.yml TEST.WEIGHT 'output/market/swin_tiny_market/transformer_120.pth' OUTPUT_DIR "output/market_test/imgsr2_swin_tiny_market_test" TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr3.yml TEST.WEIGHT 'output/market/swin_tiny_market/transformer_120.pth' OUTPUT_DIR "output/market_test/imgsr3_tiny_market_test" TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2

python test.py --config_file configs/market/swin_tiny.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr/transformer_120.pth' OUTPUT_DIR "output/market_test/swin_tiny_market_test_sr" TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr/transformer_120.pth' OUTPUT_DIR "output/market_test/imgsr_swin_tiny_market_test_sr" TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr2.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr/transformer_120.pth' OUTPUT_DIR "output/market_test/imgsr2_swin_tiny_market_test_sr" TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr3.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr/transformer_120.pth' OUTPUT_DIR "output/market_test/imgsr3_tiny_market_test_sr" TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2

python test.py --config_file configs/market/swin_tiny.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr2/transformer_120.pth' OUTPUT_DIR "output/market_test/swin_tiny_market_test_sr2" TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr2/transformer_120.pth' OUTPUT_DIR "output/market_test/imgsr_swin_tiny_market_test_sr2" TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr2.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr2/transformer_120.pth' OUTPUT_DIR "output/market_test/imgsr2_swin_tiny_market_test_sr2" TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr3.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr2/transformer_120.pth' OUTPUT_DIR "output/market_test/imgsr3_tiny_market_test_sr2" TEST.RE_RANKING True MODEL.SEMANTIC_WEIGHT 0.2

python test.py --config_file configs/market/swin_tiny.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr3/transformer_120.pth' OUTPUT_DIR "output/market_test/swin_tiny_market_test_sr3" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr3/transformer_120.pth' OUTPUT_DIR "output/market_test/imgsr_swin_tiny_market_test_sr3" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr2.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr3/transformer_120.pth' OUTPUT_DIR "output/market_test/imgsr2_swin_tiny_market_test_sr3" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2
python test.py --config_file configs/market/swin_tiny_sr3.yml TEST.WEIGHT 'output/market/swin_tiny_market_sr3/transformer_120.pth' OUTPUT_DIR "output/market_test/imgsr3_tiny_market_test_sr3" TEST.RE_RANKING False MODEL.SEMANTIC_WEIGHT 0.2

shutdown -s -t 30