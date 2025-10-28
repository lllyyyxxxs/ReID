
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