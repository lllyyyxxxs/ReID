#!/usr/bin/env python
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import pickle as pkl
import sys
import torch

if __name__ == "__main__":
    input = sys.argv[1]
    # obj = torch.load(input, map_location="cpu")
    # 修改convert_model.py中的加载代码
    obj = torch.load(input, map_location="cpu", weights_only=False)  # 显式关闭安全模式
    obj = obj["teacher"]
    torch.save(obj,sys.argv[2])

# python convert_model.py swin/checkpoint-sr.pth swin/checkpoint_tea-sr.pth
# python convert_model.py swin/solider-base.pth swin/solider-base_tea.pth
# python convert_model.py swin/swin_tiny.pth swin/swin_tiny_tea.pth