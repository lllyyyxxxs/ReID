from torch import load

# 加载预训练权重文件
pretrained_path = "../experiments/HAT_Pretrained_Models/HAT_SRx2_ImageNet-pretrain.pth"
pretrained_dict = load(pretrained_path)["params_ema"]  # 注意键名是否为 params_ema

# 打印前 20 个键名（避免输出过长）
print("==== Pretrained Model Keys ====")
for idx, key in enumerate(pretrained_dict.keys()):
    print(key)