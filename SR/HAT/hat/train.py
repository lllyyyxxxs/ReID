import os.path as osp

import hat.archs
import hat.data
import hat.models
from basicsr.train import train_pipeline

if __name__ == '__main__':
    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    print("testtest")
    print(__file__)
    print(osp.pardir)
    print(root_path)
    train_pipeline(root_path)
