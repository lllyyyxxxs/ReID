#!/usr/bin/env python3
# -*- coding:utf-8 -*-
#############################################################
# File: test_dataloader_rcan.py
# Created Date: Tuesday January 12th 2021
# Author: Chen Xuanhong
# Email: chenxuanhongzju@outlook.com
# Last Modified:  Thursday, 20th April 2023 9:31:19 am
# Modified By: Chen Xuanhong
# Copyright (c) 2021 Shanghai Jiao Tong University
#############################################################

import os
import glob
import torch
from PIL import Image
from pathlib import Path
from torchvision import transforms as T

class TestDataset:
    def __init__(   self,
                    dataset_name,
                    data_root,
                    batch_size  = 64,
                    degradation = "bicubic",
                    image_scale = 4,
                    subffix='png'):
        """Initialize and preprocess the B100 dataset."""
        self.data_root      = data_root
        self.image_scale    = image_scale
        self.dataset_name   = dataset_name
        self.subffix        = subffix
        self.dataset        = []
        self.pointer        = 0
        self.batch_size     = batch_size
        self.__preprocess__()
        self.num_images = len(self.dataset)

        if self.dataset_name.lower() == "set5":
            self.dataset_name = "Set5"
        elif self.dataset_name.lower() == "set14":
            self.dataset_name = "Set14"
        elif self.dataset_name.lower() == "b100":
            self.dataset_name = "B100"
        elif self.dataset_name.lower() == "cuhk03_images_detected":
            self.dataset_name = "cuhk03_images_detected"
        elif self.dataset_name.lower() == "cuhk03_images_labeled":
            self.dataset_name = "cuhk03_images_labeled"
        elif self.dataset_name.lower() == "dukemtmc-reid_bounding_box_test":
            self.dataset_name = "dukemtmc-reid_bounding_box_test"
        elif self.dataset_name.lower() == "dukemtmc-reid_bounding_box_train":
            self.dataset_name = "dukemtmc-reid_bounding_box_train"
        elif self.dataset_name.lower() == "dukemtmc-reid_query":
            self.dataset_name = "dukemtmc-reid_query"
        if self.dataset_name.lower() == "market1501_bounding_box_test":
            self.dataset_name = "market1501_bounding_box_test"
        elif self.dataset_name.lower() == "market1501_bounding_box_train":
            self.dataset_name = "market1501_bounding_box_train"
        elif self.dataset_name.lower() == "market1501_query":
            self.dataset_name = "market1501_query"



        c_transforms  = []
        c_transforms.append(T.ToTensor())
        c_transforms.append(T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)))
        self.img_transform = T.Compose(c_transforms)
    
    def __preprocess__(self):
        """Preprocess the B100 dataset."""
        # path = os.path.join(self.data_root,self.dataset_name, '*.%s' % ('png'))
        path = os.path.join(self.data_root, self.dataset_name, '*.%s' % ('jpg'))
        
        print("processing %s images..."%self.dataset_name)
        images = glob.glob(path)
        for item in images:
            self.dataset.append([item])
        print('Finished preprocessing the %s dataset, total image number: %d...'%(self.dataset_name,len(self.dataset)))

    def __call__(self):
        """Return one batch images."""
        if self.pointer >= self.num_images:
            self.pointer = 0
            a = "The end of the story!"
            raise StopIteration(print(a))

        # filename = self.dataset[self.pointer][0]
        filename = self.dataset[self.pointer][0]
        # image = Image.open(filename)
        # filename = self.dataset[self.pointer][1]
        image = Image.open(filename)
        lr = self.img_transform(image)
        file_name = os.path.basename(filename)
        file_name = os.path.splitext(file_name)[0]
        lr_ls = lr.unsqueeze(0)
        nm_ls = [file_name,]

        self.pointer += 1
        return lr_ls, nm_ls
    
    def __len__(self):
        return self.num_images

    def __repr__(self):
        return self.__class__.__name__ + ' (' + self.data_root + ')'