#python test_pisasr.py --pretrained_model_path preset/models/stable-diffusion-2-1-base --pretrained_path preset/models/pisa_sr.pkl --process_size 128 --upscale 2 --input_image preset/test_datasets/market1501/bounding_box_test --output_dir experiments/test/market1501/bounding_box_test --lambda_pix 0.425 --lambda_sem 0.0425
#
#python test_pisasr.py --pretrained_model_path preset/models/stable-diffusion-2-1-base --pretrained_path preset/models/pisa_sr.pkl --process_size 128 --upscale 2 --input_image preset/test_datasets/market1501/bounding_box_train --output_dir experiments/test/market1501/bounding_box_train --lambda_pix 0.425 --lambda_sem 0.0425
#
#python test_pisasr.py --pretrained_model_path preset/models/stable-diffusion-2-1-base --pretrained_path preset/models/pisa_sr.pkl --process_size 128 --upscale 2 --input_image preset/test_datasets/market1501/query --output_dir experiments/test/market1501/query --lambda_pix 0.425 --lambda_sem 0.0425


python test_pisasr.py --pretrained_model_path preset/models/stable-diffusion-2-1-base --pretrained_path preset/models/pisa_sr.pkl --process_size 256 --upscale 2 --input_image preset/test_datasets/cuhk03/images_detected --output_dir experiments/test/cuhk03/images_detected --lambda_pix 0.425 --lambda_sem 0.0425

python test_pisasr.py --pretrained_model_path preset/models/stable-diffusion-2-1-base --pretrained_path preset/models/pisa_sr.pkl --process_size 256 --upscale 2 --input_image preset/test_datasets/cuhk03/images_labeled --output_dir experiments/test/cuhk03/images_labeled --lambda_pix 0.425 --lambda_sem 0.0425


python test_pisasr.py --pretrained_model_path preset/models/stable-diffusion-2-1-base --pretrained_path preset/models/pisa_sr.pkl --process_size 256 --upscale 2 --input_image preset/test_datasets/DukeMTMC-reID/bounding_box_test --output_dir experiments/test/DukeMTMC-reID/bounding_box_test --lambda_pix 0.425 --lambda_sem 0.0425

python test_pisasr.py --pretrained_model_path preset/models/stable-diffusion-2-1-base --pretrained_path preset/models/pisa_sr.pkl --process_size 256 --upscale 2 --input_image preset/test_datasets/DukeMTMC-reID/bounding_box_train --output_dir experiments/test/DukeMTMC-reID/bounding_box_train --lambda_pix 0.425 --lambda_sem 0.0425

python test_pisasr.py --pretrained_model_path preset/models/stable-diffusion-2-1-base --pretrained_path preset/models/pisa_sr.pkl --process_size 256 --upscale 2 --input_image preset/test_datasets/DukeMTMC-reID/query --output_dir experiments/test/DukeMTMC-reID/query --lambda_pix 0.425 --lambda_sem 0.0425

shutdown -s -t 30


