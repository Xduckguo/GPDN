## Data preparation
Download the pre-extracted features from [here](https://drive.google.com/file/d/1VPz-wrreNWHbTywUrNHvavODKMjZQWP9/view?usp=drive_link) and modify the link of the docker container initialization from below.

## 训练命令
``torchrun --nproc_per_node=4 tools/launch.py \
  configs/charades/sdst_charades.py \
  --launcher torch \
  --exp_name qvh``