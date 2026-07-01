---

##  Usage

-  **`exp_imagenet`** for ImageNet experiments

  

---

## Step 1: Train teacher models with the entire dataset
This step produces the teacher checkpoint required later for influence-score computation and for supplying teacher logits during knowledge distillation.

```
python train_imagenet.py \
  --data-dir /dir/to/data/imagenet \
  --base-dir /path/to/work-dir/imagenet/ \
  --task-name teacher-resnet50-imagenet-seed0 \
  --epochs 60 \
  --batch-size 128 \
  --lr 0.1 \
  --scheduler cosine \
  --student-model-type resnet50 \
  --seed 0

```
After this step, the teacher checkpoints will be saved to the path specified by `--base-dir`.

---
##  Step 2: Precomputing teacher logits for efficient knowledge distillation

To avoid repeatedly forwarding ImageNet samples through the teacher model during knowledge distillation, we first precompute and cache the teacher logits on the full training set. 

```
python train_imagenet.py \
  --data-dir /dir/to/data/imagenet \
  --base-dir /path/to/work-dir/imagenet/ \
  --task-name kd-cache \
  --student-model-type resnet50 \
  --distill \
  --teacher-model-type resnet50 \
  --teacher-ckpt-path /path/to/teacher/checkpoint-best \
  --kd-cache-only \
  --batch-size 256 \
```

## Step 3: Influence score calculation
After acquiring the teacher model checkpoint, the influence scores for individual samples can be computed.
#### Tune FriendlySAM and get a refined teacher checkpoint

This step runs `run_tune_friendlysam.py` to fine-tune the teacher with SAM on a validation set, producing a flatter checkpoint for more stable influence-score computation.
```
python run_tune_friendlysam_imagenet.py  \
	--model  resnet50 \
	--path_checkpoint /path/to/teacher/checkpoint-best \
	--data_path  /dir/to/data/imagenet \
	--split  test \
	--batch_size  128 \
	--num_classes  1000 \
	--total_steps  1000 \
	--learning_rate  0.01 \
	--momentum  0.9 \
	--weight_decay  0.0005 \
	--scheduler  cosine \
	--T_max  1000 \
	--eta_min  0 \
	--seed  0 \
	--rho  0.1 \
	--lmbda  0.6
```
---
#### Estimate the inverse Hessian

Next, we invoke `get_inv_H.py` to approximate the inverse Hessian of the loss with respect to the model parameters.
```
python get_inv_H_imagenet.py  \
	--dataset  imagenet \
	--split  test \
	--data_path  /dir/to/data/imagenet \
	--model  resnet50 \
	--batch_size 64 \
	--checkpoint_path  /path/to/teacher/final_model.pth \
	--inv_out_path  /path/to/teacher/inv_H.pkl
```
---
#### Compute per-sample influence scores

Finally, given the tuned teacher checkpoint and the estimated inverse Hessian, we employ `get_inf.py` to compute per-sample influence scores.
```
python get_inf_imagenet.py \
	--mode  self \
	--dataset  imagenet \
	--data_path  /dir/to/data/imagenet \
	--model  resnet50 \
	--batch_size  64 \
	--checkpoint_path  /path/to/teacher/final_model.pth \
	--inv_h_path  /path/to/teacher/inv_H.pkl \
	--out_path  /path/to/teacher/inf.npy
```
---

## Step 4: Learn Beta parameters for coreset sampling

We use the precomputed influence scores to learn the Beta-distribution parameters (**𝛂**, **𝛃**) that define the sampling probabilities for coresets with different pruning ratio.


```
#90% pruning rate
python  bilevel-beta-param-selection-imagenet.py  \
	--data-dir  /dir/to/data/imagenet \
	--data-score-path  /path/to/teacher/inf.npy \
	--teacher-ckpt-path  /path/to/teacher/checkpoint-best \
	--teacher-model-type  resnet50 \
	--base-dir  /path/to/work-dir/imagenet/ \
	--task-name  beta-parameters \
	--coreset-ratio  0.1 \
	--stage1-step  0.05 \
	--stage1-sharpness  1.0 \
	--stage2-lr  0.1 \
	--stage1-linear-epochs  1 \
	--stage2-linear-epochs  1 \
	--linear-lr  0.01 \
	--feature-noise-std  0.1 \
	--seed  0 \
	--cache-path  /root/autodl-tmp/results_beta/features_cache_s0.npz
  ```


## Step 5: Training Student Models on Coresets via Knowledge Distillation
Finally, we train student models on Beta-selected coresets using knowledge distillation. The Beta parameters (**𝛂**, **𝛃**) should follow the values obtained in Step 3 for each coreset ratio (the example below uses the ratio 0.1 setting).
```
#90% pruning rate
python  train_imagenet.py \
	--data-dir  /dir/to/data/imagenet \
	--base-dir  /path/to/work-dir/imagenet/ \
	--task-name  student-resnet50-teacher-resnet50-imagenet-beta-0.1-distill \
	--student-model-type  resnet50 \
	--iterations  300000 \
	--lr  0.1 \
	--scheduler  cosine \
	--batch-size  128 \
	--coreset \
	--coreset-mode  beta \
	--data-score-path   /path/to/teacher/inf.npy \
	--coreset-ratio  0.1 \
	--beta-alpha  7.683 \
	--beta-beta  6.042 \
	--beta-temperature  0.5 \
	--distill \
	--teacher-model-type  resnet50 \
	--teacher-ckpt-path  /path/to/teacher/checkpoint-best \
	--kd-use-cache \
	--kd-cache-path  /path/to/kd-cache/kd_logits.npy \
	--distill-alpha  0.5 \
	--distill-temperature  4.0 \
	--ignore-td  \
```

### Training on Beta-selected coresets without distillation

To obtain a supervised baseline, we train on the same Beta-selected coresets without KD, keeping the same influence scores and Beta parameters.
```
#90% pruning rate
python  train_imagenet.py \
	--data-dir  /dir/to/data/imagenet \
	--base-dir  /path/to/work-dir/imagenet/ \
	--task-name  student-resnet50-teacher-resnet50-imagenet-beta-0.1 \
	--student-model-type  resnet50 \
	--iterations  300000 \
	--lr  0.1 \
	--scheduler  cosine \
	--batch-size  128 \
	--coreset \
	--coreset-mode  beta \
	--data-score-path   /path/to/teacher/inf.npy \
	--coreset-ratio  0.1 \
	--beta-alpha  7.683 \
	--beta-beta  6.042 \
	--beta-temperature  0.5 \
	--ignore-td  \
  ```
  ---



