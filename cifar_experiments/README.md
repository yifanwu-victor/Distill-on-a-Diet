---

##  Usage

-  **`exp_cifar`** for CIFAR (10, 100) experiments

  

---

## Step 1: Train teacher models with the entire dataset
This step produces the teacher checkpoint required later for influence-score computation and for supplying teacher logits during knowledge distillation.

```
python  train_influence.py \
  --dataset  cifar10 \
  --gpuid  0 \
  --epochs  200 \
  --batch-size  256 \
  --lr  0.1 \
  --data-dir ./data \
  --base-dir ./results \
  --task-name teacher-resnet18-cifar10-seed0 \
  --student-model-type resnet18 \
  --seed  0
```
After this step, the teacher checkpoints will be saved to the path specified by `--base-dir`.

---

## Step 2: Influence score calculation
After acquiring the teacher model checkpoint, the influence scores for individual samples can be computed.
#### Tune FriendlySAM and get a refined teacher checkpoint

This step runs `run_tune_friendlysam.py` to fine-tune the teacher with SAM on a validation set, producing a flatter checkpoint for more stable influence-score computation.
```
python run_tune_friendlysam.py \
  --model resnet18 \
  --path_checkpoint ./results/teacher-resnet18-cifar10-seed0/ckpt-best.pt \
  --data_path ./data/cifar10 \
  --dataset cifar10 \
  --split test \
  --batch_size 128 \
  --num_classes 10 \
  --total_steps 1000 \
  --learning_rate 0.01 \
  --momentum 0.9 \
  --weight_decay 0.0005 \
  --scheduler cosine \
  --T_max 1000 \
  --eta_min 0 \
  --seed 0 \
  --gpu 0 \
  --rho 0.1 \
  --lmbda 0.6
```
---
#### Estimate the inverse Hessian

Next, we invoke `get_inv_H.py` to approximate the inverse Hessian of the loss with respect to the model parameters.
```
python get_inv_H.py \
  --dataset cifar10 \ 
  --split test \
  --data_path ./data/cifar10 \
  --model resnet18 \
  --checkpoint_path ./results/teacher-resnet18-cifar10-seed0/final_model.pth \
  --inv_out_path ./results/teacher-resnet18-cifar10-seed0/inv_H.pkl \
  --batch_size 64 \
  --gpu 0 \
```
---
#### Compute per-sample influence scores

Finally, given the tuned teacher checkpoint and the estimated inverse Hessian, we employ `get_inf.py` to compute per-sample influence scores.
```
python get_inf.py \
  --mode self \
  --dataset cifar10 \
  --data_path ./data/cifar10 \
  --model resnet18 \
  --checkpoint_path ./results/teacher-resnet18-cifar10-seed0/final_model.pth \
  --inv_h_path ./results/teacher-resnet18-cifar10-seed0/inv_H.pkl \
  --out_path ./results/teacher-resnet18-cifar10-seed0/inf.npy \
  --batch_size 64 \
  --gpu 0
```
---

## Step 3: Learn Beta parameters for coreset sampling

We use the precomputed influence scores to learn the Beta-distribution parameters (**𝛂**, **𝛃**) that define the sampling probabilities for coresets with different pruning ratio.

-  **`cifar10`** : features projected to 256 dimensions
```
#90% pruning rate
python bilevel-beta-param-selection-c10.py \
  --dataset cifar10 \
  --data-score-path ./results/teacher-resnet18-cifar10-seed0/inf.npy \
  --teacher-ckpt-path ./results/teacher-resnet18-cifar10-seed0/ckpt-best.pt \
  --coreset-ratio 0.1 \
  --stage1-step 0.05 \
  --stage1-sharpness 1.0 \
  --teacher-model-type resnet18 \
  --base-dir ./results \
  --stage2-lr 0.1 \
  --stage1-linear-epochs 2 \
  --stage2-linear-epochs 1 \
  --linear-lr 0.001 \
  --feature-noise-std 0.1 \
  --seed 1
  ```

- **`cifar100`**: no dimensionality reduction

```
#90% pruning rate
python bilevel-beta-param-selection-c100.py \
    --dataset cifar100 \
    --data-score-path ./results/teacher-resnet18-cifar100-seed0/inf.npy \
    --teacher-ckpt-path ./results/teacher-resnet18-cifar100-seed0/ckpt-best.pt \
    --coreset-ratio 0.1 \
    --stage1-step 0.05 \
    --stage1-sharpness 1.0 \
    --teacher-model-type resnet18 \
    --base-dir ./results \
    --stage2-lr 0.1 \
    --linear-lr 0.001 \
    --stage1-linear-epochs 2 \
    --stage2-linear-epochs 1 \
    --feature-noise-std 0.1 \
    --seed 1
```

If you want Beta parameters that are not tailored to the KD setting, you can instead run `bilevel-beta-param-selection-c10/c100-nodistill.py` with the same command-line arguments; only the script name needs to be changed.

---

## Step 4: Training Student Models on Coresets via Knowledge Distillation
Finally, we train student models on Beta-selected coresets using knowledge distillation. The Beta parameters (**𝛂**, **𝛃**) should follow the values obtained in Step 3 for each coreset ratio (the example below uses the ratio 0.1 setting).
```
 #90% pruning rate
 python train_influence.py \
    --dataset cifar10 \
    --iterations 40000 \
    --task-name student-resnet18-teacher-resnet18-cifar10-beta-0.1-seed0-distill \
    --base-dir ./results \
    --data-dir ./data \
    --coreset \
    --coreset-mode beta \
    --data-score-path ./results/teacher-resnet18-cifar10-seed0/inf.npy \
    --coreset-ratio 0.1 \
    --beta-alpha 5.078 \
    --beta-beta 6.406 \
    --beta-temperature 0.5 \
    --student-model-type resnet18 \
    --distill \
    --teacher-model-type resnet18 \
    --teacher-ckpt-path ./results/teacher-resnet18-cifar10-seed0/ckpt-best.pt \
    --distill-alpha 0.5 \
    --distill-temperature 4.0 \
    --seed 0
```

### Training on Beta-selected coresets without distillation

To obtain a supervised baseline, we train on the same Beta-selected coresets without KD, keeping the same influence scores and Beta parameters.
```
 #90% pruning rate
 python train_influence.py \
    --dataset cifar10 \
    --iterations 40000 \
    --task-name student-resnet18-teacher-resnet18-cifar10-beta-0.1-seed0 \
    --base-dir ./results \
    --data-dir ./data \
    --coreset \
    --coreset-mode beta \
    --data-score-path ./results/teacher-resnet18-cifar10-seed0/inf.npy \
    --coreset-ratio 0.1 \
    --beta-alpha 5.078 \
    --beta-beta 6.406 \
    --beta-temperature 0.5 \
    --student-model-type resnet18 \
    --seed 0
  ```
  ---



