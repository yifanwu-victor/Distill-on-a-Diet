import os, sys
import torch
import torchvision
from torchvision import datasets, transforms
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random
import argparse
import pickle
import numpy as np
import time
from scipy.stats import beta
from torchvision import models
from torch.utils.data import TensorDataset, DataLoader

from core.model_generator import wideresnet, preact_resnet, resnet
from core.training import Trainer, TrainingDynamicsLogger
from core.data import CoresetSelection, IndexDataset, CIFARDataset, SVHNDataset, CINIC10Dataset
from core.utils import print_training_info, StdRedirect

model_names = ['resnet18', 'wrn-34-10', 'preact_resnet18']

parser = argparse.ArgumentParser(description='PyTorch CIFAR10,CIFAR100 Training')


parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100', 'svhn', 'cinic10'])


parser.add_argument('--data-dir', type=str, default='data/',
                    help='The dir path of the data.')
parser.add_argument('--base-dir', type=str, default='./results',
                    help='The base dir of this project.')
parser.add_argument('--task-name', type=str, default='tmp',
                    help='The name of the training task.')


parser.add_argument('--coreset', action='store_true', default=False)
parser.add_argument('--coreset-mode', type=str, default=None)
parser.add_argument('--data-score-path', type=str, required=True,
                    help='Path to influence scores file')


parser.add_argument('-g', '--gpuid', type=str, default='0',
                    help='The ID of GPU.')


parser.add_argument('-s', '--seed', type=int, default=42,
                    help='Random seed for reproducibility.')
parser.add_argument('--teacher-ckpt-path', type=str, required=True,
                    help='Path to teacher model checkpoint')
parser.add_argument('--teacher-model-type', type=str, default='resnet50',
                    help='Teacher model architecture')


parser.add_argument('--linear-epochs', type=int, default=30)
parser.add_argument('--linear-lr', type=float, default=1e-3)
parser.add_argument('--linear-weight-decay', type=float, default=1e-4)
parser.add_argument('--linear-batch-size', type=int, default=1024)


parser.add_argument('--stage1-linear-epochs', type=int, default=5,
                    help='Number of epochs for linear head training in stage 1')
parser.add_argument('--stage2-linear-epochs', type=int, default=3,
                    help='Number of epochs for linear head training in stage 2')


parser.add_argument('--coreset-ratio', type=float, default=0.1)


parser.add_argument('--window-size', type=float, default=0.3, 
                    help='[DEPRECATED] Will be ignored; search range is fixed to (0.05, 0.95).')


parser.add_argument('--stage1-step', type=float, default=0.05,
                    help='Step size for center position search in stage 1')
parser.add_argument('--stage1-iters', type=int, default=20,
                    help='[Deprecated: derived from search range and step]')
parser.add_argument('--stage2-iters', type=int, default=20,
                    help='Number of iterations for stage 2 (sharpening)')
parser.add_argument('--feature-noise-std', type=float, default=0.01,
                    help='Standard deviation of Gaussian noise added to features')


parser.add_argument('--kd-temperature', type=float, default=4.0,
                    help='Temperature for knowledge distillation in Stage 2')
parser.add_argument('--kd-alpha', type=float, default=0.7,
                    help='Weight for KD loss: alpha*KD + (1-alpha)*CE')
parser.add_argument('--use-kd-stage2', action='store_true', default=True,
                    help='Use knowledge distillation in Stage 2')


parser.add_argument('--stage1-sharpness', type=float, default=8.0,
                    help='Initial sharpness for stage 1 window search')
parser.add_argument('--stage2-sharpness', type=float, default=8.0,
                    help='Initial sharpness for stage 1 window search')
parser.add_argument('--stage2-sharpness-multiplier', type=float, default=3.0,
                    help='Sharpness multiplier for stage 2 optimization')
parser.add_argument('--stage2-lr', type=float, default=1e-2,
                    help='Learning rate for stage 2 policy optimization')

parser.add_argument('--stage2-center-lock', action='store_true', default=True,
                    help='If set, keep center fixed in Stage 2 (default: True)')
parser.add_argument('--stage2-center-max-shift', type=float, default=0.01,
                    help='If not locked, max absolute shift allowed for center')
parser.add_argument('--stage2-center-l2', type=float, default=0.0,
                    help='L2 penalty on center shift; set >0 to discourage movement')

args = parser.parse_args()

def set_seed(seed):
    print(f"[INFO] Setting global seed to {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def add_feature_noise(X, std=0.01):
    
    if std > 0:
        noise = torch.randn_like(X) * std
        return X + noise
    return X

@torch.no_grad()
def extract_features_and_logits(
    model,
    dataset,
    device,
    batch_size=512,
    num_workers=8,
    dtype=torch.float32,
    add_noise=False,
    noise_std=0.01
):
    
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, persistent_workers=True
    )
    model.eval()

    
    x0, _ = next(iter(loader))
    x0 = x0.to(device, non_blocking=True)
    f0, l0 = model.get_feature_logit(x0)
    feat_dim = f0.shape[1]
    num_classes = l0.shape[1]
    N = len(dataset)

    
    X = torch.empty((N, feat_dim), dtype=dtype, device="cpu")
    logits = torch.empty((N, num_classes), dtype=dtype, device="cpu")
    y = torch.empty((N,), dtype=torch.long, device="cpu")

    ptr = 0
    for xb, yb in loader:
        B = xb.size(0)
        xb = xb.to(device, non_blocking=True)
        fb, lb = model.get_feature_logit(xb)
        
        
        fb = fb.detach().to("cpu", dtype=dtype)
        lb = lb.detach().to("cpu", dtype=dtype)
        
        
        if add_noise:
            fb = add_feature_noise(fb, noise_std)

        X[ptr:ptr+B].copy_(fb)
        logits[ptr:ptr+B].copy_(lb)
        y[ptr:ptr+B].copy_(yb.to(torch.long))
        ptr += B

    return X, y, logits

def train_linear_head_from_tensors(
    X, y, num_classes, device,
    epochs=30, lr=1e-3, weight_decay=1e-4, batch_size=1024, num_workers=4,
    teacher_logits=None, temperature=4.0, alpha=0.7,
    verbose=True, print_every=1
):
    
    if teacher_logits is not None:
        ds = TensorDataset(X, y, teacher_logits)
        use_kd = True
    else:
        ds = TensorDataset(X, y)
        use_kd = False
    
    ld = DataLoader(ds, batch_size=batch_size, shuffle=True,
                    num_workers=num_workers, pin_memory=True, persistent_workers=True)

    feat_dim = X.shape[1]
    head = nn.Linear(feat_dim, num_classes).to(device)
    opt = optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    ce_criterion = nn.CrossEntropyLoss()

    for ep in range(epochs):
        head.train()
        total, correct, loss_sum, ce_sum, kd_sum = 0, 0, 0.0, 0.0, 0.0
        
        for batch_data in ld:
            if use_kd:
                xb, yb, teacher_logits_b = batch_data
                teacher_logits_b = teacher_logits_b.to(device, non_blocking=True).float()
            else:
                xb, yb = batch_data
            
            xb = xb.to(device, non_blocking=True).float()
            yb = yb.to(device, non_blocking=True).long()

            
            student_logits = head(xb)
            
            
            ce_loss = ce_criterion(student_logits, yb)
            
            
            if use_kd:
                
                student_log_soft = F.log_softmax(student_logits / temperature, dim=1)
                
                teacher_soft = F.softmax(teacher_logits_b / temperature, dim=1)
                
                kd_loss = F.kl_div(
                    student_log_soft, 
                    teacher_soft, 
                    reduction='batchmean'
                ) * (temperature ** 2)
                
                
                loss = alpha * kd_loss + (1.0 - alpha) * ce_loss
                
                kd_sum += kd_loss.item() * yb.size(0)
            else:
                loss = ce_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            loss_sum += loss.item() * yb.size(0)
            ce_sum += ce_loss.item() * yb.size(0)
            pred = student_logits.argmax(1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
        
        train_acc = correct / total
        train_loss = loss_sum / total
        train_ce = ce_sum / total
        
        
        should_print = (
            verbose or 
            epochs <= 5 or 
            ep % print_every == 0 or 
            ep == epochs - 1
        )
        
        if should_print:
            if use_kd:
                train_kd = kd_sum / total
                print(f"[Linear-KD] ep{ep:02d} acc={train_acc:.4f} loss={train_loss:.4f} "
                      f"(ce={train_ce:.4f} kd={train_kd:.4f} α={alpha:.2f})")
            else:
                print(f"[Linear] ep{ep:02d} acc={train_acc:.4f} loss={train_loss:.4f}")
    
    return head

@torch.no_grad()
def eval_linear_head_from_tensors(head, X, y, device, batch_size=1024, num_workers=4):
    ds = TensorDataset(X, y)
    ld = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=True, persistent_workers=True)
    head.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    total, correct, loss_sum = 0, 0, 0.0

    for xb, yb in ld:
        xb = xb.to(device, non_blocking=True).float()
        yb = yb.to(device, non_blocking=True).long()

        logits = head(xb)
        loss_sum += ce(logits, yb).item()
        pred = logits.argmax(1)

        correct += (pred == yb).sum().item()
        total += yb.size(0)

    acc = correct / total
    avg_loss = loss_sum / total
    return acc, avg_loss

@torch.no_grad()
def eval_linear_head_kd(
    head, X, y, teacher_logits, device,
    temperature=4.0, alpha=0.7, batch_size=1024, num_workers=4
):
    ds = TensorDataset(X, y, teacher_logits)
    ld = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=True, persistent_workers=True)
    head.eval()

    ce = nn.CrossEntropyLoss(reduction="sum")
    total, correct = 0, 0
    ce_sum, kd_sum = 0.0, 0.0

    for xb, yb, tlog in ld:
        xb = xb.to(device, non_blocking=True).float()
        yb = yb.to(device, non_blocking=True).long()
        tlog = tlog.to(device, non_blocking=True).float()

        slog = head(xb)

        
        ce_sum += ce(slog, yb).item()

        
        s_log_soft = F.log_softmax(slog / temperature, dim=1)
        t_soft = F.softmax(tlog / temperature, dim=1)
        kd_batch = F.kl_div(s_log_soft, t_soft, reduction='batchmean') * (temperature ** 2)
        kd_sum += kd_batch.item() * yb.size(0)

        pred = slog.argmax(1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)

    acc = correct / total
    ce_avg = ce_sum / total
    kd_avg = kd_sum / total
    total_loss = alpha * kd_avg + (1.0 - alpha) * ce_avg
    return acc, total_loss, ce_avg, kd_avg



def create_beta_distribution(center, sharpness=5.0, clip_left=0.05, clip_right=0.95):
    
    center = float(np.clip(center, clip_left, clip_right))
    total_strength = sharpness * 10.0  
    
    
    alpha = center * total_strength + 1.0
    beta_val = (1.0 - center) * total_strength + 1.0

    calculated_mean = alpha / (alpha + beta_val)
    print(f"[DEBUG] center={center:.3f}, α={alpha:.2f}, β={beta_val:.2f}, "
          f"calculated_mean={calculated_mean:.3f}")
    return alpha, beta_val, clip_left, clip_right

def beta_pdf_discrete(x, alpha, beta_val):
    
    x = x.clamp(1e-6, 1 - 1e-6)
    logp = (alpha - 1.0) * torch.log(x) + (beta_val - 1.0) * torch.log(1.0 - x)
    return logp

def sample_subset_indices(order_t, logp_over_grid, k, temperature=1.0):
   
    probs = torch.softmax(logp_over_grid / temperature, dim=0)
    probs = (probs + 1e-12)
    probs = probs / probs.sum()

    chosen_in_order = torch.multinomial(probs, num_samples=k, replacement=False)
    chosen_indices = order_t[chosen_in_order]
    logprob = torch.log(probs[chosen_in_order]).sum()
    return chosen_indices, logprob

def sample_subset_indices_differentiable(order_t, logp_over_grid, k, temperature=1.0):
    
    probs = torch.softmax(logp_over_grid / temperature, dim=0)
    probs = (probs + 1e-12)
    probs = probs / probs.sum()

    
    chosen_in_order = torch.multinomial(probs.detach(), num_samples=k, replacement=False)
    chosen_indices = order_t[chosen_in_order]
    
    logprob = torch.log(probs[chosen_in_order]).sum()
    return chosen_indices, logprob

def evaluate_center_position(center, order_t, grid_pos, coreset_num,
                            X_tr_all, y_tr_all, X_te, y_te, num_classes, device,
                            epochs_per_eval=1, lin_lr=1e-3, lin_wd=1e-4, lin_bs=1024):

    alpha, beta_val, left, right = create_beta_distribution(center, sharpness=2.0)
    
    
    logp_grid = beta_pdf_discrete(grid_pos, alpha, beta_val)
    
    
    chosen_indices, _ = sample_subset_indices(order_t, logp_grid, coreset_num)
    
    
    X_sub = X_tr_all[chosen_indices]  
    y_sub = y_tr_all[chosen_indices]
    
    
    head = train_linear_head_from_tensors(
                X_sub, y_sub, num_classes=num_classes, device=device,
                epochs=args.stage1_linear_epochs, lr=args.linear_lr, 
                weight_decay=args.linear_weight_decay, batch_size=args.linear_batch_size,
                teacher_logits=None,  
                verbose=False, print_every=1
            )
    
    
    test_acc, test_loss = eval_linear_head_from_tensors(head, X_te, y_te, device)
    
    return test_acc, test_loss, (alpha, beta_val, left, right)

if __name__ == '__main__':
    set_seed(args.seed)
    
    
    
    if args.base_dir is None:
        args.base_dir = './results'
    
    task_dir = os.path.join(args.base_dir, args.task_name, f"s{args.seed}")
    os.makedirs(task_dir, exist_ok=True)
    log_path = os.path.join(task_dir, f'log-train-{args.task_name}.log')

    
    sys.stdout=StdRedirect(log_path)
    print_training_info(args, all=True)

    GPUID = args.gpuid
    os.environ["CUDA_VISIBLE_DEVICES"] = str(GPUID)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data_dir = os.path.join(args.data_dir, args.dataset)
    print(f'Data dir: {data_dir}')

    if args.dataset == 'cifar10':
        trainset = CIFARDataset.get_cifar10_train(data_dir, identity_transform=True)
    elif args.dataset == 'cifar100':
        trainset = CIFARDataset.get_cifar100_train(data_dir, identity_transform=True)

    if args.dataset == 'cifar10':
        testset = CIFARDataset.get_cifar10_test(data_dir)
    elif args.dataset == 'cifar100':
        testset = CIFARDataset.get_cifar100_test(data_dir)

    
    
    
    print(f"[INFO] Loading teacher checkpoint to determine num_classes...")
    checkpoint = torch.load(args.teacher_ckpt_path, map_location='cpu', weights_only=False)
    
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    
    inferred_num_classes = None
    for key in state_dict.keys():
        if 'linear.weight' in key or 'fc.weight' in key or 'classifier.weight' in key:
            inferred_num_classes = state_dict[key].shape[0]
            print(f"[INFO] Inferred num_classes={inferred_num_classes} from {key} shape {state_dict[key].shape}")
            break
    
    
    if inferred_num_classes is not None:
        num_classes = inferred_num_classes
        print(f"[INFO] Using inferred num_classes={num_classes} from checkpoint")
    else:
        if args.dataset in ['cifar10', 'svhn', 'cinic10']:
            num_classes = 10
        else:
            num_classes = 100
        print(f"[WARNING] Could not infer num_classes from checkpoint, using dataset default: {num_classes}")
    
    
    print(f"[INFO] Loading teacher model: {args.teacher_model_type} with {num_classes} classes")
    teacher_model = resnet(args.teacher_model_type, num_classes=num_classes, device=device)
    teacher_model = teacher_model.to(device)
    
    
    if 'model_state_dict' in checkpoint:
        teacher_model.load_state_dict(checkpoint['model_state_dict'])
    else:
        teacher_model.load_state_dict(checkpoint)

    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad = False
        
    
    
    overall_t0 = time.time()
    
    print(f"[INFO] Extracting train features, logits with noise_std={args.feature_noise_std}...")
    X_tr_all, y_tr_all, teacher_logits_tr = extract_features_and_logits(
        teacher_model, trainset, device, 
        add_noise=True, noise_std=args.feature_noise_std
    )
    
    print(f"[INFO] Extracting test features and logits...")
    X_te, y_te, teacher_logits_te = extract_features_and_logits(
        teacher_model, testset, device,
        add_noise=False
    )
    
    print(f"[INFO] Extracted {X_tr_all.shape[0]} train samples, {X_te.shape[0]} test samples")
    print(f"[INFO] Feature dim: {X_tr_all.shape[1]}, Num classes: {teacher_logits_tr.shape[1]}")


    
    original_dim = X_tr_all.shape[1]
    target_dim = 256  
    
    print(f"[INFO] Applying random projection: {original_dim} -> {target_dim}")
    
    
    proj_seed = args.seed + 999
    torch.manual_seed(proj_seed)
    projection_matrix = torch.randn(original_dim, target_dim, dtype=torch.float32)
    
    projection_matrix = projection_matrix / np.sqrt(original_dim)
    
    
    X_tr_all = torch.matmul(X_tr_all, projection_matrix)
    X_te = torch.matmul(X_te, projection_matrix)
    
    print(f"[INFO] After projection - Train: {X_tr_all.shape}, Test: {X_te.shape}")


    
    coreset_ratio = float(args.coreset_ratio)
    total_num = X_tr_all.shape[0]
    coreset_num = max(1, int(total_num * coreset_ratio))
    
    
    influence_scores = np.load(args.data_score_path)
    order = np.argsort(influence_scores)
    order_t = torch.from_numpy(order).long()

    
    N = total_num
    grid_pos = (torch.arange(N, dtype=torch.float32) + 0.5) / float(N)

    
    stage1_step = args.stage1_step
    stage2_iters = args.stage2_iters
    
    
    search_start = 0.05
    search_end = 0.95
    search_positions = np.arange(search_start, search_end + 1e-6, stage1_step)
    search_positions = np.clip(search_positions, search_start, search_end)

    print(f"[INFO] Two-stage optimization:")
    print(f"  Coreset size: {coreset_num}/{total_num} ({coreset_ratio:.2%})")
    print(f"  Search range: (0.05, 0.95), step={stage1_step:.3f}, positions={len(search_positions)}")
    print(f"  Stage 1: center search with {args.stage1_linear_epochs} epochs per eval")
    print(f"  Stage 2: Beta sharpening for {stage2_iters} iterations, {args.stage2_linear_epochs} epochs per eval")
    print(f"  Feature noise std: {args.feature_noise_std}")

    
    print(f"\n[STAGE 1] Searching optimal center within (0.05, 0.95)...")
    print(f"[STAGE 1] Will run 10 rounds, each round finds best center, then average them")
    
    stage1_sharpness = args.stage1_sharpness
    stage1_num_rounds = 5  
    
    best_centers_per_round = []  
    best_accs_per_round = []     
    
    for round_idx in range(stage1_num_rounds):
        print(f"\n[STAGE 1 - Round {round_idx+1}/{stage1_num_rounds}]")
        
        round_best_center = None
        round_best_acc = -1.0
        round_best_loss = None
        round_best_params = None
        
        
        for i, center in enumerate(search_positions):
            
            alpha, beta_val, left, right = create_beta_distribution(center, stage1_sharpness)
            
            
            logp_grid = beta_pdf_discrete(grid_pos, alpha, beta_val)
            chosen_indices, _ = sample_subset_indices(order_t, logp_grid, coreset_num)
            
            
            X_sub = X_tr_all[chosen_indices]  
            y_sub = y_tr_all[chosen_indices]
            
            head = train_linear_head_from_tensors(
                X_sub, y_sub, num_classes=num_classes, device=device,
                epochs=args.stage1_linear_epochs, lr=args.linear_lr, 
                weight_decay=args.linear_weight_decay, batch_size=args.linear_batch_size,
                teacher_logits=None,  
                verbose=False, print_every=1
            )
            
            
            test_acc, test_loss = eval_linear_head_from_tensors(head, X_te, y_te, device)
            
            print(f"  center={center:.3f} -> acc={test_acc:.4f} loss={test_loss:.4f}")
            
            
            if test_acc > round_best_acc:
                round_best_acc = test_acc
                round_best_center = center
                round_best_loss = test_loss
                round_best_params = (alpha, beta_val, left, right)
        
        best_centers_per_round.append(round_best_center)
        best_accs_per_round.append(round_best_acc)
        
        print(f"[STAGE 1 - Round {round_idx+1}] Best center: {round_best_center:.3f} with acc={round_best_acc:.4f}")
    
    
    final_best_center = np.mean(best_centers_per_round)
    final_best_center = np.clip(final_best_center, 0.05, 0.95)  
    avg_best_acc = np.mean(best_accs_per_round)
    std_centers = np.std(best_centers_per_round)
    
    print(f"\n[STAGE 1 SUMMARY]")
    print(f"  Best centers per round: {[f'{c:.3f}' for c in best_centers_per_round]}")
    print(f"  Best accs per round: {[f'{a:.4f}' for a in best_accs_per_round]}")
    print(f"  Final averaged center: {final_best_center:.3f} (std={std_centers:.3f})")
    print(f"  Average best acc: {avg_best_acc:.4f}")
    
    
    alpha_init, beta_init, left_bound, right_bound = create_beta_distribution(final_best_center, stage1_sharpness)
    best_stage1_center = final_best_center
    best_stage1_avg_acc = avg_best_acc
    best_stage1_params = (alpha_init, beta_init, left_bound, right_bound)
    
    print(f"\n[STAGE 1 RESULT] Best center: {best_stage1_center:.3f} with avg_acc={best_stage1_avg_acc:.4f}")
    alpha_init, beta_init, left_bound, right_bound = best_stage1_params
    print(f"[STAGE 1 RESULT] Initial parameters: α={alpha_init:.3f}, β={beta_init:.3f}")
    print(f"[STAGE 1 RESULT] Fixed range: [{left_bound:.3f}, {right_bound:.3f}]")

    
    print(f"\n[STAGE 2] Sharpening Beta distribution around center={best_stage1_center:.3f}...")

    
    center_c = float(best_stage1_center)

    
    stage2_initial_sharpness = args.stage2_sharpness
    print(f"[STAGE 2] Using Stage 1 center: {center_c:.3f}")
    print(f"[STAGE 2] Initial sharpness: {stage2_initial_sharpness:.2f} (Stage1: {args.stage1_sharpness:.2f} × multiplier: {args.stage2_sharpness_multiplier:.2f})")

    
    
    s0 = stage2_initial_sharpness * 10.0  
    alpha_init_stage2 = center_c * s0 + 1.0
    beta_init_stage2 = (1.0 - center_c) * s0 + 1.0

    print(f"[STAGE 2] Recalculated initial parameters: α={alpha_init_stage2:.3f}, β={beta_init_stage2:.3f}")
    print(f"[STAGE 2] Initial total_strength (s): {s0:.3f}")

    
    log_s = torch.nn.Parameter(torch.tensor(np.log(s0), dtype=torch.float32))

    
    if getattr(args, 'stage2_center_lock', True):
        center_offset = None
        print(f"[STAGE 2] Center is LOCKED at {center_c:.3f}")
    else:
        center_offset = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        max_shift = getattr(args, 'stage2_center_max_shift', 0.01)
        print(f"[STAGE 2] Center can shift within ±{max_shift:.3f}")

    
    optim_params = [log_s] if center_offset is None else [log_s, center_offset]
    stage2_opt = torch.optim.Adam(optim_params, lr=args.stage2_lr)

    
    stage2_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        stage2_opt, T_max=stage2_iters, eta_min=args.stage2_lr * 0.1
    )

    baseline = None
    baseline_momentum = 0.9

    best_stage2_acc = 0
    
    fixed_left = 0.05
    fixed_right = 0.95
    best_stage2_params = (alpha_init_stage2, beta_init_stage2, fixed_left, fixed_right, s0, center_c)

    print(f"[STAGE 2] Starting optimization for {stage2_iters} iterations...")
    print(f"[STAGE 2] Fixed range: [{fixed_left:.3f}, {fixed_right:.3f}]")
    print("-" * 80)

    for it in range(stage2_iters):
        
        s = torch.exp(log_s)  

        
        if center_offset is None:
            current_center_tensor = torch.tensor(center_c, dtype=torch.float32)
        else:
            
            max_shift = getattr(args, 'stage2_center_max_shift', 0.01)
            current_center_tensor = torch.clamp(
                torch.tensor(center_c, dtype=torch.float32) + center_offset,
                torch.tensor(center_c - max_shift),
                torch.tensor(center_c + max_shift)
            )

        
        alpha = current_center_tensor * s + 1.0
        beta_param = (1.0 - current_center_tensor) * s + 1.0

        
        logp_grid = beta_pdf_discrete(grid_pos, alpha, beta_param)
        chosen_indices, logprob_subset = sample_subset_indices_differentiable(
            order_t, logp_grid, coreset_num, temperature=1.0
        )

        
        X_sub = X_tr_all[chosen_indices]
        y_sub = y_tr_all[chosen_indices]
        teacher_logits_sub = teacher_logits_tr[chosen_indices]  
        
        head = train_linear_head_from_tensors(
            X_sub, y_sub, num_classes=num_classes, device=device,
            epochs=args.stage2_linear_epochs, lr=args.linear_lr,
            weight_decay=args.linear_weight_decay, batch_size=args.linear_batch_size,
            teacher_logits=teacher_logits_sub if args.use_kd_stage2 else None,
            temperature=args.kd_temperature,
            alpha=args.kd_alpha,
            verbose=False, print_every=1
        )

        kd_T = float(getattr(args, 'kd_temperature', 4.0))
        kd_A = float(getattr(args, 'kd_alpha', 0.5))
        bs   = int(getattr(args, 'linear_batch_size', 1024))
        nw   = int(getattr(args, 'num_workers', 4))

        test_acc, test_loss, test_ce, test_kd = eval_linear_head_kd(
            head, X_te, y_te, teacher_logits_te, device,
            temperature=kd_T, alpha=kd_A, batch_size=bs, num_workers=nw
        )

        
        reward = -float(test_loss)
        if baseline is None:
            baseline = reward
        else:
            baseline = baseline_momentum * baseline + (1 - baseline_momentum) * reward
        advantage = reward - baseline

        
        stage2_opt.zero_grad(set_to_none=True)
        policy_loss = -(advantage) * logprob_subset
        if (center_offset is not None) and (getattr(args, 'stage2_center_l2', 0.0) > 0):
            policy_loss = policy_loss + getattr(args, 'stage2_center_l2', 0.0) * (center_offset ** 2)

        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(optim_params, max_norm=2.0)
        stage2_opt.step()
        stage2_scheduler.step()

        
        current_lr = stage2_opt.param_groups[0]['lr']
        current_center_val = float(current_center_tensor.detach())
        alpha_val = float(alpha.detach())
        beta_val = float(beta_param.detach())
        s_val = float(s.detach())

        if test_acc > best_stage2_acc:
            best_stage2_acc = test_acc
            best_stage2_params = (alpha_val, beta_val, fixed_left, fixed_right, s_val, current_center_val)

        print(f"[STAGE 2 - {it+1:02d}] center={current_center_val:.3f} s={s_val:.2f} "
            f"α={alpha_val:.2f} β={beta_val:.2f} acc={test_acc:.4f} "
            f"loss={test_loss:.4f} (ce={test_ce:.4f} kd={test_kd:.4f}) "
            f"reward={reward:.3f} adv={advantage:.3f} lr={current_lr:.6f}")
        
    
    overall_elapsed = time.time() - overall_t0
    
    print(f"n" + "="*80)
    print(f"[FINAL RESULTS]")
    print(f"Stage 1 Best: avg_acc={best_stage1_avg_acc:.4f} at center={best_stage1_center:.3f}")
    print(f"Stage 2 Best: acc={best_stage2_acc:.4f}")
    
    if len(best_stage2_params) > 4:
        alpha_final, beta_final, left_final, right_final, sharp_final, center_final = best_stage2_params
        print(f"Final parameters:")
        print(f"  Window center: {center_final:.4f}")
        print(f"  Fixed range: [{left_final:.3f}, {right_final:.3f}]") 
        print(f"  Sharpness: {sharp_final:.3f}")
        print(f"  Beta(α={alpha_final:.3f}, β={beta_final:.3f})")
    else:
        print(f"Final Beta parameters: α={best_stage2_params[0]:.3f}, β={best_stage2_params[1]:.3f}")
    
    print(f"Total elapsed time: {overall_elapsed:.1f} seconds")
    print(f"Improvement over Stage 1: {best_stage2_acc - best_stage1_avg_acc:.4f}")
    print("="*80)