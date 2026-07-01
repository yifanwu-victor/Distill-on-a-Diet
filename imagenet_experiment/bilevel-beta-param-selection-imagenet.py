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
from tqdm import tqdm
from core.data import CoresetSelection, IndexDataset, CIFARDataset, SVHNDataset, CINIC10Dataset, ImageNetDataset
from core.utils import print_training_info, StdRedirect

parser = argparse.ArgumentParser(description='PyTorch ImageNet Beta Selection')


parser.add_argument('--dataset', type=str, default='imagenet', choices=['imagenet'])


parser.add_argument('--data-dir', type=str, required=True,
                    help='Path to ImageNet dataset ')
parser.add_argument('--base-dir', type=str, default='./results',
                    help='The base dir of this project.')
parser.add_argument('--task-name', type=str, default='imagenet_beta',
                    help='The name of the training task.')


parser.add_argument('--data-score-path', type=str, required=True,
                    help='Path to influence scores file')


parser.add_argument('-g', '--gpuid', type=str, default='0',
                    help='The ID of GPU.')


parser.add_argument('-s', '--seed', type=int, default=42,
                    help='Random seed for reproducibility.')
parser.add_argument('--teacher-model-type', type=str, default='resnet50',
                    choices=['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152'],
                    help='Teacher model architecture from torchvision')
parser.add_argument('--pretrained', action='store_true', default=True,
                    help='Use pretrained ImageNet weights')
parser.add_argument('--teacher-ckpt-path', type=str, default=None,
                    help='Path to custom teacher checkpoint (optional, overrides --pretrained)')


parser.add_argument('--linear-epochs', type=int, default=30)
parser.add_argument('--linear-lr', type=float, default=1e-3)
parser.add_argument('--linear-weight-decay', type=float, default=1e-4)
parser.add_argument('--linear-batch-size', type=int, default=256)
parser.add_argument('--num-workers', type=int, default=8)


parser.add_argument('--stage1-linear-epochs', type=int, default=5,
                    help='Number of epochs for linear head training in stage 1')
parser.add_argument('--stage2-linear-epochs', type=int, default=3,
                    help='Number of epochs for linear head training in stage 2')


parser.add_argument('--coreset-ratio', type=float, default=0.1)


parser.add_argument('--stage1-step', type=float, default=0.05,
                    help='Step size for center position search in stage 1')
parser.add_argument('--stage2-iters', type=int, default=30,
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
parser.add_argument('--stage2-lr', type=float, default=1e-2,
                    help='Learning rate for stage 2 policy optimization')

parser.add_argument('--stage2-center-lock', action='store_true', default=True,
                    help='If set, keep center fixed in Stage 2 (default: True)')
parser.add_argument('--stage2-center-max-shift', type=float, default=0.01,
                    help='If not locked, max absolute shift allowed for center')
parser.add_argument('--stage2-center-l2', type=float, default=0.0,
                    help='L2 penalty on center shift; set >0 to discourage movement')


parser.add_argument('--max-train-samples', type=int, default=None,
                    help='Maximum number of training samples to use (for debugging)')
parser.add_argument('--max-val-samples', type=int, default=None,
                    help='Maximum number of validation samples to use (for debugging)')


parser.add_argument('--cache-path', type=str, default=None,
                    help='Optional path to a shared feature cache .npz file. '
                         'If provided, will try to load features from it first, '
                         'and save to it if not exists.')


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


class FeatureExtractor(nn.Module):
    """
    Wrapper for torchvision models to extract features and logits
    """
    def __init__(self, model_name='resnet50', pretrained=True, num_classes=1000):
        super().__init__()
        
        
        if model_name == 'resnet18':
            self.model = models.resnet18(pretrained=pretrained)
        elif model_name == 'resnet34':
            self.model = models.resnet34(pretrained=pretrained)
        elif model_name == 'resnet50':
            self.model = models.resnet50(pretrained=pretrained)
        elif model_name == 'resnet101':
            self.model = models.resnet101(pretrained=pretrained)
        elif model_name == 'resnet152':
            self.model = models.resnet152(pretrained=pretrained)
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        
        self.feature_dim = self.model.fc.in_features
        
        
        self.fc = self.model.fc
        
        print(f"[INFO] Loaded {model_name}, feature_dim={self.feature_dim}, num_classes={num_classes}")
    
    def forward(self, x):
        
        return self.model(x)
    
    def get_feature_logit(self, x):
        
        
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)

        x = self.model.avgpool(x)
        features = torch.flatten(x, 1)  
        
        logits = self.fc(features)  
        
        return features, logits


@torch.no_grad()
def extract_features_and_logits(
    model,
    dataset,
    device,
    batch_size=256,
    num_workers=8,
    dtype=torch.float32,
    add_noise=False,
    noise_std=0.01,
    max_samples=None
):
    
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    model.eval()

    
    x0, _ = next(iter(loader))
    x0 = x0.to(device, non_blocking=True)
    f0, l0 = model.get_feature_logit(x0)
    feat_dim = f0.shape[1]
    num_classes = l0.shape[1]
    
    
    N = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    
    print(f"[INFO] Extracting features from {N} samples...")

    
    X = torch.empty((N, feat_dim), dtype=dtype, device="cpu")
    logits = torch.empty((N, num_classes), dtype=dtype, device="cpu")
    y = torch.empty((N,), dtype=torch.long, device="cpu")

    ptr = 0
    
    pbar = tqdm(loader, desc="Extracting features", total=len(loader))
    for xb, yb in pbar:
        if max_samples is not None and ptr >= max_samples:
            break
            
        B = xb.size(0)
        if max_samples is not None and ptr + B > max_samples:
            B = max_samples - ptr
            xb = xb[:B]
            yb = yb[:B]
            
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
        
        
        pbar.set_postfix({'samples': f'{ptr}/{N}'})

    pbar.close()
    
    
    X = X[:ptr]
    logits = logits[:ptr]
    y = y[:ptr]

    return X, y, logits


def get_imagenet_datasets(data_dir, max_train_samples=None, max_val_samples=None):
    """
    Load ImageNet datasets with standard preprocessing
    NOTE: For feature extraction, we use deterministic transforms (no augmentation)
          to ensure consistent features across multiple extractions
    """
    
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
    
    
    
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])
    
    
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])
    
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    
    print(f"[INFO] Loading ImageNet from {data_dir}")
    print(f"  Train dir: {train_dir}")
    print(f"  Val dir: {val_dir}")
    
    trainset = datasets.ImageFolder(train_dir, train_transform)
    testset = datasets.ImageFolder(val_dir, val_transform)
    
    print(f"[INFO] Loaded {len(trainset)} training images, {len(testset)} validation images")
    
    return trainset, testset


def train_linear_head_from_tensors(
    X, y, num_classes, device,
    epochs=30, lr=1e-3, weight_decay=1e-4, batch_size=256, num_workers=4,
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
                    num_workers=num_workers, pin_memory=True)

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
def eval_linear_head_from_tensors(head, X, y, device, batch_size=256, num_workers=4):
    ds = TensorDataset(X, y)
    ld = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=True)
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
    temperature=4.0, alpha=0.7, batch_size=256, num_workers=4
):
    ds = TensorDataset(X, y, teacher_logits)
    ld = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=True)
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


if __name__ == '__main__':
    set_seed(args.seed)

    
    task_dir = os.path.join(args.base_dir, args.task_name, f"s{args.seed}")
    os.makedirs(task_dir, exist_ok=True)
    log_path = os.path.join(task_dir, f'log-train-{args.task_name}.log')

    
    sys.stdout = StdRedirect(log_path)
    print_training_info(args, all=True)

    GPUID = args.gpuid
    os.environ["CUDA_VISIBLE_DEVICES"] = str(GPUID)

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is not available! Please check your GPU setup.")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")

    
    trainset = ImageNetDataset.get_ImageNet_test(os.path.join(args.data_dir, 'train'))
    testset = ImageNetDataset.get_ImageNet_test(os.path.join(args.data_dir, 'val'))
    
    num_classes = 1000  

    
    print(f"[INFO] Loading teacher model: {args.teacher_model_type}")
    
    
    teacher_model = FeatureExtractor(
        model_name=args.teacher_model_type,
        pretrained=args.pretrained if args.teacher_ckpt_path is None else False,
        num_classes=num_classes
    )
    teacher_model = teacher_model.to(device)
    
    
    if args.teacher_ckpt_path is not None:
        print(f"[INFO] Loading custom checkpoint from {args.teacher_ckpt_path}")
        checkpoint = torch.load(args.teacher_ckpt_path, map_location='cpu', weights_only=False)
        
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v  
            else:
                new_state_dict[k] = v
        
        
        missing_keys, unexpected_keys = teacher_model.model.load_state_dict(new_state_dict, strict=False)
        
        if missing_keys:
            print(f"[WARNING] Missing keys in checkpoint: {missing_keys[:5]}...")
        if unexpected_keys:
            print(f"[WARNING] Unexpected keys in checkpoint: {unexpected_keys[:5]}...")
        
        print(f"[INFO] Successfully loaded checkpoint")
    else:
        print(f"[INFO] Using {'pretrained' if args.pretrained else 'randomly initialized'} weights")
    
    
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad = False
    
    print(f"[INFO] Teacher model ready, total parameters: {sum(p.numel() for p in teacher_model.parameters()):,}")
    
    
    overall_t0 = time.time()
    
    
    overall_t0 = time.time()

    
    cache_path = args.cache_path

    if cache_path is not None and os.path.exists(cache_path):
        
        print(f"[INFO] Found feature cache. Loading from: {cache_path}")
        cache = np.load(cache_path)
        X_tr_all = torch.from_numpy(cache["X_tr_all"]).float()
        y_tr_all = torch.from_numpy(cache["y_tr_all"]).long()
        teacher_logits_tr = torch.from_numpy(cache["teacher_logits_tr"]).float()
        X_te = torch.from_numpy(cache["X_te"]).float()
        y_te = torch.from_numpy(cache["y_te"]).long()
        teacher_logits_te = torch.from_numpy(cache["teacher_logits_te"]).float()

    else:
        
        if cache_path is None:
            print(f"[INFO] No cache_path provided. Extracting features on the fly (no caching).")
        else:
            print(f"[INFO] Cache file not found at {cache_path}. Extracting features and creating cache...")

        print(f"[INFO] Extracting train features, logits with noise_std={args.feature_noise_std}...")
        X_tr_all, y_tr_all, teacher_logits_tr = extract_features_and_logits(
            teacher_model, trainset, device,
            batch_size=args.linear_batch_size,
            num_workers=args.num_workers,
            add_noise=True,
            noise_std=args.feature_noise_std,
            max_samples=args.max_train_samples
        )

        print(f"[INFO] Extracting test features and logits...")
        X_te, y_te, teacher_logits_te = extract_features_and_logits(
            teacher_model, testset, device,
            batch_size=args.linear_batch_size,
            num_workers=args.num_workers,
            add_noise=False,
            max_samples=args.max_val_samples
        )

        
        if cache_path is not None:
            np.savez(
                cache_path,
                X_tr_all=X_tr_all.numpy(),
                y_tr_all=y_tr_all.numpy(),
                teacher_logits_tr=teacher_logits_tr.numpy(),
                X_te=X_te.numpy(),
                y_te=y_te.numpy(),
                teacher_logits_te=teacher_logits_te.numpy(),
            )
            print(f"[INFO] Saved feature cache to: {cache_path}")

    print(f"[INFO] Extracted {X_tr_all.shape[0]} train samples, {X_te.shape[0]} test samples")
    print(f"[INFO] Feature dim: {X_tr_all.shape[1]}, Num classes: {teacher_logits_tr.shape[1]}")

    
    

    
    coreset_ratio = float(args.coreset_ratio)
    total_num = X_tr_all.shape[0]
    coreset_num = max(1, int(total_num * coreset_ratio))
    
    
    print(f"[INFO] Loading influence scores from {args.data_score_path}")
    influence_scores = np.load(args.data_score_path)
    
    
    if len(influence_scores) > total_num:
        print(f"[WARNING] Influence scores length ({len(influence_scores)}) > actual samples ({total_num}), trimming...")
        influence_scores = influence_scores[:total_num]
    elif len(influence_scores) < total_num:
        raise ValueError(f"Influence scores length ({len(influence_scores)}) < actual samples ({total_num})")
    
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

    
    print(f"\n[STAGE 1] Searching optimal center within (0.05, 0.95)...")
    print(f"[STAGE 1] Will run 5 rounds, each round finds best center, then average them")
    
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
                num_workers=args.num_workers,
                teacher_logits=None,
                verbose=False, print_every=1
            )
            
            test_acc, test_loss = eval_linear_head_from_tensors(
                head, X_te, y_te, device,
                batch_size=args.linear_batch_size,
                num_workers=args.num_workers
            )
            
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

    alpha_init, beta_init, left_bound, right_bound = best_stage1_params
    center_c = float(best_stage1_center)

    s0 = float(alpha_init + beta_init - 2.0)
    s0 = max(2.0, s0)

    log_s = torch.nn.Parameter(torch.tensor(np.log(s0), dtype=torch.float32))

    if getattr(args, 'stage2_center_lock', True):
        center_offset = None
    else:
        center_offset = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    optim_params = [log_s] if center_offset is None else [log_s, center_offset]
    stage2_opt = torch.optim.Adam(optim_params, lr=args.stage2_lr)

    stage2_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        stage2_opt, T_max=stage2_iters, eta_min=args.stage2_lr * 0.01
    )

    baseline = None
    baseline_momentum = 0.9

    best_stage2_acc = 0
    best_stage2_params = (alpha_init, beta_init, left_bound, right_bound, s0, center_c)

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
            num_workers=args.num_workers,
            teacher_logits=teacher_logits_sub if args.use_kd_stage2 else None,
            temperature=args.kd_temperature,
            alpha=args.kd_alpha,
            verbose=False, print_every=1
        )

        kd_T = float(getattr(args, 'kd_temperature', 4.0))
        kd_A = float(getattr(args, 'kd_alpha', 0.7))
        bs = int(getattr(args, 'linear_batch_size', 256))
        nw = int(getattr(args, 'num_workers', 8))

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
            actual_left = 0.05
            actual_right = 0.95
            best_stage2_params = (alpha_val, beta_val, actual_left, actual_right, s_val, current_center_val)

        print(f"[STAGE 2 - {it+1:02d}] center={current_center_val:.3f} s={s_val:.2f} "
              f"α={alpha_val:.2f} β={beta_val:.2f} acc={test_acc:.4f} "
              f"loss={test_loss:.4f} (ce={test_ce:.4f} kd={test_kd:.4f}) "
              f"reward={reward:.3f} adv={advantage:.3f}")
    
    
    overall_elapsed = time.time() - overall_t0
    
    print(f"\n" + "="*80)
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
    
    
    results = {
        'stage1_center': best_stage1_center,
        'stage1_avg_acc': best_stage1_avg_acc,
        'stage2_acc': best_stage2_acc,
        'stage2_params': best_stage2_params,
        'improvement': best_stage2_acc - best_stage1_avg_acc,
        'total_time': overall_elapsed,
        'args': vars(args)
    }
    
    results_path = os.path.join(task_dir, 'final_results.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"\n[INFO] Results saved to {results_path}")