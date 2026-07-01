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
from datetime import datetime
from scipy.stats import beta
from torchvision import models

from core.model_generator import wideresnet, preact_resnet, resnet
from core.training import Trainer, TrainingDynamicsLogger
from core.data import CoresetSelection, IndexDataset, CIFARDataset, SVHNDataset, CINIC10Dataset

from core.utils import print_training_info, StdRedirect

model_names = ['resnet18', 'wrn-34-10', 'preact_resnet18']

parser = argparse.ArgumentParser(description='PyTorch CIFAR10,CIFAR100 Training')


parser.add_argument('--epochs', type=int, metavar='N',
                    help='The number of epochs to train a model.')
parser.add_argument('--iterations', type=int, metavar='N',
                    help='The number of iteration to train a model; conflict with --epoch.')
parser.add_argument('--batch-size', type=int, default=256, metavar='N',
                    help='input batch size for training (default: 256)')
parser.add_argument('--lr', type=float, default=0.1)

parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100', 'svhn', 'cinic10','tinyimagenet'])


parser.add_argument('--iterations-per-testing', type=int, default=800, metavar='N',
                    help='The number of iterations for testing model')


parser.add_argument('--data-dir', type=str, default='../data/',
                    help='The dir path of the data.')
parser.add_argument('--base-dir', type=str,
                    help='The base dir of this project.')
parser.add_argument('--task-name', type=str, default='tmp',
                    help='The name of the training task.')


parser.add_argument('--coreset', action='store_true', default=False)
parser.add_argument('--coreset-mode', type=str, default=None)

parser.add_argument('--data-score-path', type=str)
parser.add_argument('--coreset-key', type=str)
parser.add_argument('--data-score-descending', type=int, default=0,
                    help='Set 1 to use larger score data first.')
parser.add_argument('--class-balanced', type=int, default=0,
                    help='Set 1 to use the same class ratio as to the whole dataset.')
parser.add_argument('--coreset-ratio', type=float)
parser.add_argument('--exclude-ratio', type=float)
parser.add_argument('--start-ratio', type=float, default=0.1,
                    help='Start ratio for window selection')

parser.add_argument('--end-ratio', type=float, default=0.2,
                    help='End ratio for window selection ')

parser.add_argument('--beta-temperature', type=float, default=1.0,
                    help='softmax temperature for beta discrete sampling over (0,1) grid')
parser.add_argument('--beta-alpha', type=float, default=0.1,
                    help='parameter of beta selection')
parser.add_argument('--beta-beta', type=float, default=0.2,
                    help='parameter of beta selection')



parser.add_argument('--mis-key', type=str)
parser.add_argument('--mis-data-score-descending', type=int, default=0,
                    help='Set 1 to use larger score data first.')
parser.add_argument('--mis-ratio', type=float)


parser.add_argument('--reversed-ratio', type=float,
                    help="Ratio for the coreset, not the whole dataset.")


parser.add_argument('-g', '--gpuid', type=str, default='0',
                    help='The ID of GPU.')


parser.add_argument('--distill', action='store_true',
                    help='Enable knowledge distillation')

parser.add_argument('--teacher-ckpt-path', type=str, default=None,
                    help='Path to teacher model checkpoint')
parser.add_argument('--teacher-model-type', type=str, default='resnet50',
                    help='Teacher model architecture')
parser.add_argument('--student-model-type', type=str, default='resnet18',
                    help='Student model architecture')

parser.add_argument('--distill-alpha', type=float, default=0.5,
                    help='Distillation loss weight alpha')
parser.add_argument('--distill-temperature', type=float, default=4.0,
                    help='Temperature for soft label smoothing')

parser.add_argument('-s', '--seed', type=int, default=42,
                    help='Random seed for reproducibility.')

parser.add_argument('--kd-verify-cache', type=int, default=0,
                    help='Verify cached logits vs online teacher for N batches (0=disable)')
parser.add_argument('--kd-verify-exit', action='store_true', default=False,
                    help='After verification, exit without training')
parser.add_argument(
    '--std', type=int, default=0,
    help='1 = use logit reshaping KD (teacher logits std-normalization), 0 = vanilla KD'
)

parser.add_argument(
    '--class-std-dir', type=str, default=None,
    help='directory that contains per-class std.npy, e.g. ./selected_samples/cifar10/medium/resnet50/'
)

parser.add_argument('--kd-cache-path', type=str, default=None,
                    help='Path to cached teacher logits (.npy)')
parser.add_argument('--kd-cache-dtype', type=str, default='float16',
                    choices=['float16', 'float32'])
parser.add_argument('--kd-cache-only', action='store_true', default=False,
                    help='Only build teacher logits cache (no training) and exit')
parser.add_argument('--kd-use-cache', action='store_true', default=False,
                    help='Use cached teacher logits for distillation (teacher forward disabled)')


parser.add_argument('--stratas', type=int, default=50)
parser.add_argument('--tau-feat', type=float, default=2.0)
parser.add_argument('--exclude-lowest-ratio', type=float, default=0.0)
parser.add_argument('--band-q-low', type=float, default=0.30)
parser.add_argument('--band-q-high', type=float, default=0.80)
parser.add_argument('--extreme-cap', type=float, default=0.20)
parser.add_argument('--teacher-logits-path', type=str)


parser.add_argument('--kd-warmup-epochs', type=int, default=1,
                    help='Warm-up epochs on identity trainset before KD-coreset')
parser.add_argument('--student-logits-path', type=str, default=None,
                    help='Where to save student logits after warmup')
parser.add_argument('--eval-batch-size', type=int, default=512,
                    help='Batch size for identity/eval loaders')
parser.add_argument('--kd-score-norm', type=str, default='l2', choices=['l1','l2'],
                    help='Norm used for ||p_tau - q_tau||')


parser.add_argument('--dual-target-probs-path', type=str, default=None,
                    help='Path to DUAL target probabilities (.npy) [T, N]')
parser.add_argument('--dual-c-d', type=float, default=4.0,
                    help='c_D parameter for DUAL beta sampling')
parser.add_argument('--dual-beta-T', type=int, default=30,
                    help='Number of epochs to use from target_probs (default: 30)')
parser.add_argument('--dual-mis-ratio', type=float, default=0.2,
                    help='Misclassification ratio for DUAL stratified sampling')




args = parser.parse_args()
start_time = datetime.now()

def set_seed(seed):
    print(f"[INFO] Setting global seed to {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(args.seed)

def make_model(model_type: str, num_classes: int, device):
    
    name = str(model_type).lower()
    if name.startswith('wrn-'):
        return wideresnet(name, num_classes=num_classes, device=device)
    else:
        return resnet(name, num_classes=num_classes, device=device)


assert args.epochs is None or args.iterations is None, "Both epochs and iterations are used!"


print(f'Dataset: {args.dataset}')

task_dir = os.path.join(args.base_dir, args.task_name)
os.makedirs(task_dir, exist_ok=True)
last_ckpt_path = os.path.join(task_dir, f'ckpt-last.pt')
best_ckpt_path = os.path.join(task_dir, f'ckpt-best.pt')
td_path = os.path.join(task_dir, f'td-{args.task_name}.pickle')
log_path = os.path.join(task_dir, f'log-train-{args.task_name}.log')


sys.stdout=StdRedirect(log_path)
print_training_info(args, all=True)

print(f'Last ckpt path: {last_ckpt_path}')

GPUID = args.gpuid
os.environ["CUDA_VISIBLE_DEVICES"] = str(GPUID)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

data_dir = os.path.join(args.data_dir, args.dataset)
print(f'Data dir: {data_dir}')

if args.dataset == 'cifar10':
    trainset = CIFARDataset.get_cifar10_train(data_dir)
elif args.dataset == 'cifar100':
    trainset = CIFARDataset.get_cifar100_train(data_dir)
elif args.dataset == 'svhn':
    trainset = SVHNDataset.get_svhn_train(data_dir)
elif args.dataset == 'cinic10':
    trainset = CINIC10Dataset.get_cinic10_train(data_dir)



coreset_key = args.coreset_key
coreset_ratio = args.coreset_ratio
coreset_descending = (args.data_score_descending == 1)


def random_sampling(data, keep_ratio=0.1):
    
    total = len(data)
    selected_num = int(total * keep_ratio)
    selected_indices = np.random.choice(total, size=selected_num, replace=False)
    return selected_indices

def stratified_sampling_numpy(data, keep_ratio, stratas=50, exclude_lowest_ratio=0.0):
    
    all_indices = np.arange(len(data))
    sample_num = int(keep_ratio * len(data))

    if exclude_lowest_ratio > 0:
        
        cutoff_index = int(len(data) * exclude_lowest_ratio)
        sorted_idx = np.argsort(data)  
        mask = np.ones(len(data), dtype=bool)
        mask[sorted_idx[:cutoff_index]] = False

        data = data[mask]
        all_indices = all_indices[mask]

        print(f"Excluded lowest {exclude_lowest_ratio*100:.1f}% scores -> retained {len(data)} samples.")

    
    min_score = data.min()
    max_score = data.max() * 1.0001
    step = (max_score - min_score) / stratas

    def bin_range(k):
        return min_score + k * step, min_score + (k + 1) * step

    
    strata_num = np.zeros(stratas, dtype=int)
    for i in range(stratas):
        start, end = bin_range(i)
        mask = (data >= start) & (data < end)
        strata_num[i] = mask.sum()
    print(strata_num)

    
    sorted_idx = np.argsort(strata_num)
    budgets = np.zeros(stratas, dtype=int)
    remaining = sample_num

    for i, strata_i in enumerate(sorted_idx):
        rest_bins = stratas - i
        avg = remaining // rest_bins
        this_budget = min(strata_num[strata_i], avg)
        budgets[strata_i] = this_budget
        remaining -= this_budget

    
    selected_indices = []
    for i in range(stratas):
        start, end = bin_range(i)
        mask = (data >= start) & (data < end)
        candidates = all_indices[mask]
        if budgets[i] > 0 and len(candidates) > 0:
            sampled = np.random.choice(candidates, size=budgets[i], replace=False)
            selected_indices.extend(sampled.tolist())

    return np.array(selected_indices)


def topk_sampling(data, keep_ratio=0.1, exclude_ratio=0.0):

    total = len(data)
    sorted_idx = np.argsort(data)  
    start = int(total * exclude_ratio)
    end = int(total * (exclude_ratio + keep_ratio))

    selected_indices = sorted_idx[start:end]
    return selected_indices

def _softmax_stable_np(logits, temperature=1.0):
    z = logits / max(temperature, 1e-12)
    z = z - np.max(z)
    p = np.exp(z)
    s = np.sum(p)
    return p / max(s, 1e-12)

def window_selection_sampling(data, start_ratio, end_ratio, descending=False):
    
    total = len(data)
    
    if descending:
        
        sorted_idx = np.argsort(-data)  
        
    else:
        
        sorted_idx = np.argsort(data)

    start = int(total * start_ratio)
    end = int(total * (end_ratio))
    selected_indices = sorted_idx[start:end]
    return selected_indices

def dual_beta_sampling(prune_rate, c_d, target_probs, mask, score, beta_T=30):
   
    data_length = target_probs.shape[-1]
    
    
    if target_probs.shape[0] < beta_T:
        print(f"[WARNING] target_probs has only {target_probs.shape[0]} epochs, "
              f"using all instead of requested {beta_T}")
        beta_T = target_probs.shape[0]
    
    target_probs = torch.tensor(target_probs)[:beta_T]
    pred_mean = target_probs.mean(axis=0)  

    subset_n = int((1 - prune_rate) * data_length)
    
    
    anchor_mean = pred_mean[mask[-10:]].mean()
    
    
    y_b = 15 * (1 - anchor_mean) * (1 - prune_rate ** c_d)
    y_a = 16 - y_b
    
    
    from scipy.stats import beta
    pdf_y = beta.pdf(pred_mean.numpy(), y_a, y_b)
    joint_p = pdf_y * score
    
    
    remain_id = np.random.choice(
        data_length, 
        p=joint_p / joint_p.sum(), 
        size=subset_n, 
        replace=False
    )
    
    print(f"[DUAL Beta] Used {beta_T} epochs, y_a={y_a:.3f}, y_b={y_b:.3f}, "
          f"anchor_mean={anchor_mean:.3f}")
    
    return remain_id


def beta_distribution_sampling(data, alpha, beta_param, keep_ratio, temperature=1.0, seed=42):

    assert data.ndim == 1, "data must be 1-D array of scores"
    N = len(data)
    k = int(np.floor(keep_ratio * N))
    k = max(min(k, N), 1)

    
    order = np.argsort(data)                 
    
    grid_pos = (np.arange(N, dtype=np.float64) + 0.5) / N
    eps = 1e-6
    x = np.clip(grid_pos, eps, 1.0 - eps)

    
    logp = (alpha - 1.0) * np.log(x) + (beta_param - 1.0) * np.log(1.0 - x)

    
    p = _softmax_stable_np(logp, temperature=temperature)

    
    rng = np.random.default_rng(seed)
    chosen_pos = rng.choice(N, size=k, replace=False, p=p)
    selected_indices = order[np.sort(chosen_pos)]  

    return selected_indices





def _softmax_np(x, tau=1.0, axis=-1):
    x = x / max(tau, 1e-12)
    x = x - x.max(axis=axis, keepdims=True)
    ex = np.exp(x)
    return ex / np.clip(ex.sum(axis=axis, keepdims=True), 1e-12, None)

def kd_logit_grad_score(teacher_logits, student_logits, tau=2.0, norm='l2'):

    q = _softmax_np(teacher_logits, tau=tau, axis=1)
    p = _softmax_np(student_logits,  tau=tau, axis=1)
    diff = p - q
    if norm == 'l1':
        return np.abs(diff).sum(axis=1)
    return np.sqrt((diff**2).sum(axis=1))

@torch.no_grad()
def get_student_logits(student_model, dataset, device, batch_size=256, num_workers=4):
    
    student_model.eval()
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    outs = []
    use_amp = torch.cuda.is_available()
    autocast = torch.cuda.amp.autocast if use_amp else torch.cpu.amp.autocast
    for batch in loader:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        x = x.to(device, non_blocking=True)
        with autocast():
            logits = student_model(x)
        if isinstance(logits, (tuple, list)): logits = logits[0]
        if hasattr(logits, "logits"): logits = logits.logits
        outs.append(logits.detach().float().cpu().numpy())
    return np.concatenate(outs, axis=0)  

if args.coreset:
    if args.coreset_mode != 'random':
        if args.data_score_path.endswith('.npy'):
            inf_scores = np.load(args.data_score_path)
            data_score = {args.coreset_key: inf_scores}
            labels = torch.tensor([trainset[i][1] for i in range(len(trainset))])
            data_score['targets'] = labels
        else:
            with open(args.data_score_path, 'rb') as f:
                data_score = pickle.load(f)

    
    
        if args.coreset_key not in data_score:
                raise ValueError(f"Score key '{args.coreset_key}' not found in data_score. "
                            f"Available keys: {list(data_score.keys())}")
            
        influence_scores = data_score[args.coreset_key]
        if isinstance(influence_scores, torch.Tensor):
            influence_scores = influence_scores.cpu().numpy()
            
        print(f"[Coreset] Loaded '{args.coreset_key}' scores from {args.data_score_path}")
        print(f"[Coreset] Score shape: {influence_scores.shape}, "
                f"min={influence_scores.min():.4f}, max={influence_scores.max():.4f}")
    
   
    if args.coreset_mode == 'random':
        
        coreset_index = random_sampling(influence_scores, keep_ratio=args.coreset_ratio)
        
    elif args.coreset_mode == 'stratified':
        
        coreset_index = stratified_sampling_numpy(influence_scores, keep_ratio=args.coreset_ratio, stratas=50, exclude_lowest_ratio=args.exclude_ratio)

    elif args.coreset_mode == 'topk':
        
        coreset_index = topk_sampling(influence_scores, keep_ratio=0.1, exclude_ratio=0.1)
        
    elif args.coreset_mode == 'topk_2':

        coreset_index = topk_sampling(influence_scores, keep_ratio=0.1, exclude_ratio=0.3)
        
    elif args.coreset_mode == 'window_selection':
        
        coreset_index = window_selection_sampling(influence_scores, start_ratio=args.start_ratio, end_ratio=args.end_ratio, descending=(args.data_score_descending == 1))
    
    elif args.coreset_mode == 'beta':
    
        assert len(influence_scores) == len(trainset), \
            f"score length {len(influence_scores)} != train size {len(trainset)}"
        coreset_index = beta_distribution_sampling(
            data=influence_scores,
            alpha=float(args.beta_alpha),
            beta_param=float(args.beta_beta),
            keep_ratio=float(args.coreset_ratio),
            temperature=float(getattr(args, 'beta_temperature', 1.0)),
            seed=int(getattr(args, 'seed', 42))
        )
        

    elif args.coreset_mode == 'pregenerated':

        assert args.data_score_path is not None, \
            "pregenerated mode requires --data-score-path pointing to .npy index file"
        
        if not os.path.exists(args.data_score_path):
            raise FileNotFoundError(f"Index file not found: {args.data_score_path}")
        
        print(f"[Pregenerated] Loading indices from: {args.data_score_path}")
        coreset_index = np.load(args.data_score_path)
        
        
        coreset_index = coreset_index.astype(int)
        
        
        print(f"[Pregenerated] Loaded {len(coreset_index)} samples")
        print(f"[Pregenerated] Index range: [{coreset_index.min()}, {coreset_index.max()}]")
        print(f"[Pregenerated] Sum of indices: {coreset_index.sum()}")
        
        assert coreset_index.min() >= 0, "Invalid index: negative values found"
        assert coreset_index.max() < len(trainset), \
            f"Invalid index: max={coreset_index.max()} >= dataset_size={len(trainset)}"
        
        
        unique_count = len(np.unique(coreset_index))
        if unique_count != len(coreset_index):
            print(f"[WARNING] Found {len(coreset_index) - unique_count} duplicate indices!")
        else:
            print(f"[Pregenerated] ✓ No duplicate indices")
        
        
        actual_ratio = len(coreset_index) / len(trainset)
        print(f"[Pregenerated] Actual keep ratio: {actual_ratio:.2%}")
    

    elif args.coreset_mode == 'dual_beta':
        
        assert args.dual_target_probs_path is not None, \
            "dual_beta requires --dual-target-probs-path (target_probs.npy)"
        
        
        target_probs = np.load(args.dual_target_probs_path)  
        print(f"[DUAL Beta] Loaded target_probs shape: {target_probs.shape}")
        
        
        
        mask = np.argsort(influence_scores)  
        
        
        prune_rate = 1 - args.coreset_ratio  
        coreset_index = dual_beta_sampling(
            prune_rate=prune_rate,
            c_d=args.dual_c_d,
            target_probs=target_probs,
            mask=mask,
            score=influence_scores,
            beta_T=args.dual_beta_T
        )
        print(f"[DUAL Beta] Selected {len(coreset_index)} samples "
              f"(prune_rate={prune_rate:.2f}, c_d={args.dual_c_d}, T={args.dual_beta_T})")


    elif args.coreset_mode == 'kd_grad':
        
        
        num_classes = 10 if args.dataset in ['cifar10','svhn','cinic10'] else 100
        
        
        if args.dataset == 'cifar10':
            id_trainset = CIFARDataset.get_cifar10_train(data_dir, identity_transform=True)
        elif args.dataset == 'cifar100':
            id_trainset = CIFARDataset.get_cifar100_train(data_dir, identity_transform=True)
        elif args.dataset == 'svhn':
            id_trainset = SVHNDataset.get_svhn_train(data_dir, transform=torchvision.transforms.ToTensor())
        elif args.dataset == 'cinic10':
            id_trainset = CINIC10Dataset.get_cinic10_train(data_dir, identity_transform=True)
        else:
            raise ValueError(f'identity dataset not supported for {args.dataset}')
        N = len(id_trainset)

        
        if getattr(args, 'teacher_logits_path', None):
            teacher_logits = np.load(args.teacher_logits_path)  
            assert teacher_logits.shape[0] == N, 
        else:
            assert args.distill, 
            
            teacher_model = resnet(args.teacher_model_type, num_classes=num_classes, device=device).to(device)
            ckpt_t = torch.load(args.teacher_ckpt_path, map_location=device)
            teacher_model.load_state_dict(ckpt_t['model_state_dict'])
            teacher_model.eval()
            with torch.no_grad():
                t_loader = torch.utils.data.DataLoader(id_trainset, batch_size=args.eval_batch_size,
                                                       shuffle=False, num_workers=8, pin_memory=True)
                outs = []
                for x,_ in t_loader:
                    x = x.to(device, non_blocking=True)
                    out = teacher_model(x).detach().float().cpu().numpy()
                    outs.append(out)
                teacher_logits = np.concatenate(outs, axis=0)
            print(f"[INFO] Built teacher logits online: {teacher_logits.shape}")

        
        print(f"[KD-GRAD] Warm-up student for {args.kd_warmup_epochs} epoch(s) on identity trainset...")
        student_tmp = resnet(args.student_model_type, num_classes=num_classes, device=device).to(device)
        student_tmp.train()

        opt = torch.optim.SGD(student_tmp.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4, nesterov=True)
        T = float(getattr(args, 'distill_temperature', 4.0))
        alpha = float(getattr(args, 'distill_alpha', 0.5))
        ce_loss = nn.CrossEntropyLoss()

        warm_loader = torch.utils.data.DataLoader(
            id_trainset, batch_size=args.eval_batch_size, shuffle=False, num_workers=8, pin_memory=True
        )

        
        for ep in range(int(args.kd_warmup_epochs)):
            student_tmp.train()
            idx_ptr = 0
            for x, y in warm_loader:
                B = x.size(0)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                t_logits = torch.from_numpy(teacher_logits[idx_ptr:idx_ptr+B]).to(device)
                idx_ptr += B

                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    s_logits = student_tmp(x)
                    
                    log_p = F.log_softmax(s_logits / T, dim=1)
                    q = F.softmax(t_logits / T, dim=1)
                    kd = F.kl_div(log_p, q, reduction='batchmean') * (T * T)
                    
                    ce = ce_loss(s_logits, y)
                    loss = (1 - alpha) * kd + alpha * ce

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        
        student_logits = get_student_logits(
            student_model=student_tmp, dataset=id_trainset, device=device,
            batch_size=args.eval_batch_size, num_workers=8
        )
        if getattr(args, 'student_logits_path', None):
            np.save(args.student_logits_path, student_logits)
            print(f"[KD-GRAD] Saved student logits -> {args.student_logits_path} shape={student_logits.shape}")

        
        kd_score = kd_logit_grad_score(
            teacher_logits=teacher_logits, student_logits=student_logits,
            tau=float(getattr(args, 'tau_feat', 2.0)),
            norm=str(getattr(args, 'kd_score_norm', 'l2'))
        )  

        
        q = _softmax_np(teacher_logits, tau=float(getattr(args,'tau_feat',2.0)), axis=1)
        entropy = -(q * np.log(np.clip(q, 1e-12, None))).sum(axis=1)
        low_q, high_q = float(getattr(args,'band_q_low',0.30)), float(getattr(args,'band_q_high',0.80))
        ent_low, ent_high = np.quantile(entropy, [low_q, high_q])
        band_mask = (entropy >= ent_low) & (entropy <= ent_high)

        
        
        try:
            labels_np = np.array(id_trainset.targets)
        except Exception:
            labels_np = np.array([id_trainset[i][1] for i in range(N)], dtype=int)

        total_k = int(np.floor(args.coreset_ratio * N))
        classes = np.unique(labels_np)
        counts = {c: int((labels_np == c).sum()) for c in classes}
        per_c = {c: int(np.floor(args.coreset_ratio * counts[c])) for c in classes}
        rest = total_k - sum(per_c.values())
        if rest > 0:
            order = sorted(classes, key=lambda c: counts[c], reverse=True)
            for c in order[:rest]:
                per_c[c] += 1

        selected = []
        for c in classes:
            idx_c = np.where(labels_np == c)[0]
            idx_band_c = idx_c[band_mask[idx_c]]
            pool = idx_band_c if len(idx_band_c) > 0 else idx_c
            take = min(per_c[c], len(pool))
            order = np.argsort(kd_score[pool])[::-1]  
            selected.extend(pool[order[:take]].tolist())

        coreset_index = np.array(selected, dtype=int)



        
    trainset = torch.utils.data.Subset(trainset, coreset_index)
    print(len(trainset))


trainset = IndexDataset(trainset)
print(len(trainset))


cached_logits = None
if args.distill and getattr(args, 'kd_use_cache', False):
    if args.kd_cache_path is None:
        
        args.kd_cache_path = os.path.join(
            args.base_dir, args.task_name,
            f'kd_logits_{args.dataset}_{args.teacher_model_type}.npy'
        )
    import numpy as np
    cached_logits = np.load(args.kd_cache_path, mmap_mode='r')  
    print(f"[KD Cache] Loaded from {args.kd_cache_path} shape={cached_logits.shape}")


if args.dataset == 'cifar10':
    testset = CIFARDataset.get_cifar10_test(data_dir)
elif args.dataset == 'cifar100':
    testset = CIFARDataset.get_cifar100_test(data_dir)
elif args.dataset == 'svhn':
    testset = SVHNDataset.get_svhn_test(data_dir)
elif args.dataset == 'cinic10':
    testset = CINIC10Dataset.get_cinic10_test(data_dir)


print(len(testset))

trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=args.batch_size, shuffle=True, num_workers=16)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=512, shuffle=False, num_workers=16)



def build_identity_trainset(args, data_dir):
    
    if args.dataset == 'cifar10':
        base = CIFARDataset.get_cifar10_train(data_dir, identity_transform=True)
    elif args.dataset == 'cifar100':
        base = CIFARDataset.get_cifar100_train(data_dir, identity_transform=True)
    elif args.dataset == 'cinic10':
        base = CINIC10Dataset.get_cinic10_train(data_dir, identity_transform=True)
    elif args.dataset == 'svhn':
        base = SVHNDataset.get_svhn_train(data_dir, transform=torchvision.transforms.ToTensor())
    else:
        raise ValueError(f'Identity transform not implemented for dataset={args.dataset}')
    return base



def build_teacher_cache(args, teacher_model, device, data_dir, num_classes):
    
    assert teacher_model is not None, "Teacher required to build KD cache."
    teacher_model.eval()

    
    id_trainset = build_identity_trainset(args, data_dir)
    id_loader = torch.utils.data.DataLoader(
        id_trainset, batch_size=1024, shuffle=False, num_workers=8, pin_memory=True
    )
    N = len(id_trainset)

    
    task_dir = os.path.join(args.base_dir, args.task_name)
    os.makedirs(task_dir, exist_ok=True)
    cache_path = args.kd_cache_path or os.path.join(
        task_dir, f'kd_logits_{args.dataset}_{args.teacher_model_type}.npy'
    )
    np_dtype = np.float16 if getattr(args, 'kd_cache_dtype', 'float16') == 'float16' else np.float32
    buf = np.empty((N, num_classes), dtype=np_dtype)

    
    idx_ptr = 0
    with torch.no_grad():
        for x, _ in id_loader:
            x = x.to(device, non_blocking=True)
            logits = teacher_model(x).detach().float().cpu().numpy().astype(np_dtype)
            B = logits.shape[0]
            buf[idx_ptr:idx_ptr+B] = logits
            idx_ptr += B

    assert idx_ptr == N
    np.save(cache_path, buf)
    print(f"[KD Cache] Saved to {cache_path} shape={buf.shape} dtype={buf.dtype}")
    return cache_path



if args.distill and getattr(args, 'kd_cache_only', False):
    print(f"[INFO] Running in cache-only mode, building teacher logits cache...")

    if args.dataset in ['cifar10', 'svhn', 'cinic10']:
        num_classes = 10
    elif args.dataset == 'cifar100':
        num_classes = 100
    elif args.dataset == 'tinyimagenet':
        num_classes = 200
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')

    teacher_model = resnet(args.teacher_model_type, num_classes=num_classes, device=device).to(device)
    ckpt = torch.load(args.teacher_ckpt_path, map_location=device)
    teacher_model.load_state_dict(ckpt['model_state_dict'])
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad = False

    data_dir_abs = os.path.join(args.data_dir, args.dataset)
    build_teacher_cache(args, teacher_model, device, data_dir_abs, num_classes)
    import sys; sys.exit(0)





if args.dataset in ['cifar10', 'svhn', 'cinic10']:
    num_classes=10
elif args.dataset == 'cifar100':
    num_classes = 100
elif args.dataset == 'tinyimagenet':
    num_classes = 200
else:
    raise ValueError(f'Unknown dataset: {args.dataset}')




print(f"[INFO] Loading student model: {args.student_model_type}")
student_model = make_model(args.student_model_type, num_classes=num_classes, device=device)
student_model = student_model.to(device)




if args.distill:
    print(f"[INFO] Loading teacher model: {args.teacher_model_type}")
    teacher_model = make_model(args.teacher_model_type, num_classes=num_classes, device=device)
    teacher_model = teacher_model.to(device)
    ckpt = torch.load(args.teacher_ckpt_path, map_location=device)
    teacher_model.load_state_dict(ckpt['model_state_dict'])
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad = False
else:
    teacher_model = None
    
 
        

iterations_per_epoch = len(trainloader)
if args.iterations is None:
    num_of_iterations = iterations_per_epoch * args.epochs
else:
    num_of_iterations = args.iterations


    
criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(student_model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_of_iterations, eta_min=1e-4)

epoch_per_testing = args.iterations_per_testing // iterations_per_epoch

print(f'Total epoch: {num_of_iterations // iterations_per_epoch}')
print(f'Iterations per epoch: {iterations_per_epoch}')
print(f'Total iterations: {num_of_iterations}')
print(f'Epochs per testing: {epoch_per_testing}')

trainer = Trainer()
TD_logger = TrainingDynamicsLogger()


trainer.cached_logits = cached_logits


best_acc = 0
best_epoch = -1

current_epoch = 0
while num_of_iterations > 0:
    iterations_epoch = min(num_of_iterations, iterations_per_epoch)
    trainer.train(
    epoch=current_epoch,
    iterations_epoch=iterations_epoch,
    model=student_model,
    teacher_model=teacher_model,
    train_loader=trainloader,
    optimizer=optimizer,
    criterion=criterion,
    scheduler=scheduler,
    device=device,
    args=args,
    TD_logger=TD_logger,
    log_interval=60,
    printlog=True
    )
    num_of_iterations -= iterations_per_epoch

    if current_epoch % epoch_per_testing == 0 or num_of_iterations == 0:
        test_loss, test_acc = trainer.test(student_model, testloader, criterion, device, log_interval=20,  printlog=True)

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = current_epoch
            state = {
                'model_state_dict': student_model.state_dict(),
                'epoch': best_epoch
            }
            torch.save(state, best_ckpt_path)

    current_epoch += 1
    


test_loss, test_acc = trainer.test(student_model, testloader, criterion, device, log_interval=20,  printlog=True)
if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = current_epoch
            state = {
                'model_state_dict': student_model.state_dict(),
                'epoch': best_epoch
            }
            torch.save(state, best_ckpt_path)
print('==========================')
print(f'Best acc: {best_acc * 100:.2f}')
print(f'Best acc: {best_acc}')
print(f'Best epoch: {best_epoch}')
print(best_acc)

state = {
    'model_state_dict': student_model.state_dict(),
    'epoch': current_epoch - 1
}
torch.save(state, last_ckpt_path)
TD_logger.save_training_dynamics(td_path, data_name=args.dataset)

print(f'Total time consumed: {(datetime.now() - start_time).total_seconds():.2f}')