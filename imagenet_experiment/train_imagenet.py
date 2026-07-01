import torch
import torchvision
from torchvision import datasets, transforms
import torch.nn as nn
import torch.optim as optim
import os, sys
import argparse
import pickle
import random
import numpy as np
from torch.cuda.amp import autocast, GradScaler
from datetime import datetime

from torchvision import models

from core.model_generator import wideresnet, preact_resnet, resnet
from core.training import Trainer, TrainingDynamicsLogger
from core.data import CoresetSelection, IndexDataset, CIFARDataset, ImageNetDataset
from core.utils import print_training_info, StdRedirect

    
model_names = ['resnet18', 'wrn-34-10', 'preact_resnet18']

parser = argparse.ArgumentParser(description='PyTorch ImageNet Training')


parser.add_argument('--epochs', type=int, metavar='N',
                    help='The number of epochs to train a model.')
parser.add_argument('--iterations', type=int, metavar='N',
                    help='The number of iteration to train a model; conflict with --epoch.')
parser.add_argument('--batch-size', type=int, default=256, metavar='N',
                    help='input batch size for training (default: 256)')
parser.add_argument('--lr', type=float, default=0.1)
parser.add_argument('--network', type=str, default='resnet18', choices=['resnet18', 'resnet50', 'resnet34','resnet101','wrn','vit'])
parser.add_argument('--scheduler', type=str, default='default', choices=['default', 'short', 'cosine', 'short-400k'])

parser.add_argument('--ignore-td', action='store_true', default=False)

parser.add_argument('--seed', type=int, default=0,
                    help='Random seed for reproducibility (default: 0)')

parser.add_argument('--iterations-per-testing', type=int, default=800, metavar='N',
                    help='The number of iterations for testing model')


parser.add_argument('--data-dir', type=str, default=None,
                    help='The dir path of the data.')
parser.add_argument('--base-dir', type=str, default=None,
                    help='The base dir of this project.')
parser.add_argument('--task-name', type=str, default='tmp',
                    help='The name of the training task.')


parser.add_argument('--coreset', action='store_true', default=False)
parser.add_argument('--coreset-mode', type=str, choices=['coreset', 'stratified', 'random', 'window_selection', 'beta', 'pregenerated'])

parser.add_argument('--data-score-path', type=str)
parser.add_argument('--coreset-key', type=str)
parser.add_argument('--data-score-descending', type=int, default=0,
                    help='Set 1 to use larger score data first.')
parser.add_argument('--class-balanced', type=int, default=0,
                    help='Set 1 to use the same class ratio as to the whole dataset.')
parser.add_argument('--coreset-ratio', type=float)


parser.add_argument('--stratas', type=int, default=50,
                    help='Number of strata for stratified sampling')
parser.add_argument('--exclude-lowest-ratio', type=float, default=0.0,
                    help='Exclude lowest ratio of samples before stratified sampling')


parser.add_argument('--start-ratio', type=float, default=0.1,
                    help='Start ratio for window selection')
parser.add_argument('--end-ratio', type=float, default=0.2,
                    help='End ratio for window selection')


parser.add_argument('--beta-alpha', type=float, default=0.1,
                    help='Alpha parameter for beta distribution')
parser.add_argument('--beta-beta', type=float, default=0.2,
                    help='Beta parameter for beta distribution')
parser.add_argument('--beta-temperature', type=float, default=1.0,
                    help='Temperature for beta distribution softmax')


parser.add_argument('--mis-key', type=str)
parser.add_argument('--mis-data-score-descending', type=int, default=0,
                    help='Set 1 to use larger score data first.')
parser.add_argument('--mis-ratio', type=float)


parser.add_argument('--reversed-ratio', type=float,
                    help="Ratio for the coreset, not the whole dataset.")

parser.add_argument('--strata', type=int, default=50)


parser.add_argument('--gpuid', type=str, default='0',
                    help='The ID of GPU.')
parser.add_argument('--local_rank', type=str)

parser.add_argument('--test-last-only', action='store_true', default=False,
                    help='Only run evaluation once after training finishes')

parser.add_argument('--amp', action='store_true', default=True,
                    help='Use automatic mixed precision training')
parser.add_argument('--resume', type=str, default=None,
                    help='Path to a checkpoint to resume training from')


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
parser.add_argument(
    '--std', type=int, default=0,
    help='1 = use logit reshaping KD (teacher logits std-normalization), 0 = vanilla KD'
)
parser.add_argument(
    '--class-std-dir', type=str, default=None,
    help='directory that contains per-class std.npy
)


parser.add_argument('--kd-cache-path', type=str, default=None,
                    help='Path to cached teacher logits (.npy)')
parser.add_argument('--kd-cache-dtype', type=str, default='float16',
                    choices=['float16', 'float32'])
parser.add_argument('--kd-cache-only', action='store_true', default=False,
                    help='Only build teacher logits cache (no training) and exit')
parser.add_argument('--kd-use-cache', action='store_true', default=False,
                    help='Use cached teacher logits for distillation')




def _softmax_stable_np(logits, temperature=1.0):
    
    z = logits / max(temperature, 1e-12)
    z = z - np.max(z)
    p = np.exp(z)
    s = np.sum(p)
    return p / max(s, 1e-12)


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

        print(f"[Stratified] Excluded lowest {exclude_lowest_ratio*100:.1f}% scores -> retained {len(data)} samples.")

    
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
    print(f"[Stratified] Strata distribution: {strata_num}")

    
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

    print(f"[Stratified] Selected {len(selected_indices)} samples from {stratas} strata")
    return np.array(selected_indices)


def window_selection_sampling(data, start_ratio, end_ratio):
    
    total = len(data)
    sorted_idx = np.argsort(data)  
    start = int(total * start_ratio)
    end = int(total * end_ratio)
    
    selected_indices = sorted_idx[start:end]
    print(f"[Window Selection] Selected samples from {start_ratio*100:.1f}% to {end_ratio*100:.1f}% "
          f"quantile: {len(selected_indices)} samples")
    return selected_indices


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

    print(f"[Beta Sampling] alpha={alpha}, beta={beta_param}, temperature={temperature}, "
          f"selected {len(selected_indices)} samples")
    return selected_indices




def setup_gpu(gpuid):
    
    if not torch.cuda.is_available():
        print("WARNING: CUDA is not available. Using CPU.")
        return torch.device('cpu')
    
    num_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {num_gpus}")
    
    try:
        gpu_ids = [int(id.strip()) for id in str(gpuid).split(',')]
    except:
        print(f"Invalid GPU ID format: {gpuid}. Using GPU 0.")
        gpu_ids = [0]
    
    valid_gpu_ids = [id for id in gpu_ids if 0 <= id < num_gpus]
    
    if not valid_gpu_ids:
        print(f"WARNING: Requested GPU IDs {gpu_ids} are not available.")
        print(f"Available GPU IDs: 0 to {num_gpus - 1}")
        print("Using GPU 0 as fallback.")
        valid_gpu_ids = [0]
    
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ','.join(map(str, valid_gpu_ids))
    
    print(f"Using GPU(s): {valid_gpu_ids}")
    print(f"CUDA_VISIBLE_DEVICES set to: {os.environ['CUDA_VISIBLE_DEVICES']}")
    
    return torch.device('cuda')

args = parser.parse_args()
start_time = datetime.now()
device = setup_gpu(args.gpuid)

def set_seed(seed=42):
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f'Random seed set to {seed}')

set_seed(args.seed)

assert args.epochs is None or args.iterations is None, "Both epochs and iterations are used!"


task_dir = os.path.join(args.base_dir, args.task_name)
os.makedirs(task_dir, exist_ok=True)
td_dir = os.path.join(task_dir, 'training-dynamics')
os.makedirs(td_dir, exist_ok=True)

last_ckpt_path = os.path.join(task_dir, f'ckpt-last.pt')
best_ckpt_path = os.path.join(task_dir, f'ckpt-best.pt')
log_path = os.path.join(task_dir, f'log-train-{args.task_name}.log')


class Tee(object):
    def __init__(self, filepath, mode='a'):
        import sys as _sys
        self.file = open(filepath, mode, buffering=1)
        self.stdout = _sys.__stdout__
    def write(self, x):
        self.stdout.write(x)
        self.file.write(x)
    def flush(self):
        self.stdout.flush()
        self.file.flush()

sys.stdout = Tee(log_path, 'a')

print_training_info(args, all=True)
print(f'Last ckpt path: {last_ckpt_path}')
print(f'Training log path: {td_dir}')


def build_identity_trainset(data_dir):
   
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    return datasets.ImageFolder(data_dir, transform=transform)


data_dir = args.data_dir
trainset = ImageNetDataset.get_ImageNet_train(os.path.join(data_dir, 'train'))


coreset_key = args.coreset_key
coreset_ratio = args.coreset_ratio
coreset_descending = (args.data_score_descending == 1)
total_num = len(trainset)

if args.coreset:
    print(f"\n{'='*80}")
    print(f"Coreset Selection Mode: {args.coreset_mode}")
    print(f"{'='*80}")
    
    if args.coreset_mode == 'random':
        coreset_index = CoresetSelection.random_selection(
            total_num=len(trainset), 
            num=int(args.coreset_ratio * len(trainset))
        )
        print(f"[Random] Selected {len(coreset_index)} samples randomly")
        
    else:
        
        if args.data_score_path.endswith('.npy'):
            
            influence_scores = np.load(args.data_score_path)
            print(f"[Info] Loaded scores from .npy file: {args.data_score_path}")
            print(f"[Info] Score shape: {influence_scores.shape}, "
                  f"min={influence_scores.min():.4f}, max={influence_scores.max():.4f}, "
                  f"mean={influence_scores.mean():.4f}")
            
            
            
            if args.coreset_mode == 'coreset':
                
                data_score = {args.coreset_key: influence_scores}
                
                if args.class_balanced == 1:
                    print("[Warning] class_balanced requires targets, loading from trainset...")
                    targets = []
                    for i in range(len(trainset)):
                        _, label = trainset[i]
                        targets.append(label)
                    data_score['targets'] = torch.tensor(targets)
        
        elif args.data_score_path.endswith(('.pickle', '.pkl', '.pt')):
            
            with open(args.data_score_path, 'rb') as f:
                data_score = pickle.load(f)
            
            if args.coreset_key not in data_score:
                raise ValueError(f"Score key '{args.coreset_key}' not found in data_score. "
                               f"Available keys: {list(data_score.keys())}")
            
            influence_scores = data_score[args.coreset_key]
            if isinstance(influence_scores, torch.Tensor):
                influence_scores = influence_scores.cpu().numpy()
            
            print(f"[Info] Loaded '{args.coreset_key}' scores from pickle file: {args.data_score_path}")
            print(f"[Info] Score shape: {influence_scores.shape}, "
                  f"min={influence_scores.min():.4f}, max={influence_scores.max():.4f}, "
                  f"mean={influence_scores.mean():.4f}")
        
        else:
            raise ValueError(f"Unsupported file format: {args.data_score_path}. "
                           f"Please use .npy, .pickle, .pkl, or .pt")

        
        if args.coreset_mode == 'coreset':
            
            if args.data_score_path.endswith('.npy'):
                
                coreset_index = CoresetSelection.score_monotonic_selection(
                    data_score=data_score, 
                    key=args.coreset_key, 
                    ratio=args.coreset_ratio, 
                    descending=(args.data_score_descending == 1), 
                    class_balanced=(args.class_balanced == 1)
                )
            else:
                
                coreset_index = CoresetSelection.score_monotonic_selection(
                    data_score=data_score, 
                    key=args.coreset_key, 
                    ratio=args.coreset_ratio, 
                    descending=(args.data_score_descending == 1), 
                    class_balanced=(args.class_balanced == 1)
                )
            print(f"[Monotonic] Selected {len(coreset_index)} samples")

        elif args.coreset_mode == 'stratified':
            
            coreset_index = stratified_sampling_numpy(
                data=influence_scores,
                keep_ratio=args.coreset_ratio,
                stratas=args.stratas,
                exclude_lowest_ratio=args.exclude_lowest_ratio
            )

        elif args.coreset_mode == 'window_selection':
            
            coreset_index = window_selection_sampling(
                data=influence_scores,
                start_ratio=args.start_ratio,
                end_ratio=args.end_ratio
            )

        elif args.coreset_mode == 'beta':
            
            coreset_index = beta_distribution_sampling(
                data=influence_scores,
                alpha=args.beta_alpha,
                beta_param=args.beta_beta,
                keep_ratio=args.coreset_ratio,
                temperature=args.beta_temperature,
                seed=args.seed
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
            
        else:
            raise ValueError(f"Unknown coreset mode: {args.coreset_mode}")

    trainset = torch.utils.data.Subset(trainset, coreset_index)
    print(f"[Final] Training set size after coreset selection: {len(trainset)}")
    print(f"{'='*80}\n")

trainset = IndexDataset(trainset)
print(f"Training set size (with index wrapper): {len(trainset)}")

testset = ImageNetDataset.get_ImageNet_test(os.path.join(data_dir, 'val'))
print(f"Test set size: {len(testset)}")

trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=24)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=args.batch_size * 2, shuffle=False, pin_memory=True, num_workers=24)

iterations_per_epoch = len(trainloader)
print(f"Iterations per epoch: {iterations_per_epoch}")


def build_teacher_cache(args, teacher_model, device, data_dir, num_classes=1000):
    
    assert teacher_model is not None, "Teacher required to build KD cache."
    teacher_model.eval()

    
    id_trainset = build_identity_trainset(data_dir)
    id_loader = torch.utils.data.DataLoader(
        id_trainset, batch_size=256, shuffle=False, 
        num_workers=24, pin_memory=True
    )
    N = len(id_trainset)

    
    task_dir = os.path.join(args.base_dir, args.task_name)
    os.makedirs(task_dir, exist_ok=True)
    cache_path = args.kd_cache_path or os.path.join(
        task_dir, f'kd_logits_imagenet_{args.teacher_model_type}.npy'
    )
    np_dtype = np.float16 if args.kd_cache_dtype == 'float16' else np.float32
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


if args.student_model_type == 'resnet34':
    print('Using resnet34.')
    model = torchvision.models.resnet34(pretrained=False, progress=True)
elif args.student_model_type == 'resnet50':
    print('Using resnet50.')
    model = torchvision.models.resnet50(pretrained=False, progress=True)
elif args.student_model_type == 'resnet101':
        print('Using resnet101.')
        model = torchvision.models.resnet101(pretrained=False)
elif args.student_model_type == 'wrn':
        print('Using resnetwrn.')
        model = torchvision.models.wide_resnet50_2(pretrained=False)
elif args.student_model_type == 'vit':
        print('Using vit.')
        model = torchvision.models.vit_b_16(pretrained=False)
else:
        raise ValueError(f'Unsupported teacher model: {args.teacher_model_type}')


model = torch.nn.parallel.DataParallel(model).cuda()



teacher_model = None
cached_logits = None

if args.distill:
    print(f"[INFO] Loading teacher model: {args.teacher_model_type}")
    if args.teacher_model_type == 'resnet34':
        teacher_model = torchvision.models.resnet34(pretrained=False)
    elif args.teacher_model_type == 'resnet50':
        teacher_model = torchvision.models.resnet50(pretrained=False)
    elif args.teacher_model_type == 'resnet101':
        print('Using resnet101.')
        teacher_model = torchvision.models.resnet101(pretrained=False)
    elif args.teacher_model_type == 'wrn':
        print('Using resnetwrn.')
        teacher_model = torchvision.models.wide_resnet50_2(pretrained=False)
    elif args.teacher_model_type == 'vit':
            print('Using vit.')
            teacher_model = torchvision.models.vit_b_16(pretrained=False)
    else:
            raise ValueError(f'Unsupported teacher model: {args.teacher_model_type}')
    
    teacher_model = torch.nn.parallel.DataParallel(teacher_model).cuda()
    
    
    checkpoint = torch.load(args.teacher_ckpt_path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)

    
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('model.'):
            k = k[len('model.'):]
        elif k.startswith('module.'):
            k = k[len('module.'):]
        elif k.startswith('teacher.'):
            k = k[len('teacher.'):]
        new_state_dict[k] = v

    
    try:
        teacher_model.load_state_dict(new_state_dict, strict=True)
    except RuntimeError:
        
        filtered_dict = {k: v for k, v in new_state_dict.items() if not k.startswith('fc.')}
        teacher_model.load_state_dict(filtered_dict, strict=False)
        print("[Teacher] Warning: fc head shape mismatch, skipped loading fc layer.")

    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad = False
    
    
    if args.kd_cache_only:
        print(f"[INFO] Running in cache-only mode, building teacher logits cache...")
        build_teacher_cache(args, teacher_model, device, 
                          os.path.join(data_dir, 'train'), num_classes=1000)
        sys.exit(0)
    
    
    if args.kd_use_cache:
        if args.kd_cache_path is None:
            args.kd_cache_path = os.path.join(
                args.base_dir, args.task_name,
                f'kd_logits_imagenet_{args.teacher_model_type}.npy'
            )
        cached_logits = np.load(args.kd_cache_path, mmap_mode='r')
        print(f"[KD Cache] Loaded from {args.kd_cache_path} shape={cached_logits.shape}")


if args.iterations is None:
    num_of_iterations = iterations_per_epoch * args.epochs
else:
    num_of_iterations = args.iterations

epoch_per_testing = 5  

print(f'Total epoch: {num_of_iterations // iterations_per_epoch}')
print(f'Iterations per epoch: {iterations_per_epoch}')
print(f'Total iterations: {num_of_iterations}')
print(f'Epochs per testing: {epoch_per_testing}')

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)

print(f'Using scheduler: {args.scheduler}!')
if args.scheduler == 'default':
    scheduler_epoch = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30,60,90,100], gamma=0.1)
    scheduler_iteration = None
elif args.scheduler == 'short':
    scheduler_epoch = None
    scheduler_iteration = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[80000, 160000, 240000, 270000], gamma=0.1)
elif args.scheduler == 'short-400k':
    scheduler_epoch = None
    scheduler_iteration = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100000, 200000, 300000, 350000], gamma=0.1)
elif args.scheduler == 'cosine':
    scheduler_epoch = None
    scheduler_iteration = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_of_iterations, eta_min=1e-4)

trainer = Trainer()

if args.distill and args.kd_use_cache:
    trainer.cached_logits = cached_logits
    print(f"[INFO] Cached logits attached to trainer: shape={cached_logits.shape}")
else:
    trainer.cached_logits = None


best_acc = 0.0
best_epoch = -1
current_epoch = 0


if args.resume is not None and os.path.isfile(args.resume):
    print(f'=' * 80)
    print(f'Resuming from checkpoint: {args.resume}')
    ckpt = torch.load(args.resume, map_location=device)
    
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    print('✓ Model state loaded')
    
    if 'optimizer_state_dict' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        print('✓ Optimizer state loaded')
    else:
        print('⚠ Optimizer state not found, starting with fresh optimizer')
    
    if 'scheduler_epoch_state' in ckpt and ckpt['scheduler_epoch_state'] is not None and scheduler_epoch is not None:
        scheduler_epoch.load_state_dict(ckpt['scheduler_epoch_state'])
        print('✓ Epoch scheduler state loaded')
    if 'scheduler_iter_state' in ckpt and ckpt['scheduler_iter_state'] is not None and scheduler_iteration is not None:
        scheduler_iteration.load_state_dict(ckpt['scheduler_iter_state'])
        print('✓ Iteration scheduler state loaded')
    
    if 'epoch' in ckpt:
        current_epoch = ckpt['epoch'] + 1
        print(f'✓ Resuming from epoch {current_epoch}')
    else:
        print('⚠ Epoch info not found, assuming epoch 0')
    
    if 'best_acc' in ckpt:
        best_acc = ckpt['best_acc']
        print(f'✓ Best accuracy so far: {best_acc:.4f}')
    else:
        print('⚠ best_acc not found in checkpoint, will reset to 0.0')
        print('  (Model will be re-evaluated in next test to determine best_acc)')
    
    if 'best_epoch' in ckpt:
        best_epoch = ckpt['best_epoch']
        print(f'✓ Best epoch: {best_epoch}')
    else:
        print('⚠ best_epoch not found in checkpoint, will reset to -1')
    
    completed_iterations = current_epoch * iterations_per_epoch
    num_of_iterations = max(0, num_of_iterations - completed_iterations)
    print(f'✓ Remaining iterations: {num_of_iterations}')
    print('=' * 80)


while num_of_iterations > 0:
    if args.ignore_td:
        TD_logger = None
        print('Ignore training dynamics info.')
    else:
        TD_logger = TrainingDynamicsLogger()
    
    iterations_epoch = min(num_of_iterations, iterations_per_epoch)
    scheduler = scheduler_iteration if scheduler_iteration is not None else scheduler_epoch
    
    trainer.train(
        current_epoch,
        -1,
        model=model,
        train_loader=trainloader,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        device=device,
        args=args,
        teacher_model=teacher_model,
        TD_logger=TD_logger,
        log_interval=1000,
        printlog=True,
    )
    num_of_iterations -= iterations_per_epoch

    
    if (not args.test_last_only) and (current_epoch % epoch_per_testing == 0):
        print(f'\n--- Testing at epoch {current_epoch} ---')
        test_loss, test_acc = trainer.test(model, testloader, criterion, device, log_interval=200, printlog=True, topk=5)
        test_loss, test_acc = trainer.test(model, testloader, criterion, device, log_interval=200, printlog=True, topk=1)
        
        if test_acc > best_acc:
            print(f'🎯 New best accuracy! {best_acc:.4f} -> {test_acc:.4f}')
            best_acc = test_acc
            best_epoch = current_epoch
            state = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': current_epoch,
                'best_acc': best_acc,
                'best_epoch': best_epoch,
                'scheduler_epoch_state': scheduler_epoch.state_dict() if scheduler_epoch else None,
                'scheduler_iter_state': scheduler_iteration.state_dict() if scheduler_iteration else None,
            }
            torch.save(state, best_ckpt_path)
            print(f'✓ Best checkpoint saved to {best_ckpt_path}')
    
    current_epoch += 1

    
    state = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': current_epoch - 1,  
        'best_acc': best_acc,
        'best_epoch': best_epoch,
        'scheduler_epoch_state': scheduler_epoch.state_dict() if scheduler_epoch else None,
        'scheduler_iter_state': scheduler_iteration.state_dict() if scheduler_iteration else None,
    }
    torch.save(state, os.path.join(task_dir, 'ckpt-latest.pt'))

    if scheduler_epoch:
        scheduler_epoch.step()
        print(f'Current learning rate: {scheduler_epoch.get_last_lr()}.')
    else:
        print(f'Current learning rate: {scheduler_iteration.get_last_lr()}.')

    if not args.ignore_td:
        td_path = os.path.join(td_dir, f'td-{args.task_name}-epoch-{current_epoch}.pickle')
        print(f'Saving training dynamics at {td_path}')
        TD_logger.save_training_dynamics(td_path, data_name='imagenet')


print('\n' + '=' * 80)
print('Final evaluation on last checkpoint')
test_loss, test_acc = trainer.test(model, testloader, criterion, device, log_interval=200, printlog=True, topk=5)
test_loss, test_acc = trainer.test(model, testloader, criterion, device, log_interval=200, printlog=True, topk=1)

if getattr(args, 'test_last_only', False):
    print('Syncing BEST to the last evaluation (test_last_only enabled).')
    best_acc = test_acc
    best_epoch = current_epoch - 1
    state = {
        'model_state_dict': model.state_dict(),
        'epoch': best_epoch
    }
    torch.save(state, best_ckpt_path)

print('=' * 80)
print('Training completed!')
print(f'Total time consumed: {(datetime.now() - start_time).total_seconds():.2f} seconds')
print(f'Best accuracy: {best_acc * 100:.2f}% (epoch {best_epoch})')
print(f'Final accuracy: {test_acc:.4f}')
print('=' * 80)


state = {
    'model_state_dict': model.state_dict(),
    'epoch': current_epoch - 1
}
torch.save(state, last_ckpt_path)
print(f'Last checkpoint saved to {last_ckpt_path}')