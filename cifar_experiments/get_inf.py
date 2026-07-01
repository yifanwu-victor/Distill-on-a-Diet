
import os
import argparse
import pickle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from core.model_generator import wideresnet, preact_resnet, resnet


from core.data import CoresetSelection, IndexDataset, CIFARDataset, SVHNDataset, CINIC10Dataset, ImageNetDataset
from influence import ParamInf

def parse_args():
    p = argparse.ArgumentParser("Compute per-sample influence scores using inverse diag Fisher")
    p.add_argument("--dataset", type=str, required=True, choices=["cifar10", "cifar100", "imagenet"])
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--checkpoint_path", type=str, required=True)
    p.add_argument("--inv_h_path", type=str, required=True)
    p.add_argument("--out_path", type=str, default="./results/inf.npy")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--gpu", type=str, default=None)
    p.add_argument("--mode", type=str, default="self", choices=["self", "valrisk"])
    return p.parse_args()

def make_model(model_type: str, num_classes: int, device):
    
    name = str(model_type).lower()
    if name.startswith('wrn-'):
        return wideresnet(name, num_classes=num_classes, device=device)
    else:
        return resnet(name, num_classes=num_classes, device=device)
    
def setup_device(gpu_str: str | None):
    if gpu_str is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_str
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def build_loader(args):
    
    if args.dataset.lower() == "cifar10":
        trainset = CIFARDataset.get_cifar10_train(
            path=args.data_path, transform=None, identity_transform=True  
        )
        num_classes = 10

    elif args.dataset.lower() == "cifar100":
        trainset = CIFARDataset.get_cifar100_train(
            path=args.data_path, transform=None, identity_transform=True  
        )
        num_classes = 100
    
    elif args.dataset.lower() == "imagenet":
        trainset = ImageNetDataset.get_ImageNet_train(
            os.path.join(args.data_path, 'train'))
        num_classes = 1000

    loader = DataLoader(
        trainset,
        batch_size=args.batch_size,
        shuffle=False,                 
        num_workers=args.num_workers,
        pin_memory=True,
    )
    return trainset, loader, num_classes


def load_model(args, device, num_classes: int):
    
    model = make_model(args.model, num_classes=num_classes, device=device)
    state = torch.load(args.checkpoint_path, map_location="cpu")
    state_dict = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()                                   
    return model

def load_inverse_fisher(inv_h_path: str, device: torch.device):
    
    with open(inv_h_path, "rb") as f:
        inv_h = pickle.load(f)

    for k, v in inv_h.items():
        if isinstance(v, torch.Tensor):
            inv_h[k] = v.to(device=device)
        else:
            inv_h[k] = torch.tensor(v, device=device)
    return inv_h


def main():
    args = parse_args()
    device = setup_device(args.gpu)

    
    trainset, inf_loader, num_classes = build_loader(args)

    
    model = load_model(args, device, num_classes)
    criterion = nn.CrossEntropyLoss()

    
    paramInf = ParamInf(model=model, loss_fn=criterion, device=device)
    inv_h = load_inverse_fisher(args.inv_h_path, device)
    paramInf.set_inverse_fisher(inv_h)  


    
    all_scores = []
    desc = "Influence (valrisk)" if args.mode == "valrisk" else "Influence (self)"
    for images, labels in tqdm(inf_loader, desc=desc, ascii=True):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        scores_b = paramInf.calc_influence(images, labels)     

        scores_b = scores_b.detach().to("cpu").view(-1)
        all_scores.append(scores_b)

    
    all_scores = torch.cat(all_scores, dim=0).numpy()

    
    out_dir = os.path.dirname(args.out_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    np.save(args.out_path, all_scores)
    print(f"[INFLUENCE] Saved influence scores to: {args.out_path}  (shape={all_scores.shape}, mode={args.mode})")

if __name__ == "__main__":
    main()
