
import os
import argparse
import pickle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from core.model_generator import wideresnet, preact_resnet, resnet


from core.data import CoresetSelection, IndexDataset, CIFARDataset, SVHNDataset, CINIC10Dataset, ImageNetDataset          
from influence import ParamInf                

def parse_args():
    p = argparse.ArgumentParser("Accumulate diagonal Fisher and save inverse (diag) Fisher")
    p.add_argument("--dataset", type=str, required=True, choices=["cifar10", "cifar100", "imagenet"])
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--checkpoint_path", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--gpu", type=str, default=None)
    p.add_argument("--inv_out_path", type=str, default="./results/inv_H.pkl")
    p.add_argument("--split", type=str, default="train", choices=["train", "test"])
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
        if args.split == "train":
            trainset = CIFARDataset.get_cifar10_train(
                path=args.data_path, transform=None, identity_transform=True 
            )
        else:
            trainset = CIFARDataset.get_cifar10_test(
                path=args.data_path
            )
        num_classes = 10

    elif args.dataset.lower() == "cifar100":
        if args.split == "train":
            trainset = CIFARDataset.get_cifar100_train(
                path=args.data_path, transform=None, identity_transform=True  
            )
        else:
            trainset = CIFARDataset.get_cifar100_test(
                path=args.data_path
            )
        num_classes = 100

    elif args.dataset.lower() == "imagenet":
        if args.split == "train":
            trainset = ImageNetDataset.get_ImageNet_train(
                 os.path.join(args.data_path, 'train')
            )
        else:
            trainset = ImageNetDataset.get_ImageNet_test(
                 os.path.join(args.data_path, 'val')
            )
        num_classes = 1000

    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")
    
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

def main():
    args = parse_args()
    device = setup_device(args.gpu)

    
    trainset, train_loader, num_classes = build_loader(args)

    
    model = load_model(args, device, num_classes)
    criterion = nn.CrossEntropyLoss()

    
    paramInf = ParamInf(model=model, loss_fn=criterion, device=device)

    total_samples = len(trainset)
    pbar = tqdm(train_loader, desc="Accumulating diagonal Fisher", ascii=True)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        paramInf.sigma_fisher(images, labels, total_samples)

    
    inv_H = paramInf.finalize_inverse_fisher()

    
    out_dir = os.path.dirname(args.inv_out_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    with open(args.inv_out_path, "wb") as f:
        pickle.dump(inv_H, f)

    print(f"[FISHER] Saved inverse diagonal Fisher to: {args.inv_out_path}")

if __name__ == "__main__":
    main()
