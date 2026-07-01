




import os
import torch
import argparse
import random
import torchvision
import numpy as np
from itertools import cycle
from time import sleep
from tqdm import tqdm
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torch.nn.modules.batchnorm import _BatchNorm

from core.model_generator import wideresnet, preact_resnet, resnet
from core.data import CoresetSelection, IndexDataset, CIFARDataset, SVHNDataset, CINIC10Dataset, ImageNetDataset
from torchvision import models

parser = argparse.ArgumentParser()


parser.add_argument('--model', type=str, default='resnet18')
parser.add_argument('--path_checkpoint', type=str, default=None)


parser.add_argument('--dataset', type=str, default='cifar10')
parser.add_argument('--data_path', type=str, default='./data')
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--num_classes', type=int, default=10)


parser.add_argument('--rho', type=float, default=0.05)
parser.add_argument('--sigma', type=float, default=1)
parser.add_argument('--lmbda', type=float, default=0.95)


parser.add_argument('--total_steps', type=int, default=1000)
parser.add_argument('--learning_rate', type=float, default=0.01)

parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--weight_decay', type=float, default=5e-4)

parser.add_argument('--scheduler', type=str, default='cosine')

parser.add_argument('--T_max', type=int, default=1000)
parser.add_argument('--eta_min', type=float, default=0.001)

parser.add_argument('--milestones', type=int, nargs='+')
parser.add_argument('--gamma', type=float, default=0.1)


parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--gpu', action='extend', nargs='+', type=str, required=True)
parser.add_argument('--log_freq', type=int, default=100)
parser.add_argument('--split', type=str, default='train', choices=['train','test'])


args = parser.parse_args()


random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)



os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(args.gpu)
if torch.cuda.is_available():
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda:0')
else:
    device = torch.device('cpu')


def disable_running_stats(model):
    def _disable(module):
        if isinstance(module, _BatchNorm):
            module.backup_momentum = module.momentum
            module.momentum = 0

    model.apply(_disable)

def enable_running_stats(model):
    def _enable(module):
        if isinstance(module, _BatchNorm) and hasattr(module, "backup_momentum"):
            module.momentum = module.backup_momentum

    model.apply(_enable)

def _cosine_annealing(step, total_steps, lr_max, lr_min):
    return lr_min + (lr_max -
                     lr_min) * 0.5 * (1 + np.cos(step / total_steps * np.pi))

def get_cosine_annealing_scheduler(optimizer, epochs, steps_per_epoch, base_lr):
    lr_min = 0.0
    total_steps = epochs * steps_per_epoch

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _cosine_annealing(
            step,
            total_steps,
            1,  
            lr_min / base_lr))

    return scheduler

class FriendlySAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, sigma=1, lmbda=0.95, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(FriendlySAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)
        self.sigma = sigma
        self.lmbda = lmbda
        print ('FriendlySAM sigma:', self.sigma, 'lambda:', self.lmbda)

    @torch.no_grad()
    def first_step(self, zero_grad=False):

        for group in self.param_groups:
            for p in group["params"]:      
                if p.grad is None: continue       
                grad = p.grad.clone()
                if not "momentum" in self.state[p]:
                    self.state[p]["momentum"] = grad
                else:
                    p.grad -= self.state[p]["momentum"] * self.sigma
                    self.state[p]["momentum"] = self.state[p]["momentum"] * self.lmbda + grad * (1 - self.lmbda)
            
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)

            for p in group["params"]:
                if p.grad is None: continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)  

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]  

        self.base_optimizer.step()  

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "Sharpness Aware Minimization requires closure, but it was not provided"
        closure = torch.enable_grad()(closure)  

        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device  
        norm = torch.norm(
                    torch.stack([
                        ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                        for group in self.param_groups for p in group["params"]
                        if p.grad is not None
                    ]),
                    p=2
               )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups

def main():
    
    sp = args.split.lower()
    ds = args.dataset.lower()
    if ds == 'cifar10':
        if sp == 'train':
            trainset = CIFARDataset.get_cifar10_train(
                path=args.data_path, transform=None, identity_transform=False  
            )
        else:  
            trainset = CIFARDataset.get_cifar10_test(
                path=args.data_path  
            )
        num_classes = 10

    elif ds == 'cifar100':
        if sp == 'train':
            trainset = CIFARDataset.get_cifar100_train(
                path=args.data_path, transform=None, identity_transform=False
            )
        else:  
            trainset = CIFARDataset.get_cifar100_test(
                path=args.data_path
            )
        num_classes = 100

    elif ds == 'imagenet':
        if sp == 'train':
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

    
    args.num_classes = num_classes
    
    
    

    if args.model == 'resnet18':
        print('Using resnet18.')
        model = torchvision.models.resnet18(pretrained=False, progress=True)

    elif args.model == 'resnet34':
        print('Using resnet34.')
        model = torchvision.models.resnet34(pretrained=False, progress=True)

    elif args.model == 'resnet50':
        print('Using resnet50.')
        model = torchvision.models.resnet50(pretrained=False, progress=True)

    elif args.model == 'resnet101':
        print('Using resnet101.')
        model = torchvision.models.resnet101(pretrained=False)

    elif args.model == 'wrn':
        print('Using resnetwrn.')
        model = torchvision.models.wide_resnet50_2(pretrained=False)

    elif args.model == 'vit':
        print('Using vit.')
        model = torchvision.models.vit_b_16(pretrained=False)
    else:
        raise ValueError(f'Unsupported teacher model: {args.teacher_model_type}')

    state = torch.load(args.path_checkpoint, map_location="cpu")
    state_dict = state["model_state_dict"]
    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict, strict=False)
    model = model.to(device)



    
    tune_dataloader = DataLoader(trainset,
                             batch_size=args.batch_size,
                             shuffle=True,          
                             num_workers=4,
                             pin_memory=True)
    
    
    loss_func = torch.nn.CrossEntropyLoss()

    
    base_optimizer = torch.optim.SGD
    optimizer = FriendlySAM(model.parameters(), base_optimizer, rho=args.rho, sigma=args.sigma, lmbda=args.lmbda, adaptive=0,
                            lr=args.learning_rate, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=False)
    
    scheduler = get_cosine_annealing_scheduler(optimizer, args.total_steps, 1, args.learning_rate)

    with tqdm(total=args.total_steps, ascii=True, leave=True) as pbar:
        loader_tune_iter = cycle(tune_dataloader)

        for step in range(args.total_steps):

            x, y = next(loader_tune_iter)
            x = x.to(device)
            y = y.to(device)

            target = y
            input_var = x
            target_var = target

            model.train()
            
            model.zero_grad()
            optimizer.zero_grad()

            enable_running_stats(model)

            
            predictions = model(input_var)
            loss = loss_func(predictions, y)
            loss.mean().backward()
            optimizer.first_step(zero_grad=True)

            
            disable_running_stats(model)
            output_adv = model(input_var)
            loss_adv = loss_func(output_adv, target_var)
            loss_adv.mean().backward()
            optimizer.second_step(zero_grad=True)

            scheduler.step()
            
            pbar.set_description_str(f"Step: {step + 1}, Lr:{scheduler.get_last_lr()[0]:.8f}, Loss: {loss.item():.4f}")
            pbar.update(1)
            
            with torch.no_grad():
                preds = torch.argmax(predictions, dim=1)
                acc = (preds == y).float().mean().item()
                print(f"[Step {step+1}] Accuracy: {acc*100:.2f}%")
        
        assert args.path_checkpoint is not None and len(args.path_checkpoint) > 0, "path_checkpoint must be provided"
        save_dir = os.path.dirname(os.path.abspath(args.path_checkpoint))
        os.makedirs(save_dir, exist_ok=True)

        final_model_path = os.path.join(save_dir, 'final_model.pth')
        torch.save({'model_state_dict': model.state_dict()}, final_model_path)
        print(f"Training finished. Model saved to {final_model_path}")
        

if __name__ == '__main__':
    main()