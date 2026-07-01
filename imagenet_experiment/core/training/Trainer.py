import torch
import torch.nn.functional as F
from datetime import datetime
from torch.cuda.amp import autocast, GradScaler
from ..utils import accuracy
import os
import numpy as np

class Trainer(object):
    """
    Helper class for training.
    """

    def __init__(self):
        
        self.cached_logits = None

    """
    Dataset need to be an index dataset.
    Set remaining_iterations to -1 to ignore this argument.
    """
    def train(self, epoch, iterations_epoch, model, teacher_model, train_loader,
      optimizer, criterion, scheduler, device, args,
      TD_logger=None, log_interval=60, printlog=True):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        remaining = iterations_epoch
        start_time = datetime.now()
        if printlog:
            print('*' * 26)

        
        amp_enabled = bool(getattr(args, 'amp', False))
        scaler = GradScaler(enabled=amp_enabled)

        for batch_idx, ((local_idx, global_idx), (inputs, targets)) in enumerate(train_loader):
            inputs  = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            
            use_cache = (getattr(args, 'kd_use_cache', False) 
                        and (getattr(self, 'cached_logits', None) is not None))

            
            with autocast(enabled=amp_enabled):
                if (teacher_model is not None) or use_cache:
                    
                    student_outputs = model(inputs)

                    
                    loss_cls = criterion(student_outputs, targets)

                    
                    if use_cache:
                        t_np = self.cached_logits[global_idx.cpu().numpy()]  
                        teacher_outputs = torch.from_numpy(t_np).to(
                            device=inputs.device, dtype=student_outputs.dtype
                        )
                    else:
                        with torch.no_grad():
                            teacher_outputs = teacher_model(inputs)

                    
                    
                    if getattr(args, 'std', 0) == 1:
                        
                        
                        
                        if getattr(args, 'class_std_dir', None) is None:
                            raise ValueError(
                                "args.std==1 但没有提供 --class-std-dir 指向包含std.npy的目录"
                            )
            
                        std_path = os.path.join(args.class_std_dir, 'std.npy')
                        class_std = np.load(std_path)  

                        
                        
                        per_sample_scale = class_std[targets.detach().cpu().numpy().astype(int)]
                        per_sample_scale = torch.from_numpy(per_sample_scale).to(
                            device=teacher_outputs.device,
                            dtype=teacher_outputs.dtype
                        ).view(-1, 1)  

                        
                        
                        eps = 1e-12
                        sample_std = teacher_outputs.std(dim=1, keepdim=True)  
                        normed = teacher_outputs / (sample_std + eps)

                        
                        reshaped_teacher_outputs = normed * per_sample_scale
                    else:
                        
                        reshaped_teacher_outputs = teacher_outputs

                    
                    import torch.nn.functional as F
                    T = getattr(args, 'distill_temperature', 4.0)
                    alpha = getattr(args, 'distill_alpha', 0.7)
                    loss_kd = F.kl_div(
                        F.log_softmax(student_outputs / T, dim=1),
                        F.softmax(reshaped_teacher_outputs / T, dim=1),
                        reduction='batchmean'
                    ) * (T * T)

                    loss = (1 - alpha) * loss_cls + alpha * loss_kd
                    outputs = student_outputs
                else:
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)

            
            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            if scheduler:
                scheduler.step()

            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.shape[0]
            correct += predicted.eq(targets).sum().item()

            
            if TD_logger:
                import torch.nn.functional as F
                log_tuple = {
                    'epoch': epoch,
                    'iteration': batch_idx,
                    'idx': global_idx.type(torch.long).clone(),
                    'output': F.log_softmax(outputs, dim=1).detach().cpu().type(torch.half)
                }
                TD_logger.log_tuple(log_tuple)

            
            if printlog and log_interval and batch_idx % log_interval == 0:
                print(f"{batch_idx}/{len(train_loader)}")
                print(f'>> batch_idx [{batch_idx}]: Time consumed: {(datetime.now() - start_time).total_seconds():.2f}')

            if remaining != -1:
                remaining -= 1
                if remaining == 0:
                    if printlog: print("Exit early in epoch training.")
                    break

        if printlog:
            print(f'>> Epoch [{epoch}]: Loss: {train_loss:.2f}')
            print(f'>> Epoch [{epoch}]: Training Accuracy: {correct/total * 100:.2f}')
            print(f'>> Epoch [{epoch}]: Time consumed: {(datetime.now() - start_time).total_seconds():.2f}')

            

        
    def test(self, model, dataloader, criterion, device, log_interval=None,  printlog=False, topk = 1):
        model.eval()
        test_loss = 0
        correct = 0
        total = 0
        start_time = datetime.now()

        if printlog: print('======= Testing... =======')
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(dataloader):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.shape[0]
                batch_acc, batch_correct = accuracy(outputs, targets, topk=topk)
                correct += batch_correct
                

                
                

        if printlog:
            print(f'Loss: {test_loss:.2f}')
            
            print(f'Test Accuracy: {correct/total * 100:.2f}')

        print(f'>> Test time consumed: {(datetime.now() - start_time).total_seconds():.2f}')
        return test_loss, correct / total