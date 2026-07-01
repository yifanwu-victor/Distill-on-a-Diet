import torch
import torchvision
import numpy as np
import pickle

class IndexDataset(torch.utils.data.Dataset):
    """
    The dataset also return index.
    """
    def __init__(self, dataset):
        self.dataset = dataset
        self.index_map = getattr(dataset, 'indices', None)  

    
    

    
    
    
    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, local_i):
        x, y = self.dataset[local_i]         
        global_i = self.index_map[local_i] if self.index_map is not None else local_i
        return (local_i, global_i), (x, y)
    