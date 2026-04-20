"""
Implementation of CytoSet model 

"""

# import os

# import pickle
# from typing import Dict, Optional, Tuple
# from torch_geometric.typing import WITH_TORCH_CLUSTER

# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn import metrics
# from tqdm import tqdm
# import time

import torch
# from torch.optim.lr_scheduler import ReduceLROnPlateau
# from torch.optim import Adam

from torch import nn
import torch.nn.functional as F

    
class Pool(nn.Module):
    """ the module to perform max, mean or sum pooling operation"""
    def __init__(
        self,
        dim,
        pool_type='mean'
    ):
        super(Pool, self).__init__()
        self.dim = dim
        self.pool_type = pool_type

    def forward(self, x, keepdim=True):
        """
        Args:
            - x (Tensor): input tensor
        Returns:
            - the tensor performed pooling in the given dims
        """
        if self.pool_type == 'mean':
            xm = x.mean(self.dim, keepdim=keepdim)
            indices = None
        elif self.pool_type == 'max':
            xm, indices = x.max(self.dim, keepdim=keepdim)
        elif self.pool_type == 'sum':
            xm = x.sum(self.dim, keepdim=keepdim)
            indices = None
        else:
            raise NotImplementedError(f"pool type: {self.pool} is not supported")
        return xm, indices


class PermEqui2(nn.Module):
    """ Permutation Equivalent Block Module """
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        pool: str = 'mean'
    ):
        super(PermEqui2, self).__init__()
        self.Gamma = nn.Linear(in_dim, out_dim)
        self.Lambda = nn.Linear(in_dim, out_dim, bias=False)
        self.pool_module = Pool(dim=1, pool_type=pool)
        self.pool = pool

    def forward(self, x):
        """
        Args:
            - x (Tensor): input tensor of the block
        Returns:
            Output tensor of this permutation equivalent block
        """
        if self.pool == 'max':
            xm, indices = self.pool_module(x, keepdim=True)
        else:
            xm, indices = self.pool_module(x, keepdim=True)
        xm = self.Lambda(xm)
        x = self.Gamma(x)
        # residual connection
        x = x - xm
        return x


class CytoSetModel(nn.Module):
    def __init__(self, N, num_classes, h_dim=256, nblock=7, pool='max', out_pool='max', **kwargs):
        """ build the model """
        super(CytoSetModel, self).__init__()
        self.in_dim = N
        self.h_dim = h_dim
        self.nblock = nblock
        self.pool = pool
        self.out_pool = out_pool
        self.out_pool_type = out_pool

        # building the model
        layers = []
        dim = self.in_dim
        for _ in range(self.nblock):
            layers.append(PermEqui2(dim, self.h_dim, self.pool))
            layers.append(nn.ELU(inplace=True))
            dim = self.h_dim
        self.enc = nn.Sequential(*layers)

        self.dec = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(self.h_dim, self.h_dim),
            nn.ELU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(self.h_dim, num_classes)
        )
        self.out_pool = Pool(dim=1, pool_type=self.out_pool)


    def forward(self, x):
        x = x.squeeze(0)  # remove batch dimension for encoding, since we will do pooling later
        # print(x.shape)
        # set encoding
        x = self.enc(x)
        embeddings = x.squeeze(0)
        fbi = torch.sum(torch.abs(embeddings), dim=1)
        # pooling
        x, crit_idxs= self.out_pool(x, keepdim=False)
        # feed forward
        logits = self.dec(x) #.view(-1)
        # x = torch.sigmoid(x)
        # print(logits.shape)
        return logits  #, embeddings, fbi.squeeze(), crit_idxs.squeeze(1)
    
    


# device = 'cuda'
# data_path = '/mnt/data/datasets_public/flow/HVTN'
# cells = 1000
# N = 11
# pooling = 'max'
# model = CytoSetModel(N =N).eval().to('cuda')


"""
for trainloader, validloader, testloader, train_indices, valid_indices, test_indices in KfoldCellLoader(data_path, 1000, 200, 'arcsinh', batch_size=20):
    for data in trainloader:
        data = data.to(device)
        #y = data.y.view(-1).item()
        pos = data.pos
        batch = data.batch
        batch = data.batch
        xyz = pos.view(batch[-1]+1, -1, pos.size(1))
        x = xyz.permute(0, 2, 1)
        prob, embeddings, fbi, crit_idxs = model(x, batch)
        break
    break

print(prob)

print(embeddings.shape)
print(fbi.shape)
print(crit_idxs.shape)
"""