import torch
import torch.nn as nn
import torch.nn.functional as F
from gan_losses import get_positive_expectation, get_negative_expectation

def local_global_loss_(l_enc, g_enc, adj_tensor, num_proteins, num_ppis, measure,device):
    pos_mask = adj_tensor.to(device) + torch.eye(num_proteins).to(device)
    neg_mask = torch.ones((num_proteins, num_proteins)).to(device) - pos_mask
    res = torch.mm(l_enc, g_enc.t())
    num_edges = num_ppis + num_proteins
    E_pos = get_positive_expectation(res * pos_mask, measure, average=False).sum()
    E_pos = E_pos / num_edges
    E_neg = get_negative_expectation(res * neg_mask, measure, average=False).sum()
    E_neg = E_neg / (num_proteins ** 2 - num_edges)
    return (E_neg - E_pos)