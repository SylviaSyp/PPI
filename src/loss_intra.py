import torch
import torch.nn.functional as F

def clip_loss(sv_features, hg_features, temperature=0.1):
    sv_features=sv_features/sv_features.norm(dim=-1,keepdim=True)
    hg_features=hg_features/hg_features.norm(dim=-1,keepdim=True)

    logits = (sv_features @ hg_features.T) / temperature
    targets = torch.arange(len(logits)).to(logits.device)

    hg_loss = F.cross_entropy(logits, targets, reduction='none')
    sv_loss = F.cross_entropy(logits.T, targets.T, reduction='none')
    loss = (sv_loss + hg_loss) / 2.0
    return loss.mean()
