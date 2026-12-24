"""Exact batched likelihood and CPU decoding for a small linear-chain CRF."""
import numpy as np
import torch

def sequence_nll(model,emissions,labels,mask,normalize=False):
    """Negative log likelihood, with padding positions removed from each chain."""
    batch,width,classes=emissions.shape
    device=emissions.device
    positions=torch.arange(width,device=device)
    order=torch.argsort(positions+width*(~mask).long(),dim=1)
    valid=mask.gather(1,order)
    z=emissions.gather(1,order[...,None].expand(-1,-1,classes))
    y=labels.gather(1,order).clamp_min(0)
    lengths=valid.sum(1); live=lengths>0
    if not live.any():return emissions.sum()*0
    z=z[live];y=y[live];valid=valid[live];lengths=lengths[live]
    gold=(z.gather(2,y[...,None]).squeeze(-1)*valid).sum(1)+model.start[y[:,0]]
    gold+=model.end[y.gather(1,(lengths-1)[:,None]).squeeze(1)]
    if width>1:
        gold+=(model.trans[y[:,:-1],y[:,1:]]*valid[:,1:]).sum(1)
    init=model.start+z[:,0]
    if width==1:
        log_partition=torch.logsumexp(init+model.end,1)
    else:
        identity=torch.full_like(model.trans,-1e4).fill_diagonal_(0)
        mat=model.trans[None,None,:,:]+z[:,1:,None,:]
        mat=torch.where(valid[:,1:,None,None],mat,identity)
        while mat.shape[1]>1:
            if mat.shape[1]%2:
                mat=torch.cat([mat,identity[None,None].expand(len(z),1,-1,-1)],dim=1)
            left,right=mat[:,::2],mat[:,1::2]
            mat=torch.logsumexp(left[...,None]+right[:,:,None,:,:],dim=3)
        log_partition=torch.logsumexp(init[:,:,None]+mat[:,0]+model.end[None,None,:],dim=(1,2))
    loss=log_partition-gold
    return (loss/lengths if normalize else loss).mean()

def decode(emissions,start,trans,end):
    """Return token marginals and the most probable joint label sequence."""
    z=np.asarray(emissions,dtype=np.float64)
    n,k=z.shape
    alpha=np.empty_like(z); beta=np.empty_like(z); back=np.empty((n,k),dtype=np.int64)
    alpha[0]=start+z[0]; delta=alpha[0].copy()
    for t in range(1,n):
        alpha[t]=z[t]+np.logaddexp.reduce(alpha[t-1,:,None]+trans,axis=0)
        steps=delta[:,None]+trans
        back[t]=steps.argmax(0);delta=z[t]+steps.max(0)
    beta[-1]=end
    for t in range(n-2,-1,-1):
        beta[t]=np.logaddexp.reduce(trans+z[t+1]+beta[t+1],axis=1)
    logp=alpha+beta
    marginal=np.exp(logp-np.logaddexp.reduce(logp,axis=1,keepdims=True))
    path=np.empty(n,dtype=np.int64);path[-1]=int(np.argmax(delta+end))
    for t in range(n-1,0,-1):path[t-1]=back[t,path[t]]
    return marginal,path
