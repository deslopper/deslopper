"""Batch local Pangram-style predictions from JSONL records containing text."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from tokenizers import Tokenizer
from .soft import Net
from .crf import decode

CLASSES=('Human','AI-assisted','AI')

@torch.inference_mode()
def score(text,tokenizer,model,transition,device):
    if not isinstance(text,str) or not text.strip():
        raise ValueError('text must contain at least one non-whitespace character')
    entry=tokenizer.encode(text);chunks=[entry,*entry.overflowing];representations={}
    for piece in chunks:
        ids=torch.tensor([piece.ids],device=device)
        mask=torch.tensor([piece.attention_mask],device=device)
        if device.type=='cuda':
            with torch.autocast('cuda',dtype=torch.bfloat16):
                values=model(ids,mask)[0].float().cpu().numpy()
        else:
            values=model(ids,mask)[0].float().cpu().numpy()
        for (a,b),value in zip(piece.offsets,values):
            if b>a:representations.setdefault((a,b),[]).append(value)
    if not representations:raise ValueError('tokenizer returned no text offsets')
    keys=sorted(representations);em=np.stack([np.mean(representations[k],axis=0) for k in keys])
    p,v=decode(em,*transition)
    # The tokenizer can omit surrounding whitespace. Assign every character
    # once. A gap between tokens belongs to the preceding token.
    starts=np.array([0]+[s for s,e in keys[1:]],dtype=int)
    ends=np.append(starts[1:],len(text));lengths=ends-starts
    live=lengths>0
    starts,ends,lengths,p,v=starts[live],ends[live],lengths[live],p[live],v[live]
    fractions=np.average(p,weights=lengths,axis=0)
    boundaries=[0,*list(np.flatnonzero(np.diff(v))+1),len(v)]
    spans=[]
    for i,j in zip(boundaries,boundaries[1:]):
        a,b=int(starts[i]),int(ends[j-1])
        spans.append(dict(start_index=a,end_index=b,text=text[a:b],label=CLASSES[v[i]],class_probabilities=np.average(p[i:j],weights=lengths[i:j],axis=0).tolist()))
    verdict='Human' if fractions[0]>=.9 else 'AI' if fractions[2]>=.8 else 'Mixed'
    return dict(predicted_fractions=fractions.tolist(),prediction=verdict,spans=spans,token_count=len(keys),chunk_count=len(chunks))

