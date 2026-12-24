#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import numpy as np,torch
from transformers import AutoModel,AutoTokenizer
C=['Human','AI-assisted','AI']
class Net(torch.nn.Module):
 def __init__(self,path):
  super().__init__();self.encoder=AutoModel.from_pretrained(path,local_files_only=True).float();h=self.encoder.config.hidden_size;self.emit=torch.nn.Linear(h,3);self.start=torch.nn.Parameter(torch.zeros(3));self.end=torch.nn.Parameter(torch.zeros(3));self.trans=torch.nn.Parameter(torch.zeros(3,3))
 def forward(self,i,m):return self.emit(self.encoder(input_ids=i,attention_mask=m).last_hidden_state.float())
 def marginals(self,z):
  a=[self.start+z[0]]
  for k in range(1,len(z)):a.append(torch.logsumexp(a[-1][:,None]+self.trans,0)+z[k])
  logz=torch.logsumexp(a[-1]+self.end,0);b=[None]*len(z);b[-1]=self.end
  for k in range(len(z)-2,-1,-1):b[k]=torch.logsumexp(self.trans+z[k+1][None,:]+b[k+1][None,:],1)
  return torch.stack([torch.exp(a[k]+b[k]-logz) for k in range(len(z))])
 def viterbi(self,z):
  d=self.start+z[0];back=[]
  for k in range(1,len(z)):v=d[:,None]+self.trans;best,idx=v.max(0);d=best+z[k];back.append(idx)
  q=int((d+self.end).argmax());path=[q]
  for idx in reversed(back):q=int(idx[q]);path.append(q)
  return list(reversed(path))
def score(model,tok,text,dev):
 enc=tok(text,padding='max_length',truncation=True,max_length=512,stride=64,return_overflowing_tokens=True,return_offsets_mapping=True);vals={}
 with torch.inference_mode():
  for ci in range(len(enc['input_ids'])):
   ids=torch.tensor([enc['input_ids'][ci]],device=dev);mask=torch.tensor([enc['attention_mask'][ci]],device=dev);e=model(ids,mask)[0].cpu()
   for k,(s,t) in enumerate(enc['offset_mapping'][ci]):
    if t>s:vals.setdefault((s,t),[]).append(e[k])
 keys=sorted(vals);em=torch.stack([torch.stack(vals[k]).mean(0) for k in keys]).to(dev);m=model.marginals(em).detach().cpu().numpy();v=model.viterbi(em);w=np.array([b-a for a,b in keys],float);frac=(m*w[:,None]).sum(0)/w.sum();frac=frac/frac.sum();sp=[];start=0
 for i in range(1,len(keys)+1):
  if i==len(keys) or v[i]!=v[i-1]:
   end=len(text) if i==len(keys) else keys[i][0];ix=list(range(start if False else 0))
   first=0 if not sp else next(j for j,k in enumerate(keys) if k[0]>=sp[-1]['end_index'])
   ids2=list(range(first,i));ww=w[ids2];q=(m[ids2]*ww[:,None]).sum(0)/ww.sum();q=q/q.sum();s0=0 if not sp else sp[-1]['end_index'];sp.append({'start_index':s0,'end_index':end,'text':text[s0:end],'label':C[v[i-1]],'class_probabilities':q.tolist()})
   start=i
 verdict='Human' if frac[0]>=.9 else 'AI' if frac[2]>=.8 else 'Mixed'
 return {'fraction_human':float(frac[0]),'fraction_ai_assisted':float(frac[1]),'fraction_ai':float(frac[2]),'prediction':verdict,'windows':sp,'token_count':len(keys),'chunk_count':len(enc['input_ids']),'truncated':False}
