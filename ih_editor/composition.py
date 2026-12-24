#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

class Net(torch.nn.Module):
    def __init__(self, model_path, kind):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_path, local_files_only=True).float()
        hidden = self.encoder.config.hidden_size
        self.kind = kind
        self.drop = torch.nn.Dropout(0.1)
        if kind == "coral":
            self.score = torch.nn.Linear(hidden, 1)
            self.b0 = torch.nn.Parameter(torch.zeros(1))
            self.gap = torch.nn.Parameter(torch.zeros(1))
        elif kind == "vssl":
            self.score = torch.nn.Linear(hidden, 1)
        else:
            self.head = torch.nn.Sequential(
                torch.nn.Linear(hidden, hidden // 2),
                torch.nn.GELU(),
                torch.nn.Dropout(0.1),
                torch.nn.Linear(hidden // 2, 3),
            )

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        pooled = self.drop(((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)).float())
        if self.kind == "coral":
            score = self.score(pooled).squeeze(-1)
            first = torch.sigmoid(score + self.b0)
            second = torch.sigmoid(score + self.b0 - F.softplus(self.gap))
            return torch.stack([(1-first).clamp_min(1e-7), (first-second).clamp_min(1e-7), second.clamp_min(1e-7)], 1)
        if self.kind == "vssl":
            fraction = torch.sigmoid(self.score(pooled).squeeze(-1))
            return torch.stack([(1-fraction)**2, 2*fraction*(1-fraction), fraction**2], 1).clamp_min(1e-7)
        return torch.softmax(self.head(pooled), -1).clamp_min(1e-7)
