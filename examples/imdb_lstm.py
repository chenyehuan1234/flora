"""PyTorch template: Flora text input with its built-in byte tokenizer."""

import torch
from torch import nn


class Model(nn.Module):
    def __init__(self, input_shape=None, num_classes=2):
        super().__init__()
        self.embed = nn.Embedding(257, 64, padding_idx=0)
        self.encoder = nn.LSTM(64, 48, batch_first=True, bidirectional=True)
        self.score = nn.Sequential(nn.Linear(96, 48), nn.Tanh(), nn.Linear(48, 1, bias=False))
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(96, num_classes)

    def forward(self, x):
        nonpadding = x.ne(0)
        length = nonpadding.sum(dim=1).clamp_min(1).cpu()
        full = nn.utils.rnn.pack_padded_sequence(
            self.embed(x.long()), length, batch_first=True, enforce_sorted=False
        )
        hidden, _ = self.encoder(full)
        hidden, _ = nn.utils.rnn.pad_packed_sequence(hidden, batch_first=True, total_length=x.shape[1])
        mask = nonpadding | (~nonpadding.any(1, keepdim=True) & x.new_ones(x.shape[1]).cumsum(0).eq(1))
        alpha = self.score(hidden).squeeze(-1).masked_fill(~mask, torch.finfo(hidden.dtype).min)
        return self.classifier(self.dropout((alpha.softmax(dim=1).unsqueeze(-1) * hidden).sum(dim=1)))
