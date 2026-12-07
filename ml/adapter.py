"""Small personal adapter + CTC head over cached 768-d frozen-encoder features (25 fps -> 50 fps)."""
import torch, torch.nn as nn
from common import FEAT_DIM, VOCAB


class Adapter(nn.Module):
    def __init__(self, hidden=256, layers=1, dropout=0.3, feat_dim=FEAT_DIM):
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim)
        self.proj = nn.Linear(feat_dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.up = nn.ConvTranspose1d(hidden, hidden, 2, stride=2)   # 25 -> 50 fps: CTC needs frames >= chars
        self.rnn = nn.GRU(hidden, hidden, layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0)
        self.out = nn.Linear(2 * hidden, len(VOCAB))
        self.cfg = dict(hidden=hidden, layers=layers, dropout=dropout, feat_dim=feat_dim)

    def forward(self, x, lens):
        x = self.drop(torch.relu(self.proj(self.norm(x))))
        x = self.up(x.transpose(1, 2)).transpose(1, 2)
        lens = lens * 2
        pk = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        y, _ = self.rnn(pk)
        y, _ = nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=x.shape[1])
        return torch.log_softmax(self.out(self.drop(y)), -1), lens
