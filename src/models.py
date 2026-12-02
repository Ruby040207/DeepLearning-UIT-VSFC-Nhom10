import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification

class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 100, hidden_dim: int = 128,
                 num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)
        # Mean Pooling (2*hidden_dim) + Max Pooling (2*hidden_dim) = 4*hidden_dim
        self.fc = nn.Linear(hidden_dim * 4, num_classes)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        out, _ = self.lstm(emb)
        mean_pool = torch.mean(out, dim=1)
        max_pool, _ = torch.max(out, dim=1)
        feat = self.dropout(torch.cat([mean_pool, max_pool], dim=1))
        return self.fc(feat)

def get_phobert_model(model_name: str = "vinai/phobert-base-v2", num_classes: int = 3):
    return AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_classes)
