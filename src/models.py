import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification


class BiLSTMClassifier(nn.Module):
    """Mô hình BiLSTM 2 tầng kết hợp Masked Mean-Max Pooling cho phân loại cảm xúc."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden_dim: int = 128,
        num_classes: int = 3,
        dropout: float = 0.3,
        emb_matrix: torch.Tensor = None,
    ):
        super().__init__()
        if emb_matrix is not None:
            embed_dim = emb_matrix.shape[1]
            self.embedding = nn.Embedding.from_pretrained(emb_matrix, freeze=False, padding_idx=0)
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        # Mean Pooling (2*hidden_dim) + Max Pooling (2*hidden_dim) = 4*hidden_dim
        self.fc = nn.Linear(hidden_dim * 4, num_classes)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        out, _ = self.lstm(emb)

        # Che các vị trí <PAD> (id = 0) để không làm sai lệch giá trị Mean và Max Pooling
        mask = (x != 0).unsqueeze(-1).float()
        mean_pool = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        max_pool = out.masked_fill(mask == 0, -1e9).max(dim=1)[0]

        feat = self.dropout(torch.cat([mean_pool, max_pool], dim=1))
        return self.fc(feat)


def get_phobert_model(model_name: str = "vinai/phobert-base-v2", num_classes: int = 3):
    return AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_classes)
