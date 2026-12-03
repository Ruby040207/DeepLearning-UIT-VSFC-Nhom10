import argparse
import json
import os
import random

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from dataset import (
    PhoBERTDataset,
    TextSequenceDataset,
    build_vocab,
    load_pretrained_embeddings,
    load_uit_vsfc,
)
from models import BiLSTMClassifier, get_phobert_model


def set_seed(seed: int = 42):
    """Cố định seed ngẫu nhiên để đảm bảo khả năng tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_baseline(splits, use_seg: bool, seed: int = 42):
    os.makedirs("models", exist_ok=True)
    suffix = "seg" if use_seg else "raw"
    X_train, y_train = splits["train"]
    X_val, y_val = splits["validation"]

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=15000)
    X_train_tfidf = vec.fit_transform(X_train)
    X_val_tfidf = vec.transform(X_val)

    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(X_train_tfidf, y_train)

    preds = clf.predict(X_val_tfidf)
    val_f1 = f1_score(y_val, preds, average="macro")
    print(f"[Baseline-{suffix}] Val Accuracy: {accuracy_score(y_val, preds):.4f} | Val Macro-F1: {val_f1:.4f}")

    joblib.dump({"vectorizer": vec, "model": clf}, f"models/baseline_{suffix}.joblib")


def train_bilstm(
    splits,
    use_seg: bool,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1e-3,
    emb_source: str = "fasttext",
    emb_path: str = None,
    emb_dim: int = 100,
):
    os.makedirs("models", exist_ok=True)
    suffix = "seg" if use_seg else "raw"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train, y_train = splits["train"]
    X_val, y_val = splits["validation"]
    vocab = build_vocab(X_train, min_freq=2)

    with open(f"models/vocab_{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    emb_matrix = load_pretrained_embeddings(
        vocab,
        X_train,
        source=emb_source,
        emb_path=emb_path,
        emb_dim=emb_dim,
    )
    actual_dim = int(emb_matrix.shape[1])

    train_loader = DataLoader(TextSequenceDataset(X_train, y_train, vocab), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TextSequenceDataset(X_val, y_val, vocab), batch_size=batch_size)

    model = BiLSTMClassifier(len(vocab), embed_dim=actual_dim, emb_matrix=emb_matrix).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_f1 = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_b), y_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x_b, y_b in val_loader:
                preds = model(x_b.to(device)).argmax(dim=1).cpu().tolist()
                all_preds.extend(preds)
                all_labels.extend(y_b.tolist())

        val_f1 = f1_score(all_labels, all_preds, average="macro")
        print(f"[BiLSTM-{suffix}] Epoch {epoch}/{epochs} | Loss: {total_loss/len(train_loader):.4f} | Val Macro-F1: {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "embed_dim": actual_dim,
                    "vocab_size": len(vocab),
                    "emb_source": emb_source,
                },
                f"models/bilstm_{suffix}.pt",
            )


def train_phobert(splits, use_seg: bool, epochs: int = 3, batch_size: int = 16, lr: float = 2e-5):
    os.makedirs("models", exist_ok=True)
    suffix = "seg" if use_seg else "raw"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "vinai/phobert-base-v2"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = get_phobert_model(model_name).to(device)

    train_loader = DataLoader(PhoBERTDataset(*splits["train"], tokenizer), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(PhoBERTDataset(*splits["validation"], tokenizer), batch_size=batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best_f1 = 0.0
    save_dir = f"models/phobert_{suffix}"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            outputs.loss.backward()
            optimizer.step()
            total_loss += outputs.loss.item()

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                all_preds.extend(logits.argmax(dim=1).cpu().tolist())
                all_labels.extend(batch["labels"].tolist())

        val_f1 = f1_score(all_labels, all_preds, average="macro")
        print(f"[PhoBERT-{suffix}] Epoch {epoch} | Loss: {total_loss/len(train_loader):.4f} | Val Macro-F1: {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình phân tích cảm xúc UIT-VSFC")
    parser.add_argument("--model", type=str, required=True, choices=["baseline", "bilstm", "phobert"])
    parser.add_argument("--seg", action="store_true", help="Sử dụng tách từ tiếng Việt (pyvi)")
    parser.add_argument("--teencode", action="store_true", help="Chuẩn hóa teencode trước khi tách từ/huấn luyện")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--emb_source",
        type=str,
        default="fasttext",
        choices=["fasttext", "svd", "random"],
        help="Nguồn embedding cho BiLSTM (mặc định: fasttext tiếng Việt)",
    )
    parser.add_argument("--emb_path", type=str, default=None, help="Đường dẫn file word2vec/fastText cục bộ (.txt/.vec/.bz2/.gz)")
    parser.add_argument("--emb_dim", type=int, default=100, help="Số chiều embedding khi dùng svd hoặc random")
    args = parser.parse_args()

    set_seed(args.seed)
    splits = load_uit_vsfc(use_segmentation=args.seg, apply_teencode=args.teencode)
    if args.model == "baseline":
        train_baseline(splits, args.seg, seed=args.seed)
    elif args.model == "bilstm":
        train_bilstm(
            splits,
            args.seg,
            epochs=args.epochs or 8,
            emb_source=args.emb_source,
            emb_path=args.emb_path,
            emb_dim=args.emb_dim,
        )
    elif args.model == "phobert":
        train_phobert(splits, args.seg, epochs=args.epochs or 3)
