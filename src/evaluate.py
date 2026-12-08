import argparse
import json
import os

import joblib
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dataset import (
    LABEL_NAMES,
    PhoBERTDataset,
    TextSequenceDataset,
    clean_text,
    load_uit_vsfc,
    remove_accents,
)
from models import BiLSTMClassifier


def print_metrics(title, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"\n=== {title} | Acc: {acc:.4f} | Macro-F1: {macro_f1:.4f} ===")
    print(classification_report(y_true, y_pred, target_names=LABEL_NAMES, digits=4))


def eval_baseline(splits, use_seg: bool):
    suffix = "seg" if use_seg else "raw"
    bundle = joblib.load(f"models/baseline_{suffix}.joblib")
    X_test, y_test = splits["test"]
    preds = bundle["model"].predict(bundle["vectorizer"].transform(X_test))
    print_metrics(f"TF-IDF + LR ({suffix})", y_test, preds)


def eval_bilstm(splits, use_seg: bool):
    suffix = "seg" if use_seg else "raw"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(f"models/vocab_{suffix}.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)

    ckpt = torch.load(f"models/bilstm_{suffix}.pt", map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
        embed_dim = int(ckpt.get("embed_dim", 100))
    else:
        state_dict = ckpt
        embed_dim = int(state_dict["embedding.weight"].shape[1])

    model = BiLSTMClassifier(len(vocab), embed_dim=embed_dim).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    X_test, y_test = splits["test"]
    loader = DataLoader(TextSequenceDataset(X_test, y_test, vocab), batch_size=64)
    preds = []
    with torch.no_grad():
        for x_b, _ in loader:
            preds.extend(model(x_b.to(device)).argmax(dim=1).cpu().tolist())
    print_metrics(f"BiLSTM ({suffix})", y_test, preds)


def eval_phobert(splits, use_seg: bool, apply_teencode: bool = False):
    os.makedirs("results", exist_ok=True)
    suffix = "seg" if use_seg else "raw"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = f"models/phobert_{suffix}"

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    X_test, y_test = splits["test"]
    loader = DataLoader(PhoBERTDataset(X_test, y_test, tokenizer), batch_size=32)

    preds, probs_list = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            probs = F.softmax(logits, dim=1).cpu()
            preds.extend(probs.argmax(dim=1).tolist())
            probs_list.extend(probs.max(dim=1).values.tolist())

    print_metrics(f"PhoBERT ({suffix})", y_test, preds)

    # 1. Kiểm thử độ nhạy cảm với dấu thanh tiếng Việt
    X_test_notone = [remove_accents(t) for t in X_test]
    loader_notone = DataLoader(PhoBERTDataset(X_test_notone, y_test, tokenizer), batch_size=32)
    preds_notone = []
    with torch.no_grad():
        for batch in loader_notone:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            preds_notone.extend(logits.argmax(dim=1).cpu().tolist())
    print_metrics(f"PhoBERT ({suffix} - Văn bản KHÔNG DẤU)", y_test, preds_notone)

    # 2. Kiểm thử Teencode & Câu mỉa mai (đồng bộ cờ tách từ theo cấu hình mô hình)
    print("\n=== KIỂM THỬ TEENCODE & CÂU MỈA MAI ===")
    samples = [
        "thầy dạy hơi nhanh nhma vẫn ok, sv dễ hiểu",
        "Giảng viên dạy hay quá, hay đến mức cả lớp ngủ gật hết.",
    ]
    for s in samples:
        proc = clean_text(s, use_segmentation=use_seg, apply_teencode=True)
        enc = tokenizer(proc, return_tensors="pt", truncation=True, max_length=64).to(device)
        with torch.no_grad():
            p = F.softmax(model(**enc).logits, dim=1).squeeze(0).cpu().tolist()
        pred_label = LABEL_NAMES[int(torch.tensor(p).argmax())]
        prob_dict = {LABEL_NAMES[i]: round(p[i], 4) for i in range(3)}
        print(f"Câu: '{s}' -> '{proc}' -> ({pred_label}, {prob_dict})")

    # 3. Xuất Top 10 mẫu dự đoán sai tự tin nhất ra CSV
    errors = []
    for text, true_y, pred_y, conf in zip(X_test, y_test, preds, probs_list):
        if true_y != pred_y:
            errors.append({
                "sentence": text,
                "true_label": LABEL_NAMES[true_y],
                "pred_label": LABEL_NAMES[pred_y],
                "confidence": round(conf, 4),
            })
    if errors:
        df_err = pd.DataFrame(errors).sort_values(by="confidence", ascending=False)
        df_err.head(10).to_csv(f"results/error_analysis_{suffix}.csv", index=False, encoding="utf-8-sig")
        print(f"\nĐã lưu Top 10 lỗi dự đoán sai tự tin nhất tại: results/error_analysis_{suffix}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Đánh giá mô hình phân tích cảm xúc UIT-VSFC")
    parser.add_argument("--model", type=str, required=True, choices=["baseline", "bilstm", "phobert"])
    parser.add_argument("--seg", action="store_true", help="Sử dụng tách từ tiếng Việt (pyvi)")
    parser.add_argument("--teencode", action="store_true", help="Chuẩn hóa teencode trên tập đánh giá")
    args = parser.parse_args()

    splits = load_uit_vsfc(use_segmentation=args.seg, apply_teencode=args.teencode)
    if args.model == "baseline":
        eval_baseline(splits, args.seg)
    elif args.model == "bilstm":
        eval_bilstm(splits, args.seg)
    elif args.model == "phobert":
        eval_phobert(splits, args.seg, apply_teencode=args.teencode)
