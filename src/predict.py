import argparse
import json
import os
import sys

import joblib
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from dataset import (
    LABEL_NAMES,
    TextSequenceDataset,
    clean_text,
    load_uit_vsfc,
    remove_accents,
)
from models import BiLSTMClassifier
from train import train_baseline


MODEL_DISPLAY_NAMES = {
    "baseline": "TF-IDF + Logistic Regression",
    "bilstm": "BiLSTM (2 tầng + Pooling)",
    "phobert": "PhoBERT (phobert-base-v2)",
}


def preprocess_input(
    text: str,
    use_seg: bool = True,
    apply_teencode: bool = False,
    no_accents: bool = False,
) -> str:
    """Tiền xử lý một câu bình luận nhất quán với pipeline huấn luyện và đánh giá."""
    proc = clean_text(text, use_segmentation=use_seg, apply_teencode=apply_teencode)
    if no_accents:
        proc = remove_accents(proc)
    return proc


def checkpoint_exists(model_name: str, use_seg: bool = True, models_dir: str = "models") -> bool:
    """Kiểm tra checkpoint của mô hình đã tồn tại trong thư mục models hay chưa."""
    suffix = "seg" if use_seg else "raw"
    if model_name == "baseline":
        return os.path.exists(os.path.join(models_dir, f"baseline_{suffix}.joblib"))
    if model_name == "bilstm":
        return os.path.exists(os.path.join(models_dir, f"bilstm_{suffix}.pt")) and os.path.exists(
            os.path.join(models_dir, f"vocab_{suffix}.json")
        )
    if model_name == "phobert":
        return os.path.isdir(os.path.join(models_dir, f"phobert_{suffix}"))
    return False


def load_predictor(
    model_name: str,
    use_seg: bool = True,
    models_dir: str = "models",
    auto_train_baseline: bool = False,
):
    """Nạp mô hình và tokenizer/vocab/vectorizer tương ứng để suy luận nhanh."""
    suffix = "seg" if use_seg else "raw"
    seg_flag = " --seg" if use_seg else ""

    if model_name == "baseline":
        path = os.path.join(models_dir, f"baseline_{suffix}.joblib")
        if not os.path.exists(path):
            if not auto_train_baseline:
                raise FileNotFoundError(
                    f"Không tìm thấy '{path}'. Chạy: python src/train.py --model baseline{seg_flag}"
                )
            print(f"Chưa có '{path}', đang huấn luyện nhanh Baseline ({suffix})...")
            splits = load_uit_vsfc(use_segmentation=use_seg)
            train_baseline(splits, use_seg=use_seg)
        bundle = joblib.load(path)
        return {"type": "baseline", "use_seg": use_seg, "bundle": bundle}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_name == "bilstm":
        vocab_path = os.path.join(models_dir, f"vocab_{suffix}.json")
        ckpt_path = os.path.join(models_dir, f"bilstm_{suffix}.pt")
        if not (os.path.exists(vocab_path) and os.path.exists(ckpt_path)):
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint BiLSTM tại '{models_dir}'. "
                f"Chạy: python src/train.py --model bilstm{seg_flag}"
            )
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
            embed_dim = int(ckpt.get("embed_dim", 100))
        else:
            state_dict = ckpt
            embed_dim = int(state_dict["embedding.weight"].shape[1])

        model = BiLSTMClassifier(len(vocab), embed_dim=embed_dim).to(device)
        model.load_state_dict(state_dict)
        model.eval()
        return {"type": "bilstm", "use_seg": use_seg, "model": model, "vocab": vocab, "device": device}

    if model_name == "phobert":
        model_dir = os.path.join(models_dir, f"phobert_{suffix}")
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(
                f"Không tìm thấy thư mục mô hình '{model_dir}'. "
                f"Chạy: python src/train.py --model phobert{seg_flag}"
            )
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
        model.eval()
        return {"type": "phobert", "use_seg": use_seg, "model": model, "tokenizer": tokenizer, "device": device}

    raise ValueError(f"Mô hình không hợp lệ: {model_name}")


def _infer_probs(predictor: dict, proc_text: str) -> list:
    """Tính phân phối xác suất trên 3 lớp cảm xúc từ một predictor đã nạp."""
    model_type = predictor["type"]
    if model_type == "baseline":
        bundle = predictor["bundle"]
        probs = bundle["model"].predict_proba(bundle["vectorizer"].transform([proc_text]))[0]
        return [float(p) for p in probs]

    if model_type == "bilstm":
        x_tensor = TextSequenceDataset([proc_text], [0], predictor["vocab"])[0][0].unsqueeze(0)
        with torch.no_grad():
            logits = predictor["model"](x_tensor.to(predictor["device"]))
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()
        return [float(p) for p in probs]

    if model_type == "phobert":
        enc = predictor["tokenizer"](
            proc_text, return_tensors="pt", truncation=True, max_length=64
        ).to(predictor["device"])
        with torch.no_grad():
            logits = predictor["model"](**enc).logits
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()
        return [float(p) for p in probs]

    raise ValueError(f"Loại predictor không hỗ trợ: {model_type}")


def predict_one(
    text: str,
    model_name: str = "phobert",
    use_seg: bool = True,
    apply_teencode: bool = False,
    no_accents: bool = False,
    models_dir: str = "models",
    auto_train_baseline: bool = False,
    predictor: dict = None,
) -> dict:
    """Dự đoán nhãn cảm xúc và xác suất cho một câu nhận xét tiếng Việt."""
    if not str(text).strip():
        raise ValueError("Văn bản đầu vào đang trống.")

    if predictor is None:
        predictor = load_predictor(
            model_name,
            use_seg=use_seg,
            models_dir=models_dir,
            auto_train_baseline=auto_train_baseline,
        )

    proc_text = preprocess_input(
        text,
        use_seg=use_seg,
        apply_teencode=apply_teencode,
        no_accents=no_accents,
    )
    probs = _infer_probs(predictor, proc_text)
    pred_id = max(range(len(probs)), key=lambda i: probs[i])
    return {
        "model": model_name,
        "display_name": MODEL_DISPLAY_NAMES.get(model_name, model_name),
        "use_seg": use_seg,
        "input_text": text,
        "processed_text": proc_text,
        "label_id": pred_id,
        "label": LABEL_NAMES[pred_id],
        "confidence": round(probs[pred_id], 4),
        "probabilities": {LABEL_NAMES[i]: round(probs[i], 4) for i in range(len(LABEL_NAMES))},
    }


def predict_available_models(
    text: str,
    use_seg: bool = True,
    apply_teencode: bool = False,
    no_accents: bool = False,
    models_dir: str = "models",
    auto_train_baseline: bool = True,
    predictors: dict = None,
) -> tuple:
    """Chạy suy luận trên tất cả mô hình hiện có checkpoint để so sánh kết quả."""
    results = []
    missing = []
    for name in ["baseline", "bilstm", "phobert"]:
        if predictors is not None and name in predictors:
            res = predict_one(
                text,
                model_name=name,
                use_seg=use_seg,
                apply_teencode=apply_teencode,
                no_accents=no_accents,
                predictor=predictors[name],
            )
            results.append(res)
            continue

        if checkpoint_exists(name, use_seg=use_seg, models_dir=models_dir) or (
            name == "baseline" and auto_train_baseline
        ):
            res = predict_one(
                text,
                model_name=name,
                use_seg=use_seg,
                apply_teencode=apply_teencode,
                no_accents=no_accents,
                models_dir=models_dir,
                auto_train_baseline=auto_train_baseline,
            )
            results.append(res)
        else:
            missing.append(name)
    return results, missing


def _format_result(res: dict) -> str:
    probs_str = " | ".join(f"{k}: {v:.2%}" for k, v in res["probabilities"].items())
    return (
        f"[{res['display_name']} | {'seg' if res['use_seg'] else 'raw'}]\n"
        f"  - Sau tiền xử lý : {res['processed_text']}\n"
        f"  - Dự đoán        : {res['label']} ({res['confidence']:.2%})\n"
        f"  - Xác suất 3 lớp : {probs_str}"
    )


def main():
    parser = argparse.ArgumentParser(description="Demo dự đoán cảm xúc phản hồi sinh viên (UIT-VSFC)")
    parser.add_argument(
        "--model",
        type=str,
        default="phobert",
        choices=["baseline", "bilstm", "phobert", "all"],
        help="Mô hình sử dụng ('all' để so sánh các mô hình hiện có)",
    )
    parser.add_argument("--text", type=str, default=None, help="Câu nhận xét cần phân tích (bỏ trống để nhập tương tác)")
    parser.add_argument("--seg", action="store_true", help="Sử dụng tách từ tiếng Việt (pyvi)")
    parser.add_argument("--teencode", action="store_true", help="Chuẩn hóa từ viết tắt / teencode")
    parser.add_argument("--no_accents", action="store_true", help="Xóa dấu thanh để kiểm thử độ bền vững")
    parser.add_argument("--models_dir", type=str, default="models", help="Thư mục chứa checkpoint đã huấn luyện")
    parser.add_argument(
        "--auto_train_baseline",
        action="store_true",
        help="Tự huấn luyện nhanh Baseline nếu chưa có checkpoint trong models/",
    )
    args = parser.parse_args()

    loaded = {}
    if args.model == "all":
        for name in ["baseline", "bilstm", "phobert"]:
            if checkpoint_exists(name, use_seg=args.seg, models_dir=args.models_dir) or (
                name == "baseline" and args.auto_train_baseline
            ):
                loaded[name] = load_predictor(
                    name,
                    use_seg=args.seg,
                    models_dir=args.models_dir,
                    auto_train_baseline=args.auto_train_baseline,
                )
        if not loaded:
            raise FileNotFoundError(
                f"Chưa có checkpoint nào trong '{args.models_dir}'. "
                "Hãy huấn luyện mô hình trước hoặc thêm --auto_train_baseline."
            )
    else:
        loaded[args.model] = load_predictor(
            args.model,
            use_seg=args.seg,
            models_dir=args.models_dir,
            auto_train_baseline=args.auto_train_baseline,
        )

    def run_single(sentence: str):
        print(f"\nCâu gốc: {sentence}")
        for name, pred_bundle in loaded.items():
            res = predict_one(
                sentence,
                model_name=name,
                use_seg=args.seg,
                apply_teencode=args.teencode,
                no_accents=args.no_accents,
                predictor=pred_bundle,
            )
            print(_format_result(res))

    if args.text is not None:
        run_single(args.text)
        return

    print("=== DEMO PHÂN TÍCH CẢM XÚC UIT-VSFC (Gõ 'exit' hoặc 'q' để thoát) ===")
    while True:
        try:
            sentence = input("\nNhập câu nhận xét: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nĐã thoát demo.")
            break
        if sentence.lower() in {"exit", "quit", "q"}:
            print("Đã thoát demo.")
            break
        if not sentence:
            continue
        run_single(sentence)


if __name__ == "__main__":
    main()
