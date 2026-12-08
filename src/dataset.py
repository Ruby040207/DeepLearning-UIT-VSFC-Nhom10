import gzip
import bz2
import os
import re
import unicodedata
import urllib.request
from collections import Counter

import numpy as np
import torch
from datasets import load_dataset
from pyvi import ViTokenizer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from torch.utils.data import Dataset

LABEL_NAMES = ["Tiêu cực", "Trung tính", "Tích cực"]

TEENCODE_DICT = {
    "ko": "không", "k": "không", "kh": "không", "hok": "không",
    "đc": "được", "dc": "được", "gv": "giảng viên", "sv": "sinh viên",
    "bt": "bình thường", "bth": "bình thường", "nhma": "nhưng mà",
    "vs": "với", "mk": "mình", "t": "tôi", "ok": "tốt", "oke": "tốt",
    "th": "thầy", "đh": "đại học", "kt": "kiểm tra", "tl": "trả lời"
}

_TEENCODE_PATTERN = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(k) for k in sorted(TEENCODE_DICT, key=len, reverse=True)) + r")(?!\w)"
)

FASTTEXT_VI_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.vi.300.vec.gz"


def normalize_teencode(text: str) -> str:
    """Chuẩn hóa từ viết tắt/teencode theo ranh giới từ (giữ nguyên dấu câu liền kề)."""
    return _TEENCODE_PATTERN.sub(lambda m: TEENCODE_DICT[m.group(0)], str(text).lower())


def clean_text(text: str, use_segmentation: bool = True, apply_teencode: bool = False) -> str:
    """Chuẩn hóa khoảng trắng, chữ thường và tùy chọn chuẩn hóa teencode / tách từ tiếng Việt."""
    text = str(text).lower().strip()
    if apply_teencode:
        text = normalize_teencode(text)
    text = re.sub(r"\s+", " ", text)
    if use_segmentation:
        text = ViTokenizer.tokenize(text)
    return text


def remove_accents(text: str) -> str:
    """Loại bỏ toàn bộ dấu thanh tiếng Việt để kiểm thử độ bền vững mô hình."""
    text = str(text).replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFD", text)
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def load_uit_vsfc(use_segmentation: bool = True, apply_teencode: bool = False):
    """Tải bộ dữ liệu UIT-VSFC từ HuggingFace và tiền xử lý 3 tập train/validation/test."""
    try:
        ds = load_dataset("uitnlp/vietnamese_students_feedback", revision="refs/convert/parquet")
    except Exception:
        ds = load_dataset("uitnlp/vietnamese_students_feedback")

    splits = {}
    for split_name in ["train", "validation", "test"]:
        texts = [
            clean_text(s, use_segmentation=use_segmentation, apply_teencode=apply_teencode)
            for s in ds[split_name]["sentence"]
        ]
        labels = [int(y) for y in ds[split_name]["sentiment"]]
        splits[split_name] = (texts, labels)
    return splits


def build_vocab(texts, min_freq: int = 2):
    """Xây dựng từ điển ánh xạ token -> id từ tập huấn luyện."""
    counter = Counter()
    for text in texts:
        counter.update(str(text).split())
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def _open_vector_file(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    if path.endswith(".bz2"):
        return bz2.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, "rt", encoding="utf-8", errors="ignore")


def _load_vectors_from_file(vec_path: str, vocab: dict):
    """Đọc các vector thuộc từ điển vocab (và âm tiết thành phần của từ ghép) từ file .vec/.txt."""
    target_tokens = set(vocab.keys())
    for tok in vocab:
        if "_" in tok:
            target_tokens.update(tok.split("_"))

    vectors = {}
    emb_dim = None
    with _open_vector_file(vec_path) as f:
        first_line = f.readline().rstrip().split()
        if len(first_line) == 2 and first_line[0].isdigit() and first_line[1].isdigit():
            emb_dim = int(first_line[1])
        else:
            if len(first_line) > 2:
                emb_dim = len(first_line) - 1
                if first_line[0] in target_tokens:
                    vectors[first_line[0]] = np.asarray(first_line[1:], dtype=np.float32)

        for line in f:
            parts = line.rstrip().split()
            if len(parts) <= 2:
                continue
            word = parts[0]
            if word in target_tokens:
                vec = np.asarray(parts[1:], dtype=np.float32)
                if emb_dim is None:
                    emb_dim = len(vec)
                if len(vec) == emb_dim:
                    vectors[word] = vec

    if emb_dim is None:
        raise ValueError(f"Không xác định được số chiều vector từ file: {vec_path}")

    emb_matrix = np.random.normal(scale=0.1, size=(len(vocab), emb_dim)).astype(np.float32)
    emb_matrix[0] = np.zeros(emb_dim, dtype=np.float32)

    exact_hits = 0
    composed_hits = 0
    for tok, idx in vocab.items():
        if idx == 0:
            continue
        if tok in vectors:
            emb_matrix[idx] = vectors[tok]
            exact_hits += 1
        elif "_" in tok:
            sub_vecs = [vectors[part] for part in tok.split("_") if part in vectors]
            if sub_vecs:
                emb_matrix[idx] = np.mean(sub_vecs, axis=0)
                composed_hits += 1

    print(
        f"Nạp pre-trained embedding ({os.path.basename(vec_path)}, dim={emb_dim}): "
        f"khớp trực tiếp {exact_hits}/{len(vocab)}, ghép âm tiết {composed_hits}."
    )
    return torch.tensor(emb_matrix, dtype=torch.float32)


def _build_svd_embeddings(vocab: dict, texts, emb_dim: int = 100):
    """Tạo embedding dự phòng bằng TruncatedSVD trên ma trận đồng xuất hiện."""
    emb_matrix = np.random.normal(scale=0.1, size=(len(vocab), emb_dim)).astype(np.float32)
    cv = CountVectorizer(vocabulary=vocab, token_pattern=r"\S+", lowercase=False)
    cooc = cv.fit_transform(texts)
    n_comp = min(emb_dim, max(1, len(vocab) - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    emb_svd = svd.fit_transform((cooc.T @ cooc).astype(np.float32))
    emb_matrix[:, : emb_svd.shape[1]] = emb_svd
    emb_matrix[0] = np.zeros(emb_dim, dtype=np.float32)
    return torch.tensor(emb_matrix, dtype=torch.float32)


def load_pretrained_embeddings(
    vocab: dict,
    texts,
    source: str = "fasttext",
    emb_path: str = None,
    emb_dim: int = 100,
    cache_dir: str = "tmp/embeddings",
):
    """Nạp embedding cho BiLSTM: ưu tiên file cục bộ / fastText tiếng Việt chính thức, dự phòng SVD hoặc random."""
    if source == "random":
        emb_matrix = np.random.normal(scale=0.1, size=(len(vocab), emb_dim)).astype(np.float32)
        emb_matrix[0] = np.zeros(emb_dim, dtype=np.float32)
        return torch.tensor(emb_matrix, dtype=torch.float32)

    if emb_path and os.path.exists(emb_path):
        return _load_vectors_from_file(emb_path, vocab)

    if source == "fasttext":
        os.makedirs(cache_dir, exist_ok=True)
        local_gz = os.path.join(cache_dir, "cc.vi.300.vec.gz")
        try:
            if not os.path.exists(local_gz):
                print(f"Đang tải pre-trained fastText tiếng Việt về {local_gz}...")
                urllib.request.urlretrieve(FASTTEXT_VI_URL, local_gz)
            return _load_vectors_from_file(local_gz, vocab)
        except Exception as e:
            print(f"Không thể tải fastText ({e}). Chuyển sang SVD embeddings dự phòng...")

    return _build_svd_embeddings(vocab, texts, emb_dim=emb_dim)


class TextSequenceDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len: int = 64):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tokens = str(self.texts[idx]).split()[: self.max_len]
        ids = [self.vocab.get(t, self.vocab["<UNK>"]) for t in tokens] or [self.vocab["<UNK>"]]
        if len(ids) < self.max_len:
            ids += [self.vocab["<PAD>"]] * (self.max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


class PhoBERTDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len: int = 64):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }
