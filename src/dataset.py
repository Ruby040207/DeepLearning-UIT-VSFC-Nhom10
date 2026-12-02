import re
import unicodedata
from collections import Counter
import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from pyvi import ViTokenizer

LABEL_NAMES = ["Tiêu cực", "Trung tính", "Tích cực"]

TEENCODE_DICT = {
    "ko": "không", "k": "không", "kh": "không", "hok": "không",
    "đc": "được", "dc": "được", "gv": "giảng viên", "sv": "sinh viên",
    "bt": "bài tập", "bth": "bình thường", "nhma": "nhưng mà",
    "vs": "với", "mk": "mình", "t": "tôi", "ok": "tốt", "oke": "tốt",
    "th": "thầy", "đh": "đại học", "kt": "kiểm tra", "tl": "trả lời"
}

def normalize_teencode(text: str) -> str:
    words = text.lower().split()
    return " ".join([TEENCODE_DICT.get(w, w) for w in words])

def clean_text(text: str, use_segmentation: bool = True) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    if use_segmentation:
        text = ViTokenizer.tokenize(text)
    return text

def remove_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text.replace("đ", "d").replace("Đ", "D")

def load_uit_vsfc(use_segmentation: bool = True):
    ds = load_dataset("uitnlp/vietnamese_students_feedback", trust_remote_code=True)
    splits = {}
    for split_name in ["train", "validation", "test"]:
        texts = [clean_text(s, use_segmentation) for s in ds[split_name]["sentence"]]
        labels = list(ds[split_name]["sentiment"])
        splits[split_name] = (texts, labels)
    return splits

def build_vocab(texts, min_freq: int = 2):
    counter = Counter()
    for text in texts:
        counter.update(text.split())
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab

class TextSequenceDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len: int = 64):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tokens = self.texts[idx].split()[:self.max_len]
        ids = [self.vocab.get(t, self.vocab["<UNK>"]) for t in tokens]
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
    