# Phân tích Cảm xúc Tiếng Việt Đa Miền trên 3 Bộ dữ liệu (UIT-VSFC, UIT-ViSFD & VLSP Sentiment)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-ffcc00?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Dataset](https://img.shields.io/badge/Dataset-UIT--VSFC-green)](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)
[![Dataset](https://img.shields.io/badge/Dataset-UIT--ViSFD-teal)](https://huggingface.co/datasets/visolex/ViSFD)
[![Dataset](https://img.shields.io/badge/Dataset-VLSP%202018-brightgreen)](https://huggingface.co/datasets/visolex/VLSP2018-ABSA-Restaurant)
> **Bài tập lớn học phần:** Học sâu (Deep Learning)  
> **Nhóm thực hiện:** Nhóm 10

---

## Mục lục
1. [Tổng quan bài toán](#1-tổng-quan-bài-toán)
2. [Cấu trúc thư mục](#2-cấu-trúc-thư-mục)
3. [Dữ liệu và Quy trình tiền xử lý](#3-dữ-liệu-và-quy-trình-tiền-xử-lý)
4. [Phương pháp và Kiến trúc mô hình](#4-phương-pháp-và-kiến-trúc-mô-hình)
5. [Kết quả thực nghiệm và Đánh giá đối chiếu](#5-kết-quả-thực-nghiệm-và-đánh-giá-đối-chiếu)
6. [Hướng dẫn cài đặt và chạy mã nguồn](#6-hướng-dẫn-cài-đặt-và-chạy-mã-nguồn)
7. [Thành viên thực hiện](#7-thành-viên-thực-hiện)

---

## 1. Tổng quan bài toán
Phân tích cảm xúc văn bản tiếng Việt là bài toán quan trọng trong xử lý ngôn ngữ tự nhiên, nhưng hiệu năng mô hình thường thay đổi đáng kể khi áp dụng sang các lĩnh vực có độ dài câu và phân bố nhãn khác nhau. Dự án này xây dựng và đối chiếu hệ thống **Phân tích cảm xúc 3 nhãn** (`Tiêu cực (0)`, `Trung tính (1)`, `Tích cực (2)`) đồng thời trên **3 bộ dữ liệu chuẩn tiếng Việt**: **UIT-VSFC** (Giáo dục), **UIT-ViSFD** (Thương mại điện tử), và **VLSP 2018 Sentiment** (Dịch vụ nhà hàng).

### Thách thức đặc thù trên văn bản tiếng Việt
- **Ranh giới từ ghép:** Tiếng Việt dùng khoảng trắng để tách âm tiết thay vì tách từ; việc nhận diện đúng các từ ghép (ví dụ: *giảng viên* -> *giảng_viên*, *sản phẩm* -> *sản_phẩm*) ảnh hưởng trực tiếp đến khả năng biểu diễn ngữ nghĩa.
- **Mất cân bằng dữ liệu (Class Imbalance):** Tỷ lệ nhãn chênh lệch lớn ở từng bộ dữ liệu (lớp *Trung tính* chỉ chiếm **4,32%** trên UIT-VSFC, trong khi lớp *Tiêu cực* chỉ chiếm **3,24%** trên VLSP Restaurant), dễ khiến mô hình bỏ qua lớp thiểu số.
- **Đa dạng độ dài câu, teencode và câu mỉa mai:** Xuất hiện nhiều từ viết tắt (*teencode*: `ko`, `đc`, `gv`, `sv`, `sp`, `nv`, `ks`, `nhma`), bình luận dài vừa khen vừa chê đan xen, văn bản không dấu thanh và các câu mang hàm ý khen ngược.

---

## 2. Cấu trúc thư mục
Dự án tách biệt rõ giữa phần notebook chạy thực nghiệm (`notebooks/`) và mã nguồn đóng gói dạng module chạy qua dòng lệnh (`src/`):

```text
DeepLearning-UIT-VSFC-Nhom10/
├── notebooks/                           # Các notebook thực nghiệm, trực quan hóa & lưu kết quả chạy
│   ├── 01_baseline.ipynb                # TF-IDF (N-gram 1-2) + Logistic Regression trên UIT-VSFC
│   ├── 02_bilstm.ipynb                  # Mạng BiLSTM 2 tầng + Mean-Max Pooling trên UIT-VSFC
│   ├── 03_phobert.ipynb                 # Fine-tuning PhoBERT-base-v2 & phân tích lỗi trên UIT-VSFC
│   └── 04_visfd_vlsp_benchmark.ipynb    # Thực nghiệm đối chiếu toàn bộ mô hình trên UIT-ViSFD & VLSP
├── src/                                 # Mã nguồn Python dạng module (.py) hỗ trợ huấn luyện/đánh giá
│   ├── __init__.py
│   ├── dataset.py                       # Tải dữ liệu, tách từ (pyvi), xóa dấu, Dataset/DataLoader
│   ├── models.py                        # Định nghĩa kiến trúc BiLSTMClassifier và PhoBERT
│   ├── train.py                         # Script huấn luyện mô hình qua giao diện dòng lệnh (CLI)
│   └── evaluate.py                      # Đánh giá tập Test, kiểm thử mở rộng & xuất Error Analysis
├── results/                             # Lưu bảng tổng hợp số liệu và các file phân tích lỗi (.csv)
│   ├── benchmark_visfd_vlsp.csv         # Bảng tổng hợp 14 thực nghiệm trên UIT-ViSFD và VLSP
│   ├── error_analysis_uit_visfd_seg.csv # Top 10 mẫu dự đoán sai tự tin nhất trên UIT-ViSFD
│   └── error_analysis_vlsp_seg.csv      # Top 10 mẫu dự đoán sai tự tin nhất trên VLSP
├── models/                              # Thư mục lưu trọng số huấn luyện (bỏ qua file nặng qua .gitignore)
├── .gitignore                           # Loại trừ môi trường ảo, cache và checkpoint dung lượng lớn
├── requirements.txt                     # Danh sách thư viện và phiên bản yêu cầu
└── README.md                            # Tài liệu tổng quan và hướng dẫn sử dụng
```

---

## 3. Dữ liệu và Quy trình tiền xử lý

### 3.1. Thống kê 3 bộ dữ liệu thực nghiệm
Toàn bộ 3 bộ dữ liệu đều được quy đổi về hệ 3 nhãn cảm xúc mức câu (`0: Tiêu cực`, `1: Trung tính`, `2: Tích cực`):
- Với **UIT-ViSFD** và **VLSP 2018 ABSA Restaurant**, câu chỉ chứa đánh giá tích cực được gán nhãn *Tích cực*, chỉ chứa đánh giá tiêu cực gán nhãn *Tiêu cực*, và câu vừa khen vừa chê hoặc chỉ mang tính mô tả trung lập được gán nhãn *Trung tính*.

| Bộ dữ liệu | Lĩnh vực | Tập dữ liệu | Tiêu cực (0) | Trung tính (1) | Tích cực (2) | Tổng cộng |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **UIT-VSFC** | Giáo dục (Phản hồi SV) | Train / Val / Test | 5.325 / 705 / 1.409 | 458 / 73 / 167 | 5.643 / 805 / 1.590 | **16.175** |
| **UIT-ViSFD** | TMĐT (Đánh giá điện thoại) | Train / Val / Test | 2.458 / 273 / 683 | 2.194 / 244 / 610 | 3.355 / 373 / 932 | **11.122** |
| **VLSP 2018** | Dịch vụ (Đánh giá nhà hàng) | Train / Val / Test | 111 / 12 / 31 | 567 / 63 / 158 | 2.742 / 305 / 762 | **4.751** |

### 3.2. Các biến thể tiền xử lý khảo sát
1. **Văn bản thô chuẩn hóa (`text_raw`):** Chuyển chữ thường, chuẩn hóa teencode theo từ điển ánh xạ (`ko`, `đc`, `gv`, `sv`, `sp`, `nv`, `ks`, `nhma`, `ok`...), loại bỏ khoảng trắng thừa và giữ nguyên ranh giới âm tiết.
2. **Văn bản tách từ (`text_seg`):** Dùng thư viện `pyvi` (`ViTokenizer.tokenize`) để nối các âm tiết thuộc cùng một từ ghép bằng dấu gạch dưới (`_`).
3. **Biến thể kiểm thử độ ổn định:** Tạo tập kiểm thử xóa toàn bộ dấu thanh tiếng Việt (chuẩn hóa Unicode NFD) để đánh giá mức độ phụ thuộc của mô hình vào thông tin thanh điệu.

---

## 4. Phương pháp và Kiến trúc mô hình

1. **TF-IDF + Logistic Regression (`01_baseline.ipynb`, `04_visfd_vlsp_benchmark.ipynb`):**
   - Biểu diễn văn bản bằng trọng số TF-IDF với `ngram_range=(1, 2)`, giới hạn từ điển `15.000` đặc trưng phổ biến nhất.
   - Phân loại đa lớp bằng hồi quy Logistic (`max_iter=1000`).

2. **BiLSTM 2 tầng kết hợp Masked Mean-Max Pooling (`02_bilstm.ipynb`, `04_visfd_vlsp_benchmark.ipynb`):**
   - Xây dựng từ điển từ tập huấn luyện (`min_freq=2`), nạp pre-trained **fastText tiếng Việt** (`cc.vi.300.vec.gz`, 300 chiều, ghép trung bình vector âm tiết cho từ ghép tách bằng `_`).
   - Kiến trúc gồm 2 tầng **BiLSTM** (`hidden_dim=128`, `dropout=0.3`), che vị trí `<PAD>` bằng mask trước khi nối **Global Mean Pooling** và **Global Max Pooling** (`512` chiều) qua lớp phân loại tuyến tính.
   - Huấn luyện `8` epochs bằng thuật toán tối ưu Adam (`lr=1e-3`, `batch_size=64`; `max_len=64` cho UIT-VSFC và `max_len=128` cho UIT-ViSFD, VLSP).

3. **Fine-tuning PhoBERT (`03_phobert.ipynb`, `04_visfd_vlsp_benchmark.ipynb`):**
   - Sử dụng mô hình ngôn ngữ tiền huấn luyện cho tiếng Việt `vinai/phobert-base-v2` (kiến trúc RoBERTa 12 tầng Encoder, hidden size `768`).
   - Tinh chỉnh riêng cho biến thể **có tách từ** (`text_seg`) và **không tách từ** (`text_raw`) trên GPU với `batch_size=16`, thuật toán AdamW (`lr=2e-5`, `weight_decay=0.01`) trong `3` epochs (`max_len=64` cho UIT-VSFC và `max_len=128` cho UIT-ViSFD, VLSP), lưu checkpoint có **Validation Macro-F1** cao nhất.

---

## 5. Kết quả thực nghiệm và Đánh giá đối chiếu

### 5.1. Kết quả trên bộ dữ liệu UIT-VSFC (Tập Test: 3.166 mẫu, `max_len=64`)

| Mô hình | Tiền xử lý đầu vào | Accuracy | Macro-F1 | F1 Tiêu cực | F1 Trung tính | F1 Tích cực |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | Không tách từ | 0.8901 | 0.6522 | 0.9061 | 0.1319 | 0.9187 |
| TF-IDF + Logistic Regression | Có tách từ (`pyvi`) | 0.8913 | 0.6496 | 0.9087 | 0.1209 | 0.9193 |
| BiLSTM (2 tầng + Pooling, fastText) | Không tách từ | 0.9024 | 0.7667 | 0.9194 | 0.4585 | 0.9223 |
| BiLSTM (2 tầng + Pooling, fastText) | Có tách từ (`pyvi`) | 0.8980 | 0.7497 | 0.9144 | 0.4125 | 0.9224 |
| **PhoBERT (`phobert-base-v2`)** | **Fine-tune & Test có tách từ (`pyvi`)** | **0.9337** | **0.8132** | **0.9506** | **0.5385** | **0.9506** |
| PhoBERT (`phobert-base-v2`) | Fine-tune & Test không tách từ | 0.9258 | 0.8082 | 0.9399 | 0.5382 | 0.9466 |
| PhoBERT (`phobert-base-v2`) | Train có tách từ $\rightarrow$ Test không tách từ | 0.9157 | 0.7871 | 0.9337 | 0.4925 | 0.9350 |
| PhoBERT (`phobert-base-v2`) | Văn bản không dấu (bản tách từ) | 0.6794 | 0.5631 | 0.7551 | 0.3014 | 0.6329 |

### 5.2. Kết quả trên bộ dữ liệu UIT-ViSFD (Tập Test: 2.225 mẫu, `max_len=128`)

| Mô hình | Tiền xử lý đầu vào | Accuracy | Macro-F1 | F1 Tiêu cực | F1 Trung tính | F1 Tích cực |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | Không tách từ | 0.7996 | 0.7794 | 0.8353 | 0.6321 | 0.8709 |
| TF-IDF + Logistic Regression | Có tách từ (`pyvi`) | 0.8049 | 0.7862 | 0.8503 | 0.6427 | 0.8656 |
| BiLSTM (2 tầng + Pooling, fastText) | Không tách từ | 0.7861 | 0.7724 | 0.8197 | 0.6490 | 0.8485 |
| BiLSTM (2 tầng + Pooling, fastText) | Có tách từ (`pyvi`) | 0.8081 | 0.7942 | 0.8608 | 0.6661 | 0.8557 |
| **PhoBERT (`phobert-base-v2`)** | **Fine-tune & Test có tách từ (`pyvi`)** | **0.8778** | **0.8692** | **0.9139** | **0.7791** | **0.9147** |
| PhoBERT (`phobert-base-v2`) | Fine-tune & Test không tách từ | 0.8647 | 0.8576 | 0.9019 | 0.7657 | 0.9052 |
| PhoBERT (`phobert-base-v2`) | Văn bản không dấu (bản tách từ) | 0.6643 | 0.6424 | 0.7283 | 0.4685 | 0.7304 |

### 5.3. Kết quả trên bộ dữ liệu VLSP 2018 Sentiment - Restaurant (Tập Test: 951 mẫu, `max_len=128`)

| Mô hình | Tiền xử lý đầu vào | Accuracy | Macro-F1 | F1 Tiêu cực | F1 Trung tính | F1 Tích cực |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | Không tách từ | 0.8076 | 0.3513 | 0.0000 | 0.1579 | 0.8959 |
| TF-IDF + Logistic Regression | Có tách từ (`pyvi`) | 0.8076 | 0.3483 | 0.0000 | 0.1489 | 0.8960 |
| BiLSTM (2 tầng + Pooling, fastText) | Không tách từ | 0.7844 | 0.4778 | 0.1538 | 0.3988 | 0.8807 |
| BiLSTM (2 tầng + Pooling, fastText) | Có tách từ (`pyvi`) | 0.7760 | 0.5193 | 0.2500 | 0.4353 | 0.8726 |
| **PhoBERT (`phobert-base-v2`)** | **Fine-tune & Test có tách từ (`pyvi`)** | **0.8559** | **0.6531** | **0.4103** | **0.6275** | **0.9216** |
| PhoBERT (`phobert-base-v2`) | Fine-tune & Test không tách từ | 0.8423 | 0.6174 | 0.3243 | 0.6142 | 0.9137 |
| PhoBERT (`phobert-base-v2`) | Văn bản không dấu (bản tách từ) | 0.7119 | 0.4449 | 0.2128 | 0.2928 | 0.8292 |

### 5.4. Các nhận xét chính khi đối chiếu 3 bộ dữ liệu
- **Hiệu năng vượt trội và ổn định của PhoBERT + Tách từ (`pyvi`):** Trên cả 3 bộ dữ liệu, **PhoBERT-base-v2 có tách từ** đều đạt kết quả cao nhất ở mọi chỉ số: **93,37%** Acc (`0.8132` Macro-F1) trên UIT-VSFC, **87,78%** Acc (`0.8692` Macro-F1) trên UIT-ViSFD và **85,59%** Acc (`0.6531` Macro-F1) trên VLSP. Việc tách từ giúp PhoBERT tăng thêm từ **+0,50% đến +3,57% Macro-F1** so với đầu vào không tách từ.
- **Khả năng xử lý mất cân bằng nhãn (Class Imbalance):** Các mô hình tuyến tính (`TF-IDF + LR`) hoạt động kém trên lớp thiểu số: chỉ đạt `0.1319` F1 ở lớp *Trung tính* (UIT-VSFC) và `0.0000` F1 ở lớp *Tiêu cực* (VLSP). Nhờ cơ chế tự chú ý (Self-Attention) nắm bắt ngữ cảnh câu, PhoBERT cải thiện rõ rệt các lớp thiểu số này (`0.5385` F1 trên UIT-VSFC và `0.4103` F1 với Precision `1.0000` trên VLSP).
- **Ảnh hưởng của độ dài câu và đặc điểm từng tập dữ liệu:** Trên `UIT-VSFC` (câu ngắn, ý kiến khen/chê rõ ràng), `BiLSTM + fastText` không tách từ đạt kết quả nhỉnh hơn bản tách từ do bộ vector `cc.vi.300.vec.gz` lưu trữ chủ yếu ở mức âm tiết. Ngược lại, trên `UIT-ViSFD` và `VLSP` (bình luận dài, khen/chê nhiều khía cạnh đan xen với `max_len=128`), việc tách từ giúp xác định đúng ranh giới từ ghép và cải thiện Macro-F1 của cả BiLSTM lẫn PhoBERT.
- **Vai trò quyết định của dấu thanh tiếng Việt:** Khi xóa bỏ dấu thanh trên tập Test, Macro-F1 của PhoBERT giảm mạnh trên cả 3 bộ dữ liệu (giảm **-25,01%** trên UIT-VSFC, **-22,68%** trên UIT-ViSFD và **-20,82%** trên VLSP), cho thấy hệ thống thanh điệu ảnh hưởng trực tiếp đến khả năng hiểu ngữ nghĩa tiếng Việt.
- **Xử lý Teencode và câu mỉa mai (Sarcasm):**
  - *"thầy dạy hơi nhanh nhma vẫn ok, sv dễ hiểu"* -> **Tích cực (99,50%)** - Từ điển chuẩn hóa teencode xử lý tốt các từ viết tắt dính dấu câu như `nhma`, `ok,`, `sv`.
  - *"Giảng viên dạy hay quá, hay đến mức cả lớp ngủ gật hết."* -> **Tiêu cực (98,11%)** *(Dự đoán đúng)* - Ở lần chạy này, mô hình đã nắm bắt được ngữ cảnh tiêu cực ở vế sau (*"cả lớp ngủ gật hết"*) thay vì chỉ bị chi phối bởi cụm từ tích cực ở vế đầu (*"dạy hay quá"*). Tuy nhiên, để đánh giá tổng quát hơn độ ổn định với câu mỉa mai, cần kiểm thử thêm trên bộ `sarcasm_test.csv` (~40 mẫu).

---

## 6. Hướng dẫn cài đặt và chạy mã nguồn

### 6.1. Cài đặt môi trường
```bash
git clone https://github.com/Ruby040207/DeepLearning-UIT-VSFC-Nhom10.git
cd DeepLearning-UIT-VSFC-Nhom10
pip install -r requirements.txt
```

### 6.2. Huấn luyện và đánh giá qua dòng lệnh (CLI)
```bash
# 1. Huấn luyện & đánh giá Baseline (TF-IDF + Logistic Regression)
python src/train.py --model baseline --seg
python src/evaluate.py --model baseline --seg

# 2. Huấn luyện & đánh giá BiLSTM (tự động tải pre-trained fastText tiếng Việt)
python src/train.py --model bilstm --seg --epochs 8 --emb_source fasttext
python src/evaluate.py --model bilstm --seg

# 3. Huấn luyện & đánh giá PhoBERT (khuyến nghị chạy trên GPU)
python src/train.py --model phobert --seg --epochs 3
python src/evaluate.py --model phobert --seg
```

### 6.3. Chạy tương tác qua Jupyter Notebook
Mở các notebook trong thư mục `notebooks/` trên VS Code hoặc Google Colab:
- `01_baseline.ipynb`, `02_bilstm.ipynb`, `03_phobert.ipynb`: Thực nghiệm chi tiết trên bộ dữ liệu **UIT-VSFC**.
- `04_visfd_vlsp_benchmark.ipynb`: Thực nghiệm đối chiếu toàn bộ 3 kiến trúc trên **UIT-ViSFD** và **VLSP 2018 Sentiment**.

---

## 7. Thành viên thực hiện

| STT | Họ và tên | Mã sinh viên | Vai trò & Đóng góp |
| :---: | :--- | :---: | :--- |
| 1 | **Quách Lê Hồng Ngọc** | `24022419` | Thiết kế kiến trúc mã nguồn, xây dựng pipeline tiền xử lý, huấn luyện mô hình trên 3 bộ dữ liệu, phân tích lỗi & quản lý GitHub |
| 2 | **Nguyễn Lê Nam Sơn** | `24022443` | Thiết kế thực nghiệm, tổng hợp kết quả, viết báo cáo LaTeX & slide |
