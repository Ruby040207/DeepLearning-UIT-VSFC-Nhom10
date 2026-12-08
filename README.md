# Phân tích Cảm xúc Phản hồi Sinh viên Tiếng Việt trên Bộ dữ liệu UIT-VSFC

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-ffcc00?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Dataset](https://img.shields.io/badge/Dataset-UIT--VSFC-green)](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)

> **Bài tập lớn học phần:** Học sâu (Deep Learning)  
> **Nhóm thực hiện:** Nhóm 10

---

## Mục lục
1. [Tổng quan bài toán](#1-tổng-quan-bài-toán)
2. [Cấu trúc thư mục](#2-cấu-trúc-thư-mục)
3. [Dữ liệu và Quy trình tiền xử lý](#3-dữ-liệu-và-quy-trình-tiền-xử-lý)
4. [Phương pháp và Kiến trúc mô hình](#4-phương-pháp-và-kiến-trúc-mô-hình)
5. [Kết quả thực nghiệm và Đánh giá](#5-kết-quả-thực-nghiệm-và-đánh-giá)
6. [Hướng dẫn cài đặt và chạy mã nguồn](#6-hướng-dẫn-cài-đặt-và-chạy-mã-nguồn)
7. [Thành viên thực hiện](#7-thành-viên-thực-hiện)

---

## 1. Tổng quan bài toán
Khảo sát phản hồi của sinh viên sau mỗi học phần là kênh thông tin quan trọng giúp các cơ sở giáo dục đại học cải thiện chất lượng giảng dạy và chương trình đào tạo. Dự án này xây dựng hệ thống **Phân tích cảm xúc (Sentiment Analysis)** tự động phân loại các bình luận văn bản tiếng Việt thành **3 nhãn cảm xúc**: `Tiêu cực (0)`, `Trung tính (1)`, và `Tích cực (2)`.

### Thách thức đặc thù trên văn bản tiếng Việt
- **Ranh giới từ ghép:** Tiếng Việt sử dụng khoảng trắng để tách âm tiết thay vì tách từ; việc nhận diện đúng các từ ghép (ví dụ: *giảng viên* -> *giảng_viên*) ảnh hưởng trực tiếp đến biểu diễn ngữ nghĩa.
- **Mất cân bằng dữ liệu nghiêm trọng (Class Imbalance):** Nhãn thiểu số *Trung tính* chỉ chiếm **4,32%** tổng số mẫu, dễ khiến các mô hình học máy bỏ qua lớp này.
- **Ngôn ngữ mạng & biến thể tự nhiên:** Xuất hiện nhiều từ viết tắt (*teencode*: `ko`, `đc`, `gv`, `sv`, `nhma`), câu không dấu thanh và các cấu trúc mang hàm ý mỉa mai (khen ngược).

---

## 2. Cấu trúc thư mục
Dự án được tổ chức theo chuẩn kỹ thuật phần mềm Học sâu, tách biệt giữa phần thử nghiệm trực quan (`notebooks/`) và mã nguồn đóng gói dạng module chạy qua dòng lệnh (`src/`):

```text
DeepLearning-UIT-VSFC-Nhom10/
├── notebooks/                  # Các notebook thử nghiệm, trực quan hóa & lưu kết quả chạy
│   ├── 01_baseline.ipynb       # TF-IDF (N-gram 1-2) + Logistic Regression
│   ├── 02_bilstm.ipynb         # Mạng BiLSTM 2 tầng + Mean-Max Pooling
│   ├── 03_phobert.ipynb        # Fine-tuning PhoBERT-base-v2 & phân tích lỗi
│   └── 04_demo.ipynb           # Demo trực quan (Gradio) chạy tương tác trên Colab
├── src/                        # Mã nguồn Python dạng module (.py) hỗ trợ huấn luyện/đánh giá
│   ├── __init__.py
│   ├── dataset.py              # Tải dữ liệu UIT-VSFC, tách từ (pyvi), xóa dấu, Dataset/DataLoader
│   ├── models.py               # Định nghĩa kiến trúc BiLSTMClassifier và PhoBERT
│   ├── train.py                # Script huấn luyện mô hình qua giao diện dòng lệnh (CLI)
│   ├── evaluate.py             # Đánh giá tập Test, kiểm thử mở rộng & xuất Error Analysis
│   └── predict.py              # Script suy luận & demo dự đoán câu nhập tay qua CLI
├── results/                    # Lưu file phân tích lỗi và kết quả xuất ra
├── models/                     # Thư mục lưu trọng số huấn luyện (bỏ qua file nặng qua .gitignore)
├── .gitignore                  # Loại trừ môi trường ảo, cache và checkpoint dung lượng lớn
├── requirements.txt            # Danh sách thư viện và phiên bản yêu cầu
└── README.md                   # Tài liệu tổng quan và hướng dẫn sử dụng
```

---

## 3. Dữ liệu và Quy trình tiền xử lý

### 3.1. Bộ dữ liệu UIT-VSFC
Bộ dữ liệu **UIT-VSFC** (*Vietnamese Students' Feedback Corpus*) gồm **16.175** câu nhận xét thực tế của sinh viên, được chia thành 3 tập tiêu chuẩn:

| Tập dữ liệu | Tiêu cực (0) | Trung tính (1) | Tích cực (2) | Tổng cộng |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 5.325 (46,60%) | 458 (4,01%) | 5.643 (49,39%) | **11.426** |
| **Validation** | 705 (44,54%) | 73 (4,61%) | 805 (50,85%) | **1.583** |
| **Test** | 1.409 (44,50%) | 167 (5,27%) | 1.590 (50,22%) | **3.166** |
| **Tổng toàn bộ** | **7.439 (45,99%)** | **698 (4,32%)** | **8.038 (49,69%)** | **16.175** |

### 3.2. Các biến thể tiền xử lý khảo sát
1. **Văn bản thô chuẩn hóa (`text_raw`):** Chuyển chữ thường, loại bỏ khoảng trắng thừa, giữ nguyên ranh giới âm tiết.
2. **Văn bản tách từ (`text_seg`):** Áp dụng thư viện `pyvi` (`ViTokenizer.tokenize`) để nối các âm tiết thuộc cùng một từ ghép bằng ký tự gạch dưới (`_`).
3. **Biến thể kiểm thử mở rộng:** Tạo tập văn bản xóa toàn bộ dấu thanh (chuẩn hóa Unicode NFD) và từ điển ánh xạ teencode nhằm kiểm tra độ bền vững của mô hình.

---

## 4. Phương pháp và Kiến trúc mô hình

1. **TF-IDF + Logistic Regression (`01_baseline.ipynb`):**
   - Biểu diễn văn bản bằng trọng số TF-IDF với `ngram_range=(1, 2)`, giới hạn từ điển `15.000` đặc trưng phổ biến nhất.
   - Phân loại đa lớp bằng hồi quy Logistic (`max_iter=1000`).

2. **BiLSTM 2 tầng kết hợp Masked Mean-Max Pooling (`02_bilstm.ipynb`):**
   - Xây dựng từ điển từ tập huấn luyện (`min_freq=2`), ưu tiên nạp pre-trained **fastText tiếng Việt** (`cc.vi.300.vec.gz`, 300 chiều, có ghép trung bình vector âm tiết cho từ ghép tách bằng `_`) hoặc file **PhoW2V** cục bộ; dự phòng `TruncatedSVD` khi ngoại tuyến.
   - Kiến trúc gồm 2 tầng **BiLSTM** (`hidden_dim=128`, `dropout=0.3`), che vị trí `<PAD>` bằng mask trước khi nối **Global Mean Pooling** và **Global Max Pooling** (`512` chiều) qua lớp phân loại tuyến tính.
   - Huấn luyện `8` epochs bằng thuật toán tối ưu Adam (`lr=1e-3`, `batch_size=64`, `max_len=64`).

3. **Fine-tuning PhoBERT (`03_phobert.ipynb`):**
   - Sử dụng mô hình ngôn ngữ tiền huấn luyện chuyên biệt cho tiếng Việt `vinai/phobert-base-v2` (kiến trúc RoBERTa 12 tầng Encoder, hidden size `768`).
   - Tinh chỉnh riêng cho biến thể **có tách từ** (`text_seg`) và **không tách từ** (`text_raw`) trên GPU với `max_len=64`, `batch_size=16`, thuật toán AdamW (`lr=2e-5`, `weight_decay=0.01`) trong `3` epochs, lưu checkpoint & tokenizer có **Validation Macro-F1** cao nhất (bản `text_seg` đạt `0.8619` tại Epoch 2, bản `text_raw` đạt `0.8457` tại Epoch 1).

---

## 5. Kết quả thực nghiệm và Đánh giá

### 5.1. Bảng tổng hợp hiệu năng trên tập Test (3.166 mẫu)

| Mô hình | Tiền xử lý đầu vào | Accuracy | Macro-F1 | F1 Tiêu cực | F1 Trung tính | F1 Tích cực |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | Không tách từ | 0.8904 | 0.6524 | 0.9065 | 0.1319 | 0.9190 |
| TF-IDF + Logistic Regression | Có tách từ (`pyvi`) | 0.8913 | 0.6496 | 0.9087 | 0.1209 | 0.9193 |
| BiLSTM (2 tầng + Pooling, fastText) | Không tách từ | 0.9024 | 0.7667 | 0.9194 | 0.4585 | 0.9223 |
| BiLSTM (2 tầng + Pooling, fastText) | Có tách từ (`pyvi`) | 0.8980 | 0.7497 | 0.9144 | 0.4125 | 0.9224 |
| **PhoBERT (`phobert-base-v2`)** | **Fine-tune & Test có tách từ (`pyvi`)** | **0.9337** | **0.8132** | **0.9506** | **0.5385** | **0.9506** |
| PhoBERT (`phobert-base-v2`) | Fine-tune & Test không tách từ | 0.9258 | 0.8082 | 0.9399 | 0.5382 | 0.9466 |
| PhoBERT (train tách từ -> test thô) | Không tách từ | 0.9157 | 0.7871 | 0.9337 | 0.4925 | 0.9350 |
| PhoBERT (`phobert-base-v2`) | Văn bản không dấu | 0.6794 | 0.5631 | 0.7551 | 0.3014 | 0.6329 |

### 5.2. Các phát hiện chính
- **Tác động của pre-trained fastText & bước nhảy vọt trên lớp thiểu số:** Mô hình Baseline gần như thất bại trên lớp *Trung tính* (F1 = `0.1319`). BiLSTM sử dụng pre-trained **fastText (`cc.vi.300.vec.gz`)** cải thiện F1 lớp này lên gấp gần 3,5 lần (**`0.4585`** với không tách từ, tăng mạnh so với mức `0.3750` khi dùng SVD dự phòng), và PhoBERT đạt đỉnh **`0.5385`**, giúp **Macro-F1 tăng +16,08%** so với Baseline.
- **Vai trò của tách từ tiếng Việt trên từng kiến trúc:**
  - Với **TF-IDF**, tách từ không tạo khác biệt do cụm N-gram `(1, 2)` đã bao quát các cặp âm tiết.
  - Với **BiLSTM + fastText**, đầu vào **không tách từ** (`0.9024` Acc / `0.7667` Macro-F1) đạt kết quả tốt hơn **có tách từ** (`0.8980` Acc / `0.7497` Macro-F1) vì bộ vector `cc.vi.300.vec.gz` chủ yếu ở mức âm tiết (khớp trực tiếp `1487/1535` từ khi không tách từ, so với `1008/2069` từ khớp trực tiếp và `1031` từ phải ghép trung bình âm tiết khi tách từ).
  - Ngược lại, với **PhoBERT** (được tiền huấn luyện trên văn bản đã tách từ), ngay cả khi fine-tune riêng công bằng cho từng cấu hình, bản **có tách từ** vẫn vượt bản **không tách từ** (**+0,79%** Accuracy và **+0,50%** Macro-F1); nếu đem checkpoint tách từ đi test thẳng trên câu thô không tách từ thì Accuracy tụt mạnh hơn nữa (**-1,80%** xuống `0.9157`).
- **Độ nhạy cảm với dấu thanh:** Khi loại bỏ dấu thanh tiếng Việt trên tập Test, Accuracy của PhoBERT giảm mạnh từ **93,37% xuống 67,94%**, khẳng định hệ thống dấu thanh mang thông tin ngữ nghĩa cốt lõi quyết định khả năng hiểu của mô hình.
- **Xử lý Teencode và Hàm ý mỉa mai:**
  - *"thầy dạy hơi nhanh nhma vẫn ok, sv dễ hiểu"* -> **Tích cực (99,50%)** (sau khi sửa regex chuẩn hóa cả các từ viết tắt dính dấu câu như `ok,`)
  - *"Giảng viên dạy hay quá, hay đến mức cả lớp ngủ gật hết."* -> **Tiêu cực (98,11%)** — Cơ chế Self-Attention hai chiều bắt đúng sự tương phản ngữ nghĩa giữa hai vế câu thay vì bị đánh lừa bởi từ khóa tích cực.
- **Phân tích lỗi (Error Analysis):** Các mẫu dự đoán sai tự tin nhất (`>99,4%`) chủ yếu đến từ hai nguyên nhân: (1) **Nhiễu nhãn gốc** trong bộ dữ liệu UIT-VSFC (câu khen rõ ràng nhưng bị gán nhầm nhãn *Tiêu cực* khi khảo sát) và (2) **Ranh giới mờ** giữa *Trung tính* và *Tích cực* ở các nhận xét khen nhẹ (*"thầy dạy ổn"*, *"nói dễ nghe"*).

---

## 6. Hướng dẫn cài đặt và chạy mã nguồn

### 6.1. Cài đặt môi trường
```bash
git clone https://github.com/<username>/DeepLearning-UIT-VSFC-Nhom10.git
cd DeepLearning-UIT-VSFC-Nhom10
pip install -r requirements.txt
```

### 6.2. Huấn luyện và đánh giá qua dòng lệnh (CLI)
```bash
# 1. Huấn luyện & đánh giá Baseline (TF-IDF + Logistic Regression)
python src/train.py --model baseline --seg
python src/evaluate.py --model baseline --seg

# 2. Huấn luyện & đánh giá BiLSTM (mặc định tải pre-trained fastText tiếng Việt, có thể truyền --emb_path hoặc --emb_source svd|random)
python src/train.py --model bilstm --seg --epochs 8 --emb_source fasttext
python src/evaluate.py --model bilstm --seg

# 3. Huấn luyện & đánh giá PhoBERT (khuyến nghị chạy trên GPU, thêm --teencode nếu muốn chuẩn hóa từ viết tắt)
python src/train.py --model phobert --seg --epochs 3
python src/evaluate.py --model phobert --seg
```

### 6.3. Chạy tương tác qua Jupyter Notebook & Demo cho giảng viên
- Mở tuần tự các file trong thư mục `notebooks/` (`01_baseline.ipynb`, `02_bilstm.ipynb`, `03_phobert.ipynb`) trên VS Code hoặc Google Colab để xem chi tiết biểu đồ và kết quả thực nghiệm.
- **Demo trực quan (Web UI Gradio trên Google Colab):** Mở `notebooks/04_demo.ipynb` trên Google Colab (khuyến nghị chọn GPU T4) và chạy toàn bộ các cell để nhập câu tiếng Việt trực tiếp, bật/tắt tách từ (`pyvi`), teencode, xóa dấu và so sánh nhãn + xác suất 3 lớp giữa các mô hình.
- **Demo nhanh qua dòng lệnh (CLI):**
```bash
# Dự đoán 1 câu (thêm --auto_train_baseline nếu chưa có sẵn checkpoint trong models/)
python src/predict.py --model baseline --seg --auto_train_baseline --text "thầy dạy hơi nhanh nhma vẫn ok, sv dễ hiểu" --teencode

# Chế độ hỏi-đáp tương tác so sánh các mô hình hiện có trong models/
python src/predict.py --model all --seg --teencode
```

---

## 7. Thành viên thực hiện

| STT | Họ và tên | Mã sinh viên | Vai trò & Đóng góp |
| :---: | :--- | :---: | :--- |
| 1 | **Quách Lê Hồng Ngọc** | `24022419` | Xây dựng pipeline tiền xử lý, huấn luyện mô hình & phân tích lỗi |
| 2 | **Nguyễn Lê Nam Sơn** | `24022443` | Thiết kế thực nghiệm, tổng hợp kết quả, viết báo cáo LaTeX & slide |
