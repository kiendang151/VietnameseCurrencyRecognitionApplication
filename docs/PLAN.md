# Kế hoạch đồ án: Ứng dụng nhận dạng tiền tệ Việt Nam qua ảnh (bản 2)

> **Phạm vi bản này:** **không tính phần giao diện (web app Streamlit/Gradio)**. Khối lượng công việc chỉ gồm: Dữ liệu → Tiền xử lý → Huấn luyện → Đánh giá → Tính năng mở rộng → Báo cáo.
> **Nhóm:** A (bạn), B, C · **Thời lượng giả định:** 10 tuần
> **Bài toán:** Image Classification, 9 lớp mệnh giá (1k, 2k, 5k, 10k, 20k, 50k, 100k, 200k, 500k) + lớp mở rộng.

> [!NOTE]
> Đầu ra kỹ thuật cuối cùng là **module suy luận `predictor.py`** (hàm `predict(image)` trả về mệnh giá + độ tin cậy), cùng script/notebook demo dạng dòng lệnh. Sau này nếu cần giao diện, chỉ việc gọi hàm này; việc đó nằm ngoài phần chia việc.

---

## 1. Kiến trúc hệ thống (không có giao diện)

```mermaid
flowchart LR
    subgraph D["1. Dữ liệu (A)"]
        D1["Vietnamese Currency Dataset"]
        D2["Ảnh tự chụp: bộ test thực tế"]
    end
    subgraph P["2. Tiền xử lý (A)"]
        P1["Lọc trùng pHash, ảnh lỗi"]
        P2["Split stratified train/val/test"]
        P3["Augmentation + OpenCV: crop, CLAHE, kiểm tra chất lượng"]
    end
    subgraph T["3. Huấn luyện (B)"]
        T1["Baseline CNN"]
        T2["Transfer learning: ResNet-50 / EfficientNet-B0 / MobileNetV3"]
        T3["Fine-tune, ablation, tuning"]
    end
    subgraph E["4. Đánh giá (C)"]
        E1["Accuracy, macro-F1, confusion matrix"]
        E2["Grad-CAM, phân tích lỗi"]
        E3["Kiểm thử độ bền: tối, mờ, gấp, che"]
        E4["Calibration + ngưỡng từ chối"]
    end
    subgraph X["5. Mở rộng (C chủ trì, A/B hỗ trợ)"]
        X1["Model chuyên phân biệt cặp khó 20k/500k, 10k/200k"]
        X2["Phát hiện ảnh tái chụp màn hình / bản in"]
    end
    OUT["predictor.py + báo cáo"]
    D --> P --> T --> E --> OUT
    E -- "phân tích lỗi -> bổ sung dữ liệu" --> D
    E --> X --> OUT
```

**Luồng suy luận của `predictor.py`:** ảnh → kiểm tra chất lượng (độ mờ Laplacian, độ sáng) → (tùy chọn) cắt vùng tờ tiền → resize + normalize → model + TTA → softmax đã hiệu chỉnh → nếu độ tin cậy < ngưỡng thì trả "không chắc chắn"; nếu top‑2 rơi vào cặp khó thì gọi model chuyên gia → kết quả.

| Thành phần | Lựa chọn |
|---|---|
| Framework | PyTorch + `torchvision` / `timm` |
| Augmentation | `albumentations` |
| Tiền xử lý ảnh | OpenCV, NumPy, `imagehash` |
| Theo dõi thí nghiệm | TensorBoard hoặc Weights & Biases |
| Giải thích mô hình | `pytorch-grad-cam` |
| Trực quan hóa | Matplotlib, seaborn |
| GPU | Google Colab / Kaggle |

---

## 2. Phân chia công việc

Nguyên tắc: mỗi người sở hữu **một trục kỹ thuật riêng**, giao tiếp qua **interface chốt từ tuần 1** (định dạng file split, hàm `get_dataloaders()`, hàm `predict()`). Ai cũng phải **train ít nhất 1 model** và **viết 1–2 chương báo cáo**.

### 2.1. Tổng quan vai trò

| | **A – Bạn** | **B** | **C** |
|---|---|---|---|
| **Vai trò** | Team Lead + Data & Preprocessing Engineer | ML Engineer (Modeling & Training) | Evaluation & Research Engineer |
| **Sở hữu** | `src/data/`, `src/preprocessing/` | `src/models/`, `src/training/`, `src/inference/` | `src/evaluation/`, `src/extension/` |
| **Trục chính** | Dữ liệu, làm sạch, augmentation, OpenCV | Train baseline + transfer learning, tối ưu | Đánh giá, độ bền, calibration, mở rộng |
| **Báo cáo** | Giới thiệu, Dữ liệu & Tiền xử lý, Kết luận, ghép bản cuối | Cơ sở lý thuyết, Phương pháp huấn luyện | Thực nghiệm & Đánh giá, Mở rộng |

### 2.2. Chi tiết nhiệm vụ & Deliverables

#### 👤 A — Team Lead + Data & Preprocessing

**Nhiệm vụ**
1. Tạo repo GitHub, cấu trúc thư mục, `requirements.txt`, pre‑commit (black, ruff, nbstripout), GitHub Projects (Kanban), template PR.
2. Tải dataset, **EDA**: số ảnh/lớp, kích thước, mặt trước/sau, ảnh lỗi, ảnh trùng.
3. Làm sạch: lọc trùng bằng perceptual hash, loại ảnh hỏng, chuẩn hóa nhãn.
4. Split **70/15/15 stratified**, ảnh gần trùng phải nằm cùng một tập (chống leakage) → `splits/*.csv`.
5. Viết `Dataset`, `get_dataloaders()`, pipeline augmentation (thiếu sáng, blur, xoay, cutout, perspective…) — **giao cho B từ tuần 2**.
6. Module OpenCV: kiểm tra chất lượng ảnh, CLAHE, cắt vùng tờ tiền (contour → perspective transform).
7. Tổ chức chụp **bộ test thực tế** (cả nhóm, ~30 ảnh/mệnh giá, nhiều điều kiện).
8. Bổ sung dữ liệu cho lớp yếu theo phân tích lỗi của C (tuần 6).
9. Quản lý tiến độ, review PR, ghép báo cáo + slide.

**Deliverables**
- `notebooks/01_eda_A.ipynb` + biểu đồ phân bố
- `src/data/` (dataset.py, transforms.py, split.py, dedup.py), `data/splits/*.csv`
- `src/preprocessing/` (quality_check.py, enhance.py, crop_banknote.py)
- Bộ `data/real_world_test/` có nhãn
- Báo cáo cuối + slide

#### 👤 B — Modeling & Training

**Nhiệm vụ**
1. Training loop chuẩn `train.py`: config YAML, seed, checkpoint, early stopping, scheduler (cosine/OneCycle), mixed precision, log TensorBoard/W&B.
2. **Baseline CNN** tự thiết kế.
3. Transfer learning ≥ 3 backbone (ResNet‑50, EfficientNet‑B0, MobileNetV3; tùy chọn ConvNeXt‑Tiny): freeze → train head → unfreeze fine‑tune với LR nhỏ.
4. Ablation: có/không augmentation, ảnh 224 vs 320, label smoothing, class weight / focal loss, optimizer (AdamW vs SGD).
5. Tuning siêu tham số (LR, batch size, weight decay) cho model tốt nhất.
6. Train lại với dữ liệu bổ sung (tuần 7); hỗ trợ C train các model mở rộng bằng cùng `train.py`.
7. Export model tốt nhất (`.pt` + ONNX), viết `predictor.py` (có TTA) + script demo CLI `scripts/predict.py`.

**Deliverables**
- `src/models/`, `src/training/`, `configs/*.yaml`
- Checkpoint các model + log thí nghiệm, learning curves
- Bảng kết quả ablation
- `models/best_model.pt`, `.onnx`, `src/inference/predictor.py`, `scripts/predict.py`

#### 👤 C — Evaluation, Robustness & Extension

**Nhiệm vụ**
1. Viết `evaluate.py` dùng chung: accuracy, precision/recall/F1 từng lớp, macro‑F1, confusion matrix, top‑k, thời gian suy luận, số tham số → **bảng so sánh mô hình** (nhận checkpoint từ B).
2. Đánh giá trên **bộ test thực tế** của A, so sánh với test set gốc (đo domain shift).
3. **Kiểm thử độ bền (robustness benchmark):** tạo các phiên bản test bị làm tối, lóa, mờ, nén JPEG, xoay, che 20–40%, biến dạng → vẽ biểu đồ accuracy theo mức nhiễu cho từng model.
4. Grad‑CAM + **phân tích lỗi**: xếp nhóm lỗi (thiếu sáng, gấp, cặp màu giống…) → gửi danh sách cho A (bổ sung dữ liệu) và B (điều chỉnh huấn luyện).
5. **Calibration:** temperature scaling, đo ECE, reliability diagram; chọn **ngưỡng từ chối**; tạo tập "không phải tiền" (ảnh ngẫu nhiên, giấy tờ, tiền nước ngoài) để đánh giá khả năng từ chối.
6. **Tính năng mở rộng** (xem 2.3): thu thập dữ liệu, train (dùng `train.py` của B), đánh giá, tích hợp logic vào `predictor.py` cùng B.

**Deliverables**
- `src/evaluation/` (evaluate.py, robustness.py, calibration.py, gradcam.py)
- `notebooks/03_error_analysis_C.ipynb`, Grad‑CAM gallery, reliability diagram, biểu đồ độ bền
- `data/extension/` + model mở rộng + bảng kết quả
- `src/extension/` (hard_pair_expert.py, recapture_detector.py)

### 2.3. Tính năng mở rộng

| Mã | Nội dung | Phụ trách | Mức độ |
|---|---|---|---|
| **E1** | Đánh giá độ tin cậy: calibration + ngưỡng từ chối + phát hiện ảnh không phải tiền | C | ✅ Bắt buộc |
| **E2** | Model chuyên gia cho cặp khó (20k↔500k, 10k↔200k, 1k↔2k↔5k): ảnh độ phân giải cao, tập trung vùng số mệnh giá/chân dung; gọi khi top‑2 rơi vào cặp khó | C + B | ✅ Nên làm |
| **E3** | Phát hiện gian lận "tái chụp": lớp thật vs ảnh chụp lại từ màn hình / bản in (dấu hiệu moiré, mất texture polymer) | C + A (thu thập ảnh) | ⭐ Điểm cộng |

> [!CAUTION]
> **Không mua/tàng trữ tiền giả thật** (vi phạm pháp luật). Định nghĩa "giả" trong E3 là ảnh tái chụp từ màn hình hoặc bản in giấy thường có ghi "MẪU", khác kích thước, hủy sau khi chụp. Nêu rõ trong báo cáo: camera RGB không kiểm tra được mực UV, hình bóng chìm… nên đây là phát hiện gian lận qua ảnh, không thay thế máy soi tiền.

### 2.4. Cân bằng khối lượng (ước lượng giờ công)

| Hạng mục | A | B | C |
|---|---|---|---|
| Kỹ thuật chính | 45h | 55h | 40h |
| Mở rộng / hỗ trợ chéo | 10h | 10h | 25h |
| Thu thập ảnh | 10h | 5h | 8h |
| Báo cáo + slide | 20h | 15h | 15h |
| Quản lý / review | 10h | 3h | 2h |
| **Tổng** | **~95h** | **~88h** | **~90h** |

---

## 3. Lộ trình 10 tuần

| Tuần | Giai đoạn | A – Data/Preprocess | B – Model | C – Eval/Mở rộng | 🏁 Milestone |
|---|---|---|---|---|---|
| **1** | Khởi động | Repo, Kanban, quy ước; tải dataset, EDA | Khung `train.py`, config | Khung `evaluate.py`, đọc tài liệu calibration/Grad‑CAM | **M0:** Repo + EDA sơ bộ + interface chốt |
| **2** | Dữ liệu | Dedup, split, `get_dataloaders()`, augmentation | Train baseline trên split | Chạy đánh giá thử với baseline | **M1:** `splits/` cố định |
| **3** | Baseline | Chụp bộ test thực tế (cả nhóm) | Baseline CNN + ResNet‑50 | Bảng so sánh v1, confusion matrix | **M2:** Số liệu baseline |
| **4** | Thực nghiệm | Module OpenCV (quality, CLAHE, crop) | EfficientNet, MobileNet, ablation | Robustness benchmark, Grad‑CAM | — |
| **5** | **Core hoàn chỉnh** | Đánh giá ảnh hưởng của crop/CLAHE | Chọn model tốt nhất, export, `predictor.py` | Phân tích lỗi → danh sách lớp/điều kiện yếu | **M3: Pipeline end‑to‑end chạy CLI** |
| **6** | Cải tiến | Bổ sung dữ liệu cho lớp/điều kiện yếu | Tuning siêu tham số | Calibration, ngưỡng, tập "không phải tiền" (E1) | — |
| **7** | Mở rộng | Thu thập ảnh tái chụp (E3), cặp khó (E2) | Train lại với dữ liệu mới; hỗ trợ train model phụ | Train + đánh giá E2 (và E3) | **M4:** Kết quả mở rộng |
| **8** | Chốt kết quả | Viết chương Dữ liệu | Tích hợp E1/E2 vào `predictor.py` | Bảng kết quả cuối, toàn bộ biểu đồ | **M5:** Code freeze, tag `v1.0` |
| **9** | Báo cáo | Ghép báo cáo, mở đầu/kết luận | Viết lý thuyết + phương pháp | Viết thực nghiệm + mở rộng | **M6:** Nháp báo cáo hoàn chỉnh |
| **10** | Bảo vệ | Slide, tổng duyệt | Chuẩn bị câu hỏi về mô hình | Chuẩn bị câu hỏi về đánh giá, demo notebook | **M7:** Nộp + bảo vệ |

```mermaid
flowchart LR
    A1["A: splits + dataloader (T2)"] --> B1["B: train models (T3-5)"]
    B1 --> C1["C: đánh giá + robustness (T3-5)"]
    C1 -- "phân tích lỗi" --> A2["A: bổ sung dữ liệu (T6-7)"]
    C1 -- "phân tích lỗi" --> B2["B: tuning + train lại (T6-7)"]
    A2 --> B2
    B1 --> M3["M3: predictor.py (T5)"]
    M3 --> EXT["C: mở rộng E1/E2/E3 (T6-7)"]
    B2 --> FREEZE["Code freeze v1.0 (T8)"]
    EXT --> FREEZE
    FREEZE --> REP["Báo cáo + bảo vệ (T9-10)"]
```

> [!TIP]
> Để C không phải chờ B ở tuần 1–2: C viết `evaluate.py` và test với một model pretrained ImageNet chưa fine‑tune (hoặc model random) — chỉ cần đúng interface checkpoint.

**Nhịp làm việc:** họp 15 phút 2 lần/tuần; cuối tuần mỗi người trình bày kết quả chạy được; mọi việc là Issue trên GitHub Projects.

---

## 4. Cấu trúc thư mục & GitHub

### 4.1. Cấu trúc thư mục

```text
vn-currency-recognition/
├── README.md
├── requirements.txt
├── .gitignore                 # data/, models/*.pt, runs/
├── .pre-commit-config.yaml    # black, ruff, nbstripout
├── .github/
│   ├── CODEOWNERS             # tự gán reviewer theo thư mục
│   └── workflows/ci.yml       # ruff + pytest
├── configs/                   # [B] *.yaml cho từng thí nghiệm
├── data/                      # KHÔNG commit ảnh (Drive/DVC)
│   ├── raw/  processed/
│   ├── real_world_test/       # [A]
│   ├── extension/             # [C] cặp khó, tái chụp, không-phải-tiền
│   └── splits/                # [A] train/val/test.csv (CÓ commit)
├── notebooks/                 # 01_eda_A, 02_training_B, 03_error_analysis_C ...
├── src/
│   ├── data/                  # [A] dataset.py, transforms.py, split.py, dedup.py
│   ├── preprocessing/         # [A] quality_check.py, enhance.py, crop_banknote.py
│   ├── models/                # [B] baseline_cnn.py, factory.py
│   ├── training/              # [B] train.py, losses.py
│   ├── inference/             # [B] predictor.py
│   ├── evaluation/            # [C] evaluate.py, robustness.py, calibration.py, gradcam.py
│   ├── extension/             # [C] hard_pair_expert.py, recapture_detector.py
│   └── utils/                 # seed, config, logging (dùng chung, sửa qua PR)
├── scripts/                   # download_data, export_onnx, predict.py (CLI)
├── models/                    # checkpoint (Git LFS / GitHub Release)
├── reports/
│   ├── figures/               # biểu đồ cho báo cáo
│   └── report/                # báo cáo, slide
└── tests/                     # test_dataset.py, test_predictor.py
```

### 4.2. Branching strategy

```mermaid
flowchart LR
    F1["feature/data-* (A)"] -->|"PR + 1 review"| DEV["develop"]
    F2["feature/model-* (B)"] -->|"PR + 1 review"| DEV
    F3["feature/eval-* (C)"] -->|"PR + 1 review"| DEV
    X["exp/* (thí nghiệm, không bắt buộc merge)"] -.-> DEV
    DEV -->|"tại milestone"| MAIN["main: tag v0.1, v0.5, v1.0"]
```

1. `main` được bảo vệ, chỉ merge từ `develop` tại milestone (M2 → `v0.1`, M3 → `v0.5`, M5 → `v1.0`).
2. `develop` là nhánh tích hợp: PR + ≥ 1 review + CI pass.
3. Nhánh: `feature/*`, `fix/*`, `exp/*` (thí nghiệm của B/C).
4. Commit theo Conventional Commits: `feat(data): add pHash dedup`, `feat(eval): add ECE`.
5. `git pull --rebase origin develop` mỗi ngày trước khi code; PR nhỏ (< 400 dòng).
6. Không commit ảnh, checkpoint lớn, output notebook; mỗi người notebook riêng, code dùng lại chuyển vào `src/`.
7. File dùng chung (`src/utils/`, `requirements.txt`) chỉ sửa qua PR riêng, báo nhóm trước.

### 4.3. Interface chốt từ tuần 1

```python
# [A] src/data/dataset.py
CLASSES = ["1000", "2000", "5000", "10000", "20000",
           "50000", "100000", "200000", "500000"]
def get_dataloaders(cfg) -> tuple[DataLoader, DataLoader, DataLoader]: ...

# [B] checkpoint format: {"model_name", "state_dict", "classes", "img_size"}

# [B] src/inference/predictor.py
class Predictor:
    def predict(self, image) -> dict:
        # {"label": "20000", "confidence": 0.97, "top3": [...], "is_uncertain": False}

# [C] src/evaluation/evaluate.py
def evaluate(checkpoint_path, split_csv) -> dict:  # metrics + lưu figures
```

---

## 5. Rủi ro & hướng xử lý kỹ thuật

### 5.1. Dữ liệu / mô hình

| # | Rủi ro | Hướng xử lý | Ai xử lý |
|---|---|---|---|
| 1 | **Thiếu sáng, ngược sáng, đèn vàng** | Augment `RandomBrightnessContrast`, `RandomGamma`, `HueSaturationValue`, `RandomShadow`; CLAHE trên kênh L (LAB); kiểm tra độ sáng → báo "chụp lại" | A |
| 2 | **Lóa trên tiền polymer** | `RandomSunFlare`; đưa ảnh lóa thật vào train | A |
| 3 | **Tiền gấp, nhàu, rách, chỉ thấy một phần** | `CoarseDropout`, `RandomResizedCrop(0.5–1)`, `ElasticTransform`, `GridDistortion`, `Perspective`; Grad‑CAM kiểm tra model nhìn nhiều vùng | A + C |
| 4 | **Nhầm màu gần giống: 20k↔500k (xanh), 10k↔200k (nâu), 1k↔2k↔5k** | Tăng độ phân giải 320–384; `ToGray` xác suất thấp để học hình dạng/số; focal loss / tăng trọng số cặp khó; hard example mining; model chuyên gia (E2) | B + C |
| 5 | **Mặt trước/sau, xoay 180°** | Dùng xoay (`Rotate`, `RandomRotate90`), **không lật gương** (làm ngược chữ số); đảm bảo đủ cả 2 mặt mỗi lớp | A |
| 6 | **Nền phức tạp, nhiều tờ trong ảnh** | Crop vùng tờ tiền bằng OpenCV; augment thay nền (cut‑paste); giả định "1 tờ/ảnh" ghi trong báo cáo | A |
| 7 | **Ảnh mờ, độ phân giải thấp** | `MotionBlur`, `GaussianBlur`, `Downscale`, `ImageCompression`; ngưỡng phương sai Laplacian | A |
| 8 | **Domain shift** (dataset đẹp ≠ ảnh điện thoại) | Bộ test thực tế riêng; báo cáo cả 2 con số; bổ sung ảnh tự chụp vào train | A + C |
| 9 | **Data leakage** | Dedup pHash trước split; ảnh cùng tờ/cùng phiên chụp nằm cùng tập | A |
| 10 | **Mất cân bằng lớp** | `WeightedRandomSampler`/class weight; báo cáo macro‑F1 | B |
| 11 | **Overfitting** | Transfer learning, augmentation, weight decay, dropout, label smoothing, early stopping | B |
| 12 | **Quá tự tin với ảnh không phải tiền** | Temperature scaling, ngưỡng từ chối, lớp `other`, OOD score (energy/max‑logit) | C |
| 13 | **Mẫu tiền cũ / không còn lưu hành** | Giới hạn phạm vi các mẫu đang lưu hành, ghi rõ trong báo cáo | A |

### 5.2. Dự án

| Rủi ro | Hướng xử lý |
|---|---|
| Nghẽn phụ thuộc (C chờ B, B chờ A) | Chốt interface tuần 1; dùng model/dữ liệu tạm để làm trước |
| Thiếu GPU, Colab ngắt | Lưu checkpoint lên Drive mỗi epoch; Kaggle làm dự phòng; ưu tiên model nhẹ |
| Kết quả không tái lập được | Seed cố định, config YAML lưu kèm checkpoint, `requirements.txt` cố định phiên bản |
| Ôm đồm mở rộng | Core xong trước tuần 5; mở rộng theo thứ tự E1 → E2 → E3 |
| Báo cáo dồn cuối | Mỗi người lưu biểu đồ vào `reports/figures/` và ghi chú kết quả ngay khi có |

---

## 6. Definition of Done

- [ ] Macro‑F1 ≥ 0.90 trên test set gốc; có kết quả riêng trên bộ test thực tế
- [ ] Bảng so sánh ≥ 4 model (1 baseline + ≥ 3 transfer learning) + ablation
- [ ] Confusion matrix, learning curves, Grad‑CAM, robustness benchmark, reliability diagram
- [ ] `predictor.py` + script CLI chạy được trên CPU
- [ ] E1 hoàn thành; ít nhất E2 có số liệu đánh giá
- [ ] Repo sạch: PR rõ ràng, tag `v1.0`, mỗi thành viên có commit trong phần mình sở hữu
- [ ] Báo cáo + slide hoàn chỉnh
