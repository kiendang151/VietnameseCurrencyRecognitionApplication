# Chương: Thực nghiệm & Đánh giá — Tính năng mở rộng (Thành viên C)

> Các bảng số liệu dưới đây là **khung** để điền: chạy `notebooks/03_error_analysis_C.ipynb`
> (hoặc các lệnh CLI ở mục cuối) với checkpoint thật của B, sau đó copy kết quả từ
> `reports/figures/*.csv|json` vào. Ô `…` = chờ số liệu.

## 1. Thiết lập thực nghiệm

| Hạng mục | Giá trị |
|---|---|
| Tập đánh giá | `data/splits/test.csv` (15%, stratified, chống leakage bằng pHash — do A tạo) |
| Bộ test thực tế | `data/real_world_test/` (~30 ảnh/mệnh giá, nhóm tự chụp bằng điện thoại) |
| Tiền xử lý khi đánh giá | Giống hệt `Predictor`: resize bilinear → chuẩn hóa ImageNet |
| Phần cứng đo tốc độ | CPU (batch 1, trung bình 20 lần sau 3 lần warm-up) |
| Chỉ số | Accuracy, Precision/Recall/F1 từng lớp, **Macro-F1** (chỉ số chính do lớp mất cân bằng), Top-3 accuracy, số tham số, ms/ảnh |

## 2. So sánh mô hình

Lệnh: `python -m src.evaluation.evaluate --compare "models/*_best.pt" --split data/splits/test.csv --split data/real_world_test/labels.csv`
→ `reports/figures/model_comparison.csv`

| Mô hình | Params (M) | ms/ảnh (CPU) | Acc test | Macro-F1 test | Macro-F1 thực tế | Domain gap |
|---|---|---|---|---|---|---|
| Baseline CNN | … | … | … | … | … | … |
| ResNet-50 | … | … | … | … | … | … |
| EfficientNet-B0 | … | … | … | … | … | … |
| MobileNetV3 | … | … | … | … | … | … |

**Nhận xét cần viết:** model tốt nhất theo Macro-F1; đánh đổi độ chính xác – tốc độ (MobileNetV3 cho thiết bị di động); mức sụt khi chuyển sang ảnh thực tế (domain shift) và nguyên nhân (nền phức tạp, ánh sáng, góc chụp).

Confusion matrix: `reports/figures/cm_<model>_test.png` (bản đếm + bản chuẩn hóa theo hàng).

## 3. Kiểm thử độ bền (Robustness benchmark)

9 loại nhiễu × 5 mức (`src/evaluation/robustness.py`): làm tối, lóa, mờ Gaussian, mờ chuyển động, nén JPEG (q=40→5), xoay (10°→60°), che khuất (8%→40% diện tích), biến dạng phối cảnh, nhiễu Gaussian.

Chỉ số: **mCA** (mean Corruption Accuracy trên mức 1–5) và **relative drop** = (clean − mCA)/clean.

| Mô hình | Clean acc | mCA | Rel. drop | Tối | Lóa | Mờ | JPEG | Xoay | Che |
|---|---|---|---|---|---|---|---|---|---|
| … | … | … | … | … | … | … | … | … | … |

Hình: `robustness_benchmark.png`, `corruption_examples.png`.

## 4. Grad-CAM & phân tích lỗi

- Grad-CAM tự cài bằng hook trên lớp Conv2d cuối (chạy với mọi backbone timm).
- Chỉ số `center_ratio` = tỉ lệ năng lượng CAM nằm trong vùng trung tâm; giá trị < 0.5 gợi ý model nhìn vào nền.
- Lỗi được tự động gom nhóm: *thiếu sáng*, *lóa*, *mờ*, *cặp màu giống* (20k↔500k, 10k↔200k, 1k↔2k↔5k), *khác (gấp/che/nền)*.
- Danh sách lỗi `reports/figures/error_list_for_A_B.csv` được gửi cho A (bổ sung dữ liệu lớp/điều kiện yếu) và B (hard-example mining, focal loss, tăng độ phân giải).

| Nhóm lỗi | Số lỗi | % | Hành động đề xuất |
|---|---|---|---|
| Cặp màu giống | … | … | E2 expert, ToGray augment, ảnh 320–384 |
| Thiếu sáng | … | … | A: bổ sung ảnh tối, CLAHE |
| Lóa | … | … | A: RandomSunFlare, ảnh lóa thật |
| Mờ | … | … | Ngưỡng Laplacian → yêu cầu chụp lại |
| Khác | … | … | Crop vùng tờ tiền |

## 5. E1 — Độ tin cậy: calibration, ngưỡng từ chối, ảnh không phải tiền (bắt buộc)

1. **Temperature scaling**: tìm T tối thiểu NLL trên tập val (LBFGS trên log T), không thay đổi accuracy.
2. **Chỉ số**: ECE (15 bin), MCE, NLL, Brier — trước/sau scaling; reliability diagram.
3. **Ngưỡng từ chối**: ngưỡng MSP lớn nhất vẫn giữ ≥ 95% ảnh tiền được dự đoán đúng; đường risk–coverage.
4. **Tập "không phải tiền"** (`data/extension/not_currency.csv`: giấy tờ, vật thể ngẫu nhiên, tiền nước ngoài): AUROC và FPR@95%TPR cho điểm MSP và Energy.
5. Kết quả được lưu `models/calibration.json` và nạp vào `Predictor(..., calibration_path=...)`.

| | ECE | MCE | NLL | Brier |
|---|---|---|---|---|
| Trước (T=1) | … | … | … | … |
| Sau (T=…) | … | … | … | … |

| Điểm OOD | AUROC | FPR@95TPR | Tỉ lệ từ chối ảnh không phải tiền tại ngưỡng |
|---|---|---|---|
| MSP | … | … | … |
| Energy | … | … | — |

## 6. E2 — Model chuyên gia cho cặp khó (nên làm)

- 3 expert (green 20k↔500k, brown 10k↔200k, small 1k↔2k↔5k), EfficientNet-B0 @384, augment ToGray p=0.5 để buộc học hình dạng số/chân dung thay vì màu.
- Split con lọc từ split gốc của A → giữ nguyên ranh giới train/val/test (không leakage).
- Định tuyến: khi top-2 của model chính cùng một nhóm và chênh lệch < 0.5 → trộn xác suất `0.3·main + 0.7·expert` trong nhóm (giữ nguyên tổng xác suất của nhóm).
- Tích hợp: `Predictor(..., experts_dir="models/experts")`.

| Cặp | Lỗi nhầm (model chính) | Lỗi nhầm (+expert) |
|---|---|---|
| 20000↔500000 | … | … |
| 10000↔200000 | … | … |
| 1000↔2000 / 2000↔5000 | … | … |
| **Macro-F1 tổng** | … | … |

## 7. E3 — Phát hiện ảnh tái chụp (điểm cộng)

> ⚠️ "Giả" = ảnh chụp lại từ màn hình hoặc bản in giấy thường (ghi "MẪU", khác kích thước, hủy sau khi chụp). Không dùng tiền giả thật. Camera RGB không kiểm tra được mực UV, hình bóng chìm… nên đây là phát hiện gian lận qua ảnh, **không thay thế máy soi tiền**.

- Cách 1: 19 đặc trưng thủ công (FFT moiré, LBP texture, bão hòa màu, lệch kênh B–R, tỉ lệ điểm cháy sáng, phương sai Laplacian, mật độ cạnh) + Logistic Regression.
- Cách 2: CNN nhị phân MobileNetV3 @320 (`configs/recapture_mobilenet.yaml`).
- Chỉ số: Accuracy, F1, AUROC, APCER (ảnh tái chụp bị chấp nhận), BPCER (ảnh thật bị từ chối).

| Phương pháp | Acc | AUROC | APCER | BPCER |
|---|---|---|---|---|
| Đặc trưng + LR | … | … | … | … |
| CNN | … | … | … | … |

## 8. Hạn chế

- Bộ test thực tế nhỏ (~270 ảnh) → khoảng tin cậy rộng.
- Robustness dùng nhiễu tổng hợp, chưa bao phủ hết điều kiện thực (tờ gấp, nhiều tờ trong ảnh).
- Tập "không phải tiền" và tập tái chụp do nhóm tự thu → có thể thiên lệch thiết bị chụp.

## Phụ lục: lệnh tái lập

```bash
python -m src.evaluation.evaluate   --compare "models/*_best.pt" --split data/splits/test.csv --split data/real_world_test/labels.csv
python -m src.evaluation.robustness --checkpoint models/*_best.pt --split data/splits/test.csv
python -m src.evaluation.gradcam    --checkpoint models/best_model.pt --preds reports/figures/preds_best_model_test.csv --only-errors
python -m src.evaluation.calibration --checkpoint models/best_model.pt --val data/splits/val.csv --test data/splits/test.csv --ood data/extension/not_currency.csv
python -m src.extension.hard_pair_expert prepare
python -m src.extension.hard_pair_expert train --group green --config configs/expert_green.yaml   # tương tự brown, small
python -m src.extension.hard_pair_expert evaluate --main models/best_model.pt --split data/splits/test.csv
python -m src.extension.recapture_detector train-features
python -m src.extension.recapture_detector train-cnn --config configs/recapture_mobilenet.yaml
```
