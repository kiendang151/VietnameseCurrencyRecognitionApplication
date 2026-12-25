# 💵 Vietnamese Currency Recognition

Ứng dụng nhận dạng mệnh giá tiền Việt Nam qua ảnh (Image Classification) bằng PyTorch.

- **Đầu vào:** ảnh chụp / ảnh tải lên một tờ tiền
- **Đầu ra:** mệnh giá dự đoán + độ tin cậy
- **Lớp:** 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000
- **Dataset chính:** Vietnamese Currency Dataset

## 👥 Thành viên & phân công

| Thành viên | Vai trò | Sở hữu thư mục |
|---|---|---|
| HoangGiaKiet1505 | Data & Preprocessing | `src/data/`, `src/preprocessing/` |
| ** (`@kiendang151` - Repo Owner)** | Modeling & Training + Web App | `src/models/`, `src/training/`, `src/inference/`, `app/` |
| vodohoangviet | Evaluation, Robustness & Extension | `src/evaluation/`, `src/extension/` |

Chi tiết kế hoạch: [docs/PLAN.md](docs/PLAN.md) · Quy trình làm việc: [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md)

## 🚀 Cài đặt

```bash
git clone https://github.com/kiendang151/VietnameseCurrencyRecognitionApplication.git
cd VietnameseCurrencyRecognitionApplication
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pre-commit install
```

## 📁 Cấu trúc thư mục

```text
configs/        cấu hình thí nghiệm (YAML)
data/           dữ liệu (KHÔNG commit ảnh) – chỉ commit data/splits/*.csv
notebooks/      notebook cá nhân: <số>_<chủ-đề>_<A|B|C>.ipynb
src/
  data/         Dataset, DataLoader, augmentation, split, dedup        [A]
  preprocessing/ kiểm tra chất lượng ảnh, CLAHE, crop tờ tiền          [A]
  models/       baseline CNN, model factory                           [B]
  training/     training loop, loss                                   [B]
  inference/    Predictor – interface dùng chung                      [B]
  evaluation/   metrics, robustness, calibration, Grad-CAM            [C]
  extension/    model cặp khó, phát hiện ảnh tái chụp                  [C]
  utils/        seed, config, logging (dùng chung)
app/            web app Streamlit                                     [B]
scripts/        script tiện ích (predict CLI, export ONNX, ...)
models/         checkpoint (không commit file lớn)
reports/        hình ảnh, báo cáo, slide
tests/          unit test (pytest)
```

## 🧪 Sử dụng (sẽ cập nhật)

```bash
# Huấn luyện
python -m src.training.train --config configs/efficientnet_b0.yaml
# Dự đoán một ảnh
python scripts/predict.py --image path/to/image.jpg --weights models/best_model.pt
# Chạy web app
streamlit run app/streamlit_app.py
```
