# Quy trình làm việc nhóm

## Branching strategy

```
main      ← chỉ merge từ develop tại milestone (tag v0.1, v0.5, v1.0)
develop   ← nhánh tích hợp, merge qua Pull Request
feature/* ← tính năng (vd: feature/data-dedup, feature/model-efficientnet)
fix/*     ← sửa lỗi
exp/*     ← thí nghiệm, không bắt buộc merge
```

## Quy trình hằng ngày

```bash
git checkout develop
git pull --rebase origin develop
git checkout -b feature/<ten-tinh-nang>
# ... code ...
git add .
git commit -m "feat(data): add pHash dedup"
git push -u origin feature/<ten-tinh-nang>
# Mở Pull Request vào develop, gán 1 reviewer
```

## Quy tắc
1. Không push trực tiếp lên `main` / `develop`.
2. Mỗi PR cần ≥ 1 review + CI pass; PR nhỏ (< 400 dòng).
3. Commit theo Conventional Commits: `feat`, `fix`, `docs`, `refactor`, `test`, `exp`.
4. Không commit ảnh dữ liệu, checkpoint (`*.pt`, `*.onnx`), output notebook.
5. Mỗi người dùng notebook riêng: `notebooks/<số>_<chủ-đề>_<A|B|C>.ipynb`. Code dùng lại phải chuyển vào `src/`.
6. File dùng chung (`src/utils/`, `requirements.txt`, `src/data/constants.py`) chỉ sửa qua PR riêng và báo nhóm trước.
7. Dữ liệu lưu trên Google Drive chung; chỉ commit `data/splits/*.csv`.

## Milestones
| Mốc | Tuần | Nội dung |
|---|---|---|
| M0 | 1 | Repo + EDA sơ bộ + interface chốt |
| M1 | 2 | Data pipeline, splits cố định |
| M2 | 3 | Có số liệu baseline (tag v0.1) |
| M3 | 5 | Pipeline end-to-end + predictor.py (tag v0.5) |
| M4 | 7 | Kết quả mở rộng, web app hoàn chỉnh |
| M5 | 8 | Code freeze (tag v1.0) |
| M6 | 9 | Nháp báo cáo |
| M7 | 10 | Nộp + bảo vệ |
