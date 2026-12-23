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

Mỗi người có thể tạo nhánh riêng `feature/<ten-tinh-nang>` rồi tự merge vào `develop`, hoặc push trực tiếp lên `develop` (không cần chờ người khác duyệt).

```bash
git checkout develop
git pull --rebase origin develop
# ... code ...
git add .
git commit -m "feat(data): add pHash dedup"
git push origin develop
```

## Quy tắc
1. Làm việc trên nhánh `develop` (hoặc `feature/*`); chỉ merge vào `main` khi chốt các mốc quan trọng.
2. Commit theo Conventional Commits: `feat`, `fix`, `docs`, `refactor`, `test`, `exp`.
3. Không commit ảnh dữ liệu, checkpoint (`*.pt`, `*.onnx`), output notebook.
4. Mỗi người dùng notebook riêng: `notebooks/<số>_<chủ-đề>_<A|B|C>.ipynb`. Code dùng lại phải chuyển vào `src/`.
5. File dùng chung (`src/utils/`, `requirements.txt`, `src/data/constants.py`) nên báo nhóm trước khi sửa để tránh xung đột.
6. Dữ liệu lưu trên Google Drive chung; chỉ commit `data/splits/*.csv`.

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
