"""[B] Chuyển đổi checkpoint PyTorch (.pt) sang định dạng ONNX (.onnx) và kiểm tra sai số.

Ví dụ chạy:
    python scripts/export_onnx.py --weights models/best_model.pt
    python scripts/export_onnx.py --weights models/best_model.pt --output models/best_model.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference.predictor import Predictor  # noqa: E402


def verify_onnx_model(
    model: torch.nn.Module,
    onnx_path: Path,
    img_size: int,
    atol: float = 1e-4,
) -> float:
    """Kiểm tra cấu trúc ONNX và so sánh đầu ra giữa PyTorch với ONNX Runtime."""
    import onnx
    import onnxruntime as ort

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    dummy_np = np.random.default_rng(42).standard_normal((2, 3, img_size, img_size)).astype(
        np.float32
    )
    with torch.no_grad():
        torch_out = model(torch.from_numpy(dummy_np)).cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["logits"], {"images": dummy_np})[0]

    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    if not np.allclose(torch_out, ort_out, atol=atol, rtol=1e-3):
        raise ValueError(
            f"Sai số giữa PyTorch và ONNX vượt ngưỡng ({max_diff:.6f} > {atol})."
        )
    return max_diff


def export_checkpoint_to_onnx(
    weights_path: str | Path,
    output_path: str | Path | None = None,
    opset: int = 18,
    verify: bool = True,
    atol: float = 1e-4,
) -> dict:
    """Xuất checkpoint PyTorch sang ONNX với batch size động."""
    weights = Path(weights_path)
    out = Path(output_path) if output_path is not None else weights.with_suffix(".onnx")
    out.parent.mkdir(parents=True, exist_ok=True)

    predictor = Predictor(weights_path=weights, device="cpu")
    model = predictor.model
    img_size = predictor.img_size

    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    try:
        torch.onnx.export(
            model,
            (dummy_input,),
            str(out),
            opset_version=opset,
            input_names=["images"],
            output_names=["logits"],
            dynamic_shapes={"x": {0: torch.export.Dim("batch_size", min=1, max=64)}},
            dynamo=True,
        )
    except Exception:  # noqa: BLE001
        torch.onnx.export(
            model,
            dummy_input,
            str(out),
            opset_version=min(opset, 17),
            input_names=["images"],
            output_names=["logits"],
            dynamic_axes={"images": {0: "batch_size"}, "logits": {0: "batch_size"}},
            dynamo=False,
        )

    max_diff: float | None = None
    if verify:
        max_diff = verify_onnx_model(model, out, img_size=img_size, atol=atol)

    size_mb = out.stat().st_size / (1024 * 1024)
    return {
        "weights": str(weights),
        "output": str(out),
        "model_name": predictor.model_name,
        "img_size": img_size,
        "opset": opset,
        "size_mb": round(size_mb, 2),
        "max_abs_diff": max_diff,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Xuất checkpoint PyTorch (.pt) sang ONNX.")
    parser.add_argument("--weights", type=str, required=True, help="Đường dẫn file checkpoint .pt")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Đường dẫn file .onnx đầu ra (mặc định cùng tên với file weights)",
    )
    parser.add_argument("--opset", type=int, default=18, help="Phiên bản ONNX opset (mặc định: 18)")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Bỏ qua bước kiểm tra sai số bằng ONNX Runtime",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-4,
        help="Ngưỡng sai số tuyệt đối tối đa khi kiểm tra (mặc định: 1e-4)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    info = export_checkpoint_to_onnx(
        weights_path=args.weights,
        output_path=args.output,
        opset=args.opset,
        verify=not args.no_verify,
        atol=args.atol,
    )
    print("=" * 48)
    print(f"Đã xuất ONNX : {info['output']} ({info['size_mb']:.2f} MB)")
    print(
        f"Mô hình      : {info['model_name']} "
        f"(img_size={info['img_size']}, opset={info['opset']})"
    )
    if info["max_abs_diff"] is not None:
        print(f"Sai số max   : {info['max_abs_diff']:.2e} (PyTorch vs ONNX Runtime OK)")
    print("=" * 48)
    return info


if __name__ == "__main__":
    main()
