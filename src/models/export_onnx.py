"""Export a trained ParkVision YOLO checkpoint to ONNX and benchmark inference latency.

Usage:
    python -m src.models.export_onnx --checkpoint path/to/best.pt --image path/to/sample.jpg

Default report: the PyTorch end-to-end latency (ultralytics predict: preprocessing, forward pass and
NMS) and the ONNX Runtime latency of the raw forward pass only. The two are NOT the same amount of
work. Use --full for a like-for-like comparison:

    pytorch_end_to_end_ms        ultralytics predict on the .pt checkpoint
    onnxruntime_end_to_end_ms    ultralytics predict on the .onnx file (ONNX Runtime underneath)
    pytorch_forward_ms           the network alone, in PyTorch
    onnxruntime_inference_ms     the network alone, in ONNX Runtime

--threads N pins the CPU threads of the two forward-pass measurements (PyTorch and ONNX Runtime) so
that they are compared with the same resources. ultralytics changes the thread count of PyTorch by
itself during predict (and of its pre/post-processing for ONNX), so the end-to-end pair runs with its
own defaults.

--compare-count N also checks that both backends detect the same places on N test images, and
--report writes everything, with the environment, to a JSON file.
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path


def export_to_onnx(checkpoint: Path, output: Path | None = None, yolo_factory=None,
                   imgsz: int | tuple[int, int] = 640) -> Path:
    """Export a YOLO .pt checkpoint to ONNX (fixed input size, 640 by default or (height, width))."""
    if yolo_factory is None:
        from ultralytics import YOLO
        yolo_factory = YOLO
    model = yolo_factory(str(checkpoint))
    exported = Path(model.export(format="onnx", imgsz=list(imgsz) if isinstance(imgsz, tuple) else imgsz,
                                 dynamic=False))
    if output is not None and exported != output:
        output.parent.mkdir(parents=True, exist_ok=True)
        exported.replace(output)
        exported = output
    return exported


def benchmark_pytorch(checkpoint: Path, image: Path, runs: int = 20, yolo_factory=None) -> float:
    """Average inference latency in ms using the ultralytics PyTorch runtime."""
    if yolo_factory is None:
        from ultralytics import YOLO
        yolo_factory = YOLO
    model = yolo_factory(str(checkpoint))
    model.predict(str(image), verbose=False)  # warm-up, excluded from the measurement
    started = time.perf_counter()
    for _ in range(runs):
        model.predict(str(image), verbose=False)
    return (time.perf_counter() - started) * 1000 / runs


def _preprocess(image: Path, imgsz: int | tuple[int, int]):
    import numpy as np
    from PIL import Image

    height, width = (imgsz, imgsz) if isinstance(imgsz, int) else imgsz
    with Image.open(image) as source:
        frame = source.convert("RGB").resize((width, height))
    array = np.asarray(frame, dtype="float32") / 255.0
    return array.transpose(2, 0, 1)[None, ...]


def benchmark_onnxruntime(onnx_path: Path, image: Path, imgsz: int | tuple[int, int] = 640, runs: int = 20,
                          session_factory=None, threads: int | None = None) -> float:
    """Average inference latency in ms using ONNX Runtime directly (no ultralytics overhead)."""
    if session_factory is None:
        import onnxruntime as ort

        def session_factory(path):
            options = ort.SessionOptions()
            if threads:
                options.intra_op_num_threads = threads
            return ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
    session = session_factory(str(onnx_path))
    input_name = session.get_inputs()[0].name
    tensor = _preprocess(image, imgsz)
    session.run(None, {input_name: tensor})  # warm-up
    started = time.perf_counter()
    for _ in range(runs):
        session.run(None, {input_name: tensor})
    return (time.perf_counter() - started) * 1000 / runs


def benchmark_pytorch_forward(checkpoint: Path, image: Path, imgsz: int | tuple[int, int] = 640, runs: int = 20,
                              forward_factory=None, threads: int | None = None) -> float:
    """Average latency in ms of the PyTorch forward pass alone (the counterpart of benchmark_onnxruntime)."""
    if forward_factory is None:
        import torch
        from ultralytics import YOLO

        if threads:
            torch.set_num_threads(threads)

        def forward_factory(path):
            network = YOLO(str(path)).model.eval()

            def forward(array):
                with torch.inference_mode():
                    return network(torch.from_numpy(array))
            return forward
    forward = forward_factory(str(checkpoint))
    tensor = _preprocess(image, imgsz)
    forward(tensor)  # warm-up
    started = time.perf_counter()
    for _ in range(runs):
        forward(tensor)
    return (time.perf_counter() - started) * 1000 / runs


def benchmark_ultralytics_onnx(onnx_path: Path, image: Path, runs: int = 20, yolo_factory=None) -> float:
    """End-to-end latency in ms of ultralytics predict on the .onnx file (ONNX Runtime does the forward pass)."""
    return benchmark_pytorch(onnx_path, image, runs, yolo_factory)


def count_places(result) -> tuple[int, int]:
    """(empty, occupied) detections of one ultralytics result."""
    classes = [int(value) for value in result.boxes.cls.tolist()]
    return classes.count(0), classes.count(1)


def compare_backends(checkpoint: Path, onnx_path: Path, images: list[Path], conf: float = 0.25,
                     nms_iou: float = 0.7, imgsz: int = 640, yolo_factory=None) -> dict:
    """Run both backends on the same images and compare the detected places per class."""
    if yolo_factory is None:
        from ultralytics import YOLO
        yolo_factory = YOLO
    torch_model, onnx_model = yolo_factory(str(checkpoint)), yolo_factory(str(onnx_path))
    identical, differences = 0, []
    for image in images:
        options = {"conf": conf, "iou": nms_iou, "imgsz": imgsz, "verbose": False}
        a = count_places(torch_model.predict(str(image), **options)[0])
        b = count_places(onnx_model.predict(str(image), **options)[0])
        identical += a == b
        differences.append(abs(a[0] - b[0]) + abs(a[1] - b[1]))
    return {
        "images": len(images),
        "identical_counts": identical,
        "identical_counts_share": round(identical / len(images), 4) if images else None,
        "max_count_difference": max(differences, default=0),
        "mean_count_difference": round(sum(differences) / len(differences), 4) if differences else None,
        "confidence": conf, "nms_iou": nms_iou, "imgsz": imgsz,
    }


def select_images(list_file: Path, count: int) -> list[Path]:
    """`count` images spread evenly over a YOLO list file (paths relative to the list's folder)."""
    base = list_file.parent
    paths = [(base / line.strip()).resolve() for line in list_file.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if count <= 0 or not paths:
        return []
    step = max(1, len(paths) // count)
    return paths[::step][:count]


def environment() -> dict:
    """Machine and library versions, so that the latencies can be read in context."""
    import onnxruntime
    import torch
    import ultralytics

    return {
        "platform": platform.platform(), "processor": platform.processor(),
        "python": platform.python_version(), "torch": torch.__version__, "logical_cpus": os.cpu_count(),
        "onnxruntime": onnxruntime.__version__, "ultralytics": ultralytics.__version__,
        "device": "cpu", "onnxruntime_providers": ["CPUExecutionProvider"],
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path,
                        help="Local YOLO .pt checkpoint to export")
    parser.add_argument("--image", required=True, type=Path,
                        help="Sample image used for the latency benchmark")
    parser.add_argument("--output", type=Path, default=None,
                        help="Destination .onnx path (default: next to the checkpoint)")
    parser.add_argument("--runs", type=int, default=20,
                        help="Number of timed inference passes per runtime")
    parser.add_argument("--full", action="store_true",
                        help="Also time the like-for-like pairs (end to end, forward pass alone)")
    parser.add_argument("--export-imgsz", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), default=None,
                        help="Fixed input size of the exported model (default 640x640; 384 640 matches the "
                             "rectangular input ultralytics uses for 16:9 images)")
    parser.add_argument("--threads", type=int, default=None,
                        help="Pin the CPU threads of the forward-pass measurements (default: library defaults)")
    parser.add_argument("--compare-count", type=int, default=0,
                        help="Check that both backends detect the same places on N test images")
    parser.add_argument("--compare-list", type=Path, default=Path("data/processed/yolo/test.txt"),
                        help="YOLO list file the comparison images are taken from")
    parser.add_argument("--report", type=Path, default=None, help="Write the report, with the environment, here")
    args = parser.parse_args(argv)

    size = tuple(args.export_imgsz) if args.export_imgsz else 640
    onnx_path = (export_to_onnx(args.checkpoint, args.output) if size == 640
                 else export_to_onnx(args.checkpoint, args.output, imgsz=size))
    pytorch_ms = benchmark_pytorch(args.checkpoint, args.image, args.runs)
    onnx_ms = benchmark_onnxruntime(onnx_path, args.image, imgsz=size, runs=args.runs, threads=args.threads)
    report = {
        "onnx_path": str(onnx_path),
        "runs": args.runs,
        "pytorch_inference_ms": round(pytorch_ms, 3),
        "onnxruntime_inference_ms": round(onnx_ms, 3),
        "speedup": round(pytorch_ms / onnx_ms, 3) if onnx_ms else None,
    }
    if args.full:
        forward_ms = benchmark_pytorch_forward(args.checkpoint, args.image, imgsz=size, runs=args.runs,
                                               threads=args.threads)
        onnx_end_to_end_ms = benchmark_ultralytics_onnx(onnx_path, args.image, args.runs)
        report = {
            "onnx_path": str(onnx_path),
            "runs": args.runs,
            "pytorch_end_to_end_ms": round(pytorch_ms, 3),
            "onnxruntime_end_to_end_ms": round(onnx_end_to_end_ms, 3),
            "end_to_end_speedup": round(pytorch_ms / onnx_end_to_end_ms, 3) if onnx_end_to_end_ms else None,
            "pytorch_forward_ms": round(forward_ms, 3),
            "onnxruntime_inference_ms": round(onnx_ms, 3),
            "forward_speedup": round(forward_ms / onnx_ms, 3) if onnx_ms else None,
            "forward_threads": args.threads,
            "export_imgsz": list(size) if isinstance(size, tuple) else [size, size],
        }
    if args.compare_count:
        images = select_images(args.compare_list, args.compare_count)
        report["comparison"] = compare_backends(args.checkpoint, onnx_path, images)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({**report, "image": args.image.name, "environment": environment()},
                                          indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
