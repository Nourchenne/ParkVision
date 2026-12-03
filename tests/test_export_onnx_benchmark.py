"""Like-for-like ONNX benchmark options: forward pass, end to end, thread pinning, comparison of detections."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from src.models import export_onnx


def make_image(tmp_path, size=(32, 24)):
    path = tmp_path / "sample.jpg"
    Image.new("RGB", size).save(path, format="JPEG")
    return path


class FakeBoxes:
    def __init__(self, classes):
        self.cls = SimpleNamespace(tolist=lambda: list(classes))


class FakeModel:
    """Stands for an ultralytics YOLO: predict returns one result with the given detected classes."""

    def __init__(self, classes_by_image, calls=None):
        self.classes_by_image = classes_by_image
        self.calls = calls if calls is not None else []

    def predict(self, source, **options):
        self.calls.append((source, options))
        time.sleep(0.001)
        return [SimpleNamespace(boxes=FakeBoxes(self.classes_by_image.get(Path(source).name, [])))]


# --- preprocessing and export -------------------------------------------------------------------

def test_preprocess_keeps_a_square_input_by_default_and_supports_rectangles(tmp_path):
    image = make_image(tmp_path)
    assert export_onnx._preprocess(image, 64).shape == (1, 3, 64, 64)
    assert export_onnx._preprocess(image, (48, 80)).shape == (1, 3, 48, 80)  # (height, width)


def test_export_passes_a_rectangular_size_to_ultralytics_as_a_list(tmp_path):
    seen = {}

    class Recorder:
        def __init__(self, checkpoint):
            self.checkpoint = checkpoint

        def export(self, **options):
            seen.update(options)
            target = Path(self.checkpoint).with_suffix(".onnx")
            target.write_bytes(b"x")
            return str(target)

    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"x")
    export_onnx.export_to_onnx(checkpoint, yolo_factory=Recorder, imgsz=(384, 640))
    assert seen == {"format": "onnx", "imgsz": [384, 640], "dynamic": False}
    seen.clear()
    export_onnx.export_to_onnx(checkpoint, yolo_factory=Recorder)
    assert seen == {"format": "onnx", "imgsz": 640, "dynamic": False}  # the default export is unchanged


# --- benchmarks ---------------------------------------------------------------------------------

def test_pytorch_forward_warms_up_then_times_the_requested_runs(tmp_path):
    image = make_image(tmp_path)
    shapes = []

    def factory(path):
        assert path == "best.pt"

        def forward(array):
            shapes.append(array.shape)
        return forward

    latency = export_onnx.benchmark_pytorch_forward(Path("best.pt"), image, imgsz=(24, 32), runs=4,
                                                    forward_factory=factory)
    assert latency >= 0
    assert shapes == [(1, 3, 24, 32)] * 5  # 1 warm-up + 4 timed passes


def test_the_onnx_end_to_end_benchmark_uses_the_same_loop_as_pytorch(tmp_path):
    image = make_image(tmp_path)
    calls = []
    latency = export_onnx.benchmark_ultralytics_onnx(
        tmp_path / "m.onnx", image, runs=3, yolo_factory=lambda path: FakeModel({}, calls))
    assert latency >= 0 and len(calls) == 4  # 1 warm-up + 3 timed


# --- comparison of the detected places ----------------------------------------------------------

def test_count_places_separates_the_two_classes():
    result = SimpleNamespace(boxes=FakeBoxes([0, 1, 1, 0, 0]))
    assert export_onnx.count_places(result) == (3, 2)


def test_compare_backends_reports_identical_and_different_counts(tmp_path):
    images = [tmp_path / "a.jpg", tmp_path / "b.jpg", tmp_path / "c.jpg"]
    torch_model = FakeModel({"a.jpg": [0, 1], "b.jpg": [0, 0, 1], "c.jpg": []})
    onnx_model = FakeModel({"a.jpg": [1, 0], "b.jpg": [0, 1], "c.jpg": []})  # b differs by one place
    models = {"best.pt": torch_model, "best.onnx": onnx_model}
    report = export_onnx.compare_backends(Path("best.pt"), Path("best.onnx"), images,
                                          yolo_factory=lambda path: models[path])
    assert report["images"] == 3 and report["identical_counts"] == 2
    assert report["identical_counts_share"] == pytest.approx(0.6667, abs=1e-4)
    assert report["max_count_difference"] == 1 and report["mean_count_difference"] == pytest.approx(0.3333, abs=1e-4)
    assert report["confidence"] == 0.25 and report["nms_iou"] == 0.7
    sent = torch_model.calls[0][1]
    assert sent == {"conf": 0.25, "iou": 0.7, "imgsz": 640, "verbose": False}  # the evaluation protocol


def test_compare_backends_with_no_image_does_not_divide_by_zero():
    report = export_onnx.compare_backends(Path("a.pt"), Path("a.onnx"), [], yolo_factory=lambda path: FakeModel({}))
    assert report["images"] == 0 and report["identical_counts_share"] is None and report["max_count_difference"] == 0


def test_select_images_spreads_the_choice_over_the_list(tmp_path):
    folder = tmp_path / "lists"
    folder.mkdir()
    (folder / "test.txt").write_text("\n".join(f"./img_{index}.jpg" for index in range(100)) + "\n", encoding="utf-8")
    chosen = export_onnx.select_images(folder / "test.txt", 5)
    assert [path.name for path in chosen] == ["img_0.jpg", "img_20.jpg", "img_40.jpg", "img_60.jpg", "img_80.jpg"]
    assert all(path.parent == folder.resolve() for path in chosen)
    assert export_onnx.select_images(folder / "test.txt", 0) == []
    assert len(export_onnx.select_images(folder / "test.txt", 500)) == 100


# --- command line --------------------------------------------------------------------------------

def patch_main(monkeypatch, tmp_path, exported):
    def fake_export(checkpoint, output=None, yolo_factory=None, imgsz=640):
        exported.append(imgsz)
        return tmp_path / "best.onnx"

    monkeypatch.setattr(export_onnx, "export_to_onnx", fake_export)
    monkeypatch.setattr(export_onnx, "benchmark_pytorch", lambda *a, **k: 100.0)
    monkeypatch.setattr(export_onnx, "benchmark_onnxruntime", lambda *a, **k: 50.0)
    monkeypatch.setattr(export_onnx, "benchmark_pytorch_forward", lambda *a, **k: 150.0)
    monkeypatch.setattr(export_onnx, "benchmark_ultralytics_onnx", lambda *a, **k: 80.0)
    monkeypatch.setattr(export_onnx, "environment", lambda: {"python": "test"})


def test_full_report_gives_the_like_for_like_pairs_and_the_thread_setting(tmp_path, monkeypatch):
    exported = []
    patch_main(monkeypatch, tmp_path, exported)
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"x")
    report = export_onnx.main(["--checkpoint", str(checkpoint), "--image", str(make_image(tmp_path)),
                               "--full", "--threads", "6", "--export-imgsz", "384", "640"])
    assert exported == [(384, 640)]
    assert report == {
        "onnx_path": str(tmp_path / "best.onnx"), "runs": 20,
        "pytorch_end_to_end_ms": 100.0, "onnxruntime_end_to_end_ms": 80.0, "end_to_end_speedup": 1.25,
        "pytorch_forward_ms": 150.0, "onnxruntime_inference_ms": 50.0, "forward_speedup": 3.0,
        "forward_threads": 6, "export_imgsz": [384, 640],
    }


def test_the_report_file_carries_the_environment_and_the_comparison(tmp_path, monkeypatch):
    exported = []
    patch_main(monkeypatch, tmp_path, exported)
    monkeypatch.setattr(export_onnx, "compare_backends", lambda *a, **k: {"images": 2, "identical_counts": 2})
    monkeypatch.setattr(export_onnx, "select_images", lambda path, count: [Path("a"), Path("b")][:count])
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"x")
    destination = tmp_path / "out" / "benchmark.json"
    export_onnx.main(["--checkpoint", str(checkpoint), "--image", str(make_image(tmp_path)),
                      "--compare-count", "2", "--report", str(destination)])
    written = json.loads(destination.read_text(encoding="utf-8"))
    assert exported == [640]  # the default export is the square 640 one
    assert written["comparison"] == {"images": 2, "identical_counts": 2}
    assert written["environment"] == {"python": "test"} and written["image"] == "sample.jpg"
    assert written["pytorch_inference_ms"] == 100.0 and "pytorch_forward_ms" not in written  # no --full
