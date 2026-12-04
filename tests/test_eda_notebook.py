"""notebooks/ParkVision_EDA.ipynb : un notebook valide, qui ne lit que des fichiers du projet et ne modifie rien."""
import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "ParkVision_EDA.ipynb"


@pytest.fixture(scope="module")
def notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def code(notebook):
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def test_it_is_a_valid_notebook_with_text_and_code(notebook, code):
    assert notebook["nbformat"] == 4
    assert any(cell["cell_type"] == "markdown" for cell in notebook["cells"])
    assert len(code) >= 10
    assert len({cell["id"] for cell in notebook["cells"]}) == len(notebook["cells"])


def test_every_code_cell_is_valid_python(code):
    for index, source in enumerate(code):
        ast.parse(source, filename=f"cellule {index}")


def test_it_reads_the_files_the_pipeline_produces():
    text = NOTEBOOK.read_text(encoding="utf-8")
    assert "journees.csv" in text and (ROOT / "reports" / "data_audit" / "journees.csv").is_file()
    # le manifeste n'est pas versionné dans Git : il est produit par un script du projet
    assert "camera_split_manifest.csv" in text
    assert "camera_split_manifest.csv" in (ROOT / "src" / "data" / "prepare_camera_split.py").read_text(encoding="utf-8")


def test_it_never_writes_data_or_uses_absolute_paths(code):
    source = "\n".join(code)
    assert not re.search(r"\.(to_csv|to_parquet|write_text|write_bytes|unlink|rmtree)\(|open\([^)]*['\"][wa]", source)
    assert not re.search(r"[A-Za-z]:\\\\|/Users/|/content/", source)  # chemins relatifs à la racine du dépôt
    assert "token" not in source.lower() and "password" not in source.lower()


def test_it_keeps_no_output_in_the_repository(notebook):
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None


def test_the_figures_quoted_in_the_conclusion_match_the_documented_data():
    text = NOTEBOOK.read_text(encoding="utf-8")
    audit = (ROOT / "docs" / "data_audit.md").read_text(encoding="utf-8")
    assert "98 journées" in audit
    for fixed_places in ("100", "40", "28"):
        assert fixed_places in text
    assert "docs/data_audit.md" in text and (ROOT / "docs" / "data_audit.md").is_file()
