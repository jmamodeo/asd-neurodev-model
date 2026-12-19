import os
import runpy
import sys
import tomllib

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.figure import Figure
from streamlit.testing.v1 import AppTest

from app.data import (
    DEFAULT_PRESET,
    DEMO_CLASS_NAMES,
    DEMO_IMAGE_VECTOR_SIZE,
    DIAGRAM_SHAPE_CAPTION,
    PRESETS,
    area_under_training_loss,
    demo_images_available,
    demo_layer_sizes,
    load_demo_images,
    load_per_run_table,
    load_run_bundle,
    load_statistics,
    make_demo_release_sampler,
    run_live_comparison,
    run_live_condition,
)
from app.diagrams import plot_network_diagram
from app.ui import TAB_LAB, TAB_PAPER
from asd_model.neural_network import ASD_CCL5_DELTA, ASD_WNT_DELTA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_PATH = os.path.join(ROOT, "main.py")
needs_images = pytest.mark.skipif(not demo_images_available(), reason="demo_images/ has no PNG files")


def new_app():
    app = AppTest.from_file(APP_PATH, default_timeout=120)
    app.run()
    return app


def listed_sizes(app):
    line = next(m.value for m in app.markdown if m.value.startswith("Layer sizes:"))
    return [int(part) for part in line.split(":")[1].split(",")]


def test_demo_layer_sizes_follow_growth_rule():
    assert demo_layer_sizes(0) == [100, 100, 100, 100, 100, 4]
    assert demo_layer_sizes(ASD_WNT_DELTA) == [100, 141, 200, 283, 401, 4]
    assert demo_layer_sizes(0.5, image_vector_size=10, hidden_layer_number=2, n_classes=3) == [10, 15, 22, 3]


def test_network_diagram_returns_figure_without_writing_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fig = plot_network_diagram(ASD_WNT_DELTA, ASD_CCL5_DELTA)
    assert isinstance(fig, Figure)
    assert list(tmp_path.iterdir()) == []


def test_area_under_training_loss():
    assert area_under_training_loss([1.0, 1.0, 1.0]) == pytest.approx(2.0)
    assert area_under_training_loss([0.0, 2.0]) == pytest.approx(1.0)


def test_release_sampler_shapes_and_float32():
    sampler = make_demo_release_sampler(ASD_CCL5_DELTA, seed=1, pool_size=5000)
    weights = [np.zeros((10, 20), dtype=np.float32), np.zeros((4, 10), dtype=np.float32)]
    maps = sampler(weights, ASD_CCL5_DELTA)
    assert [m.shape for m in maps] == [(10, 20), (4, 10)]
    assert all(m.dtype == np.float32 for m in maps)


def tiny_images():
    rng = np.random.default_rng(0)
    images = {
        name: [rng.random((DEMO_IMAGE_VECTOR_SIZE, 1)).astype(np.float32) for _ in range(3)]
        for name in DEMO_CLASS_NAMES
    }
    labels = {name: np.eye(4, dtype=np.float32)[[i]].T for i, name in enumerate(DEMO_CLASS_NAMES)}
    return images, labels


def test_run_live_condition_keys_and_repeatability():
    if demo_images_available():
        train, test, labels = load_demo_images()
    else:
        train, labels = tiny_images()
        test = train
    first = run_live_condition(ASD_CCL5_DELTA, ASD_WNT_DELTA, 1, 0.03, 3, train, test, labels)
    again = run_live_condition(ASD_CCL5_DELTA, ASD_WNT_DELTA, 1, 0.03, 3, train, test, labels)
    expected = {
        "train_loss",
        "val_loss",
        "val_acc",
        "layer_sizes",
        "final_train_loss",
        "final_val_loss",
        "final_val_acc",
        "seconds",
    }
    assert expected <= set(first)
    assert len(first["train_loss"]) == 1
    assert first["layer_sizes"] == demo_layer_sizes(ASD_WNT_DELTA)
    assert first["train_loss"] == again["train_loss"]


def test_paper_files_load_from_the_repository():
    runs = load_run_bundle(0.03)
    stats = load_statistics(0.03)
    per_run = load_per_run_table(0.03)
    assert len(runs) == 160
    assert stats["tag"] == "lr0.03"
    assert len(per_run) == 160
    assert set(per_run.data) == {"cifar3", "original"}


def test_page_opens_with_lab_tab():
    app = new_app()
    assert not app.exception
    assert app.title[0].value
    assert [tab.label for tab in app.tabs] == [TAB_LAB, TAB_PAPER]
    assert len(app.get("image")) >= 2
    assert listed_sizes(app) == demo_layer_sizes(0)


def test_default_preset_is_control():
    assert DEFAULT_PRESET == "Control"
    assert PRESETS[DEFAULT_PRESET] == (0.0, 0.0)
    app = new_app()
    assert not app.exception
    assert app.radio(key="preset").value == "Control"
    assert app.slider(key="wnt_delta").value == 0
    assert app.slider(key="ccl5_delta").value == 0
    assert listed_sizes(app) == [100, 100, 100, 100, 100, 4]
    assert listed_sizes(app) == demo_layer_sizes(0)
    captions = [item.value for item in app.caption]
    assert DIAGRAM_SHAPE_CAPTION in captions


def test_presets_set_sliders():
    app = new_app()
    assert not app.exception
    app.radio(key="preset").set_value("Wnt + CCL5").run()
    assert not app.exception
    assert app.slider(key="wnt_delta").value == pytest.approx(ASD_WNT_DELTA)
    assert app.slider(key="ccl5_delta").value == pytest.approx(ASD_CCL5_DELTA)
    assert listed_sizes(app) == demo_layer_sizes(ASD_WNT_DELTA)
    app.radio(key="preset").set_value("Control").run()
    assert app.slider(key="wnt_delta").value == 0
    assert app.slider(key="ccl5_delta").value == 0


def test_wnt_slider_grows_hidden_layers():
    app = new_app()
    assert not app.exception
    before = listed_sizes(app)
    app.slider(key="wnt_delta").set_value(ASD_WNT_DELTA).run()
    assert not app.exception
    after = listed_sizes(app)
    assert after == demo_layer_sizes(ASD_WNT_DELTA)
    assert all(a > b for a, b in zip(after[1:-1], before[1:-1]))


def test_all_tabs_render():
    app = new_app()
    assert not app.exception
    labels = [tab.label for tab in app.tabs]
    assert labels == [TAB_LAB, TAB_PAPER]
    markdown = " ".join(item.value for item in app.markdown)
    headers = " ".join(item.value for item in app.subheader)
    captions = " ".join(item.value or "" for item in app.caption)
    assert "Layer sizes:" in markdown
    assert "Training and held-out loss" in headers
    assert app.radio(key="paper_lr").value == 0.03
    assert "20 seeds" in captions


@needs_images
def test_tiny_live_run():
    app = new_app()
    app.number_input(key="sessions").set_value(2).run()
    next(b for b in app.button if b.label.startswith("Run four")).click().run()
    assert not app.exception
    assert "live_results" in app.session_state
    assert set(app.session_state["live_results"]) == {"control", "ccl5", "wnt", "both"}


@needs_images
def test_train_current_settings():
    app = new_app()
    app.number_input(key="sessions").set_value(2).run()
    next(b for b in app.button if b.label == "Train current settings").click().run()
    assert not app.exception
    assert "live_current" in app.session_state
    assert app.session_state["live_current"]["layer_sizes"] == [100, 100, 100, 100, 100, 4]


def test_main_py_puts_src_on_sys_path_and_packages_txt_lists_opencv_libs():
    src = os.path.join(ROOT, "src")
    saved_path = list(sys.path)
    try:
        sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry or os.getcwd()) != src]
        assert src not in sys.path
        runpy.run_path(APP_PATH, run_name="streamlit_cloud_path_setup")
        assert src in sys.path
    finally:
        sys.path[:] = saved_path

    packages_path = os.path.join(ROOT, "packages.txt")
    with open(packages_path, encoding="utf-8") as handle:
        packages = [line.strip() for line in handle if line.strip() and not line.lstrip().startswith("#")]
    assert "libgl1" in packages
    assert "libglib2.0-0" in packages


def test_main_py_draws_the_app_inside_streamlit(monkeypatch):
    called = {}

    def fake_main():
        called["drawn"] = True

    monkeypatch.setattr("streamlit.runtime.exists", lambda: True)
    monkeypatch.setattr("app.ui.main", fake_main)
    runpy.run_path(APP_PATH, run_name="__main__")
    assert called.get("drawn") is True


def test_python_main_launches_streamlit_and_forwards_arguments(monkeypatch):
    captured = {}

    def fake_streamlit_main():
        captured["argv"] = list(sys.argv)
        return 0

    monkeypatch.setattr("streamlit.runtime.exists", lambda: False)
    monkeypatch.setattr("streamlit.web.cli.main", fake_streamlit_main)
    monkeypatch.setattr(sys, "argv", ["main.py", "--server.port", "8599"])
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(APP_PATH, run_name="__main__")
    assert exited.value.code == 0
    assert captured["argv"][0] == "streamlit"
    assert captured["argv"][1] == "run"
    assert captured["argv"][2].endswith("main.py")
    assert captured["argv"][3:] == ["--server.port", "8599"]


def test_static_serving_enabled_in_streamlit_config():
    config_path = os.path.join(ROOT, ".streamlit", "config.toml")
    with open(config_path, "rb") as handle:
        config = tomllib.load(handle)
    assert config["server"]["enableStaticServing"] is True


def test_streamlit_config_does_not_hardcode_headless_false():
    config_path = os.path.join(ROOT, ".streamlit", "config.toml")
    with open(config_path, "rb") as handle:
        config = tomllib.load(handle)
    assert config.get("server", {}).get("headless") is not False


def test_static_paper_pdf_matches_docs_paper_byte_for_byte():
    source = os.path.join(ROOT, "docs", "paper", "paper.pdf")
    served = os.path.join(ROOT, "static", "paper.pdf")
    assert os.path.isfile(source)
    assert os.path.isfile(served)
    with open(served, "rb") as served_file, open(source, "rb") as source_file:
        assert served_file.read() == source_file.read()


def test_read_paper_link_button():
    app = new_app()
    assert not app.exception
    buttons = [button for button in app.link_button if button.label == "Read paper"]
    assert len(buttons) == 1
    assert buttons[0].url == "app/static/paper.pdf"
    assert not any(button.label == "Open paper (PDF)" for button in app.link_button)
    assert not any(button.label == "Download paper.pdf" for button in app.download_button)
    assert "Model & Paper" not in [tab.label for tab in app.tabs]


@needs_images
def test_live_comparison_returns_four_conditions():
    results, networks = run_live_comparison(1, 0.03, 0)
    assert set(results) == {"control", "ccl5", "wnt", "both"}
    assert set(networks) == set(results)
    assert results["control"]["layer_sizes"] == [100, 100, 100, 100, 100, 4]
