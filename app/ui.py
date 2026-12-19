"""Streamlit workbench: live network lab, paper results, and the model/paper overview.

Started from the repository root with ``python main.py`` or ``streamlit run main.py``.
"""

import os

import pandas as pd
import streamlit as st

from app.data import (
    DEFAULT_PRESET,
    DEMO_HIDDEN_LAYERS,
    DEMO_IMAGE_VECTOR_SIZE,
    DEMO_SESSIONS,
    DIAGRAM_SHAPE_CAPTION,
    LEARNING_RATES,
    LIVE_SESSION_CAP,
    PAPER_PDF,
    PRESET_CONDITIONS,
    PRESETS,
    demo_images_available,
    demo_layer_sizes,
    image_path_to_vector,
    list_demo_image_records,
    load_demo_images,
    matching_preset,
    predict_with_network,
    restore_trained_network,
    run_live_comparison,
    snapshot_trained_network,
    train_live_network,
)
from app.diagrams import plot_network_diagram, plot_release_histogram
from app.paper_results import (
    anova_table,
    interaction_summary,
    observed_additive_estimates,
    paper_bundle,
    per_run_display_table,
    runs_for_image_set,
    summary_from_statistics,
)
from app.plots import (
    live_metrics_table,
    plot_live_comparison_grid,
    plot_live_loss_curves,
    plot_observed_vs_additive,
    plot_paper_loss_curves,
    plot_paper_sessions_to_criterion,
)
from asd_model.experiment import CONDITIONS
from asd_model.neural_network import ASD_CCL5_DELTA, ASD_WNT_DELTA, DEFAULT_LEARNING_RATE, SUPPLEMENT_LEARNING_RATE
from asd_model.paper_analysis import IMAGE_SET_LABELS, LN4

TAB_LAB = "Live Model & Network Lab"
TAB_PAPER = "Paper Results (20-Seed Benchmark)"
TAB_MODEL = "Model & Paper"
PAPER_PDF_URL = "app/static/paper.pdf"
METHODS_TO_CODE_URL = "https://github.com/jmamodeo/asd-neurodev-model/blob/main/docs/methods_to_code.md"

PAGE_CSS = """
<style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2.4rem; max-width: 1280px;}
    h1 {letter-spacing: -0.02em; font-weight: 650;}
    h2, h3 {letter-spacing: -0.01em;}
    div[data-testid="stMetric"] {
        background: #F4F6F8;
        border: 1px solid #E3E7EC;
        border-radius: 10px;
        padding: 0.65rem 0.8rem;
    }
    .hero-kicker {
        color: #1F4E79;
        font-size: 0.82rem;
        font-weight: 650;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.15rem;
    }
    .hero-copy {color: #3D4A57; font-size: 1.02rem; line-height: 1.45; margin-bottom: 0.4rem;}
</style>
"""


def _show(fig):
    st.pyplot(fig, clear_figure=True)


def _apply_preset():
    wnt_delta, ccl5_delta = PRESETS[st.session_state["preset"]]
    st.session_state["wnt_delta"] = wnt_delta
    st.session_state["ccl5_delta"] = ccl5_delta


def _ensure_defaults():
    st.session_state.setdefault("preset", DEFAULT_PRESET)
    st.session_state.setdefault("wnt_delta", PRESETS[DEFAULT_PRESET][0])
    st.session_state.setdefault("ccl5_delta", PRESETS[DEFAULT_PRESET][1])
    st.session_state.setdefault("live_lr", DEFAULT_LEARNING_RATE)
    st.session_state.setdefault("sessions", DEMO_SESSIONS)
    st.session_state.setdefault("seed", 0)


def _sidebar():
    with st.sidebar:
        st.header("Experiment controls")
        st.caption("These settings drive the live lab. Paper results stay at the published ASD deltas.")
        st.radio("Preset", list(PRESETS), key="preset", on_change=_apply_preset)
        wnt_delta = st.slider("Wnt delta", 0.0, 1.0, step=0.00001, format="%.5f", key="wnt_delta")
        st.caption(f"ASD = {ASD_WNT_DELTA}")
        ccl5_delta = st.slider("CCL5 delta", 0.0, 1.0, step=0.00001, format="%.5f", key="ccl5_delta")
        st.caption(f"ASD = {ASD_CCL5_DELTA}")
        st.subheader("Live training")
        learning_rate = st.radio("Learning rate", LEARNING_RATES, key="live_lr", horizontal=True)
        if learning_rate == SUPPLEMENT_LEARNING_RATE:
            st.caption("0.1 is the paper supplement and can be unstable.")
        sessions = st.number_input("Sessions", min_value=2, max_value=LIVE_SESSION_CAP, step=1, key="sessions")
        seed = st.number_input("Seed", min_value=0, step=1, key="seed")
        matched = matching_preset(wnt_delta, ccl5_delta)
        if matched is None:
            st.caption("Custom deltas: the live network uses the slider values.")
        else:
            st.caption(f"Current preset: {matched}.")
    return wnt_delta, ccl5_delta, float(learning_rate), int(sessions), int(seed)


def _layer_summary(wnt_delta):
    sizes = demo_layer_sizes(wnt_delta)
    synapses = sum(sizes[i] * sizes[i + 1] for i in range(len(sizes) - 1))
    st.markdown("Layer sizes: " + ", ".join(str(size) for size in sizes))
    st.markdown(f"Hidden synapses: {synapses:,}")
    return sizes


def _lab_tab(wnt_delta, ccl5_delta, learning_rate, sessions, seed, images_ready):
    st.subheader("Network architecture")
    st.caption("The diagram redraws with the Wnt and CCL5 sliders. Nothing is trained until you start a run.")
    _show(plot_network_diagram(wnt_delta, ccl5_delta))
    st.caption(DIAGRAM_SHAPE_CAPTION)
    _layer_summary(wnt_delta)

    left, right = st.columns((1.15, 1))
    with left:
        st.subheader("CCL5 release maps")
        st.caption(
            "Each synapse draws a gain from Poisson(100 × (1 + ccl5_delta)) / 100. "
            "Control maps are centered on 1.00; the ASD CCL5 value is centered on 1.40467."
        )
        _show(plot_release_histogram(ccl5_delta))
    with right:
        st.subheader("What the live network is")
        st.markdown(
            f"- Input width **{DEMO_IMAGE_VECTOR_SIZE}** (10 × 10 grayscale), "
            f"**{DEMO_HIDDEN_LAYERS}** hidden layers, 4-class softmax.\n"
            "- Training uses the 24 CIFAR-10 images in `demo_images/` "
            "(3 train + 3 test images per class).\n"
            "- This is an illustration of the mechanism. The paper's 900-wide, 100-session, "
            "20-seed runs are on the **Paper Results** tab.\n"
            f"- Chance-level cross-entropy is ln 4 = {LN4:.2f}; chance accuracy is 25%."
        )

    st.subheader("Live training")
    if not images_ready:
        st.error("The demo images are missing. Add the PNG files to demo_images/ (see demo_images/README.md).")
    train_col, compare_col = st.columns(2)
    train_clicked = train_col.button("Train current settings", type="primary", disabled=not images_ready)
    compare_clicked = compare_col.button("Run four conditions", disabled=not images_ready)

    if train_clicked:
        bar = st.progress(0.0)
        with st.spinner("Training the current network..."):
            train_images, test_images, labels = load_demo_images()

            def session_progress(done):
                bar.progress(done / sessions)

            result, net = train_live_network(
                ccl5_delta,
                wnt_delta,
                sessions,
                learning_rate,
                seed,
                train_images,
                test_images,
                labels,
                session_progress,
            )
        bar.empty()
        st.session_state["live_current"] = result
        st.session_state["live_net"] = snapshot_trained_network(net, ccl5_delta, wnt_delta, seed)
        st.session_state["live_current_settings"] = (wnt_delta, ccl5_delta, sessions, learning_rate, seed)

    if compare_clicked:
        bar = st.progress(0.0)
        with st.spinner("Training four networks..."):
            results, networks = run_live_comparison(sessions, learning_rate, seed, bar.progress)
        bar.empty()
        st.session_state["live_results"] = results
        st.session_state["live_settings"] = (sessions, learning_rate, seed)
        highlight = PRESET_CONDITIONS.get(matching_preset(wnt_delta, ccl5_delta), "control")
        highlight_ccl5, highlight_wnt = CONDITIONS[highlight]
        st.session_state["live_net"] = snapshot_trained_network(
            networks[highlight], highlight_ccl5, highlight_wnt, seed
        )
        st.session_state["live_current"] = results[highlight]

    current = st.session_state.get("live_current")
    comparison = st.session_state.get("live_results")
    if current:
        criterion = current.get("sessions_to_criterion")
        metrics = st.columns(5)
        metrics[0].metric("Final training loss", f"{current['final_train_loss']:.3f}")
        metrics[1].metric("Held-out loss", f"{current['final_val_loss']:.3f}")
        metrics[2].metric("Held-out accuracy", f"{current['final_val_acc']:.1f}%")
        metrics[3].metric(
            "Sessions to ln 4",
            "—" if criterion is None else str(criterion),
            help="First session whose training loss is at or below ln 4. A dash means it was not reached.",
        )
        metrics[4].metric("Runtime", f"{current['seconds']:.1f} s")
        curve_payload = {"current": current}
        if comparison:
            curve_payload = comparison
            sessions_done, rate_done, seed_done = st.session_state["live_settings"]
            st.caption(
                f"Four-condition comparison: {sessions_done} sessions, learning rate {rate_done:g}, seed {seed_done}."
            )
            _show(plot_live_loss_curves(curve_payload))
            _show(plot_live_comparison_grid(curve_payload))
            st.dataframe(live_metrics_table(curve_payload), hide_index=True)
        else:
            settings = st.session_state.get("live_current_settings")
            if settings:
                st.caption(
                    f"Last single run: Wnt {settings[0]:g}, CCL5 {settings[1]:g}, "
                    f"{settings[2]} sessions, learning rate {settings[3]:g}, seed {settings[4]}."
                )
            _show(plot_live_loss_curves(curve_payload))
    else:
        st.info("Train the current settings, or run the four paper conditions, to see loss curves and metrics.")

    _inspector(images_ready)


def _inspector(images_ready):
    st.subheader("CIFAR-10 sample inspector")
    st.caption(
        "Inspect one of the 24 bundled images. After a live run, the trained network reports a class prediction. "
        "Held-out accuracy stays near chance because each class has only three training images."
    )
    if not images_ready:
        return
    records = list_demo_image_records()
    labels = [record["label"] for record in records]
    choice = st.selectbox("Sample image", labels, key="inspector_image")
    record = next(item for item in records if item["label"] == choice)
    image_col, pred_col = st.columns((1, 1.3))
    with image_col:
        st.image(record["path"], caption=f"True class: {record['class_name']}", width=220)
        st.caption("Shown at native CIFAR-10 resolution; the network sees a 10 × 10 grayscale vector.")
    snapshot = st.session_state.get("live_net")
    with pred_col:
        if snapshot is None:
            st.info("Train a network to see its prediction for this image.")
            return
        net = restore_trained_network(snapshot)
        vector = image_path_to_vector(record["path"])
        predicted, probabilities = predict_with_network(net, vector)
        st.metric("Predicted class", predicted)
        if predicted == record["class_name"]:
            st.success("The highest-probability class matches the image label.")
        else:
            st.warning("The highest-probability class does not match the image label.")
        prob_table = pd.DataFrame(
            {"Class": list(probabilities), "Probability": [round(value, 3) for value in probabilities.values()]}
        )
        st.dataframe(prob_table, hide_index=True)
        st.bar_chart(prob_table.set_index("Class"))


def _paper_tab(highlight):
    st.caption(
        "Loaded from `reproduce_data/runs_lr*.json.gz`, `tables/statistics_lr*.json` and `tables/per_run_lr*.csv`: "
        "20 seeds, 900-wide input, 100 sessions per network."
    )
    left, right = st.columns(2)
    learning_rate = left.radio("Learning rate", LEARNING_RATES, horizontal=True, key="paper_lr")
    image_set = right.radio(
        "Image set",
        ("cifar3", "original"),
        format_func=IMAGE_SET_LABELS.get,
        horizontal=True,
        key="paper_set",
    )
    if learning_rate == SUPPLEMENT_LEARNING_RATE:
        st.caption("A learning rate of 0.1 can make the network unstable; it is the paper's supplementary setting.")
    bundle = paper_bundle(learning_rate)
    runs = bundle["runs"]
    if not runs_for_image_set(runs, image_set):
        st.warning("No bundled results for this choice.")
        return

    st.subheader("Training and held-out loss")
    _show(plot_paper_loss_curves(runs, image_set, highlight))
    st.dataframe(summary_from_statistics(bundle["statistics"], image_set), hide_index=True)

    curve_col, criterion_col = st.columns(2)
    with curve_col:
        st.subheader("Sessions to criterion")
        st.caption("Fraction of the 20 networks whose training loss has reached ln 4 by each session.")
        _show(plot_paper_sessions_to_criterion(runs, image_set, highlight))
    with criterion_col:
        st.subheader("Release-map distributions")
        st.caption("Same sampling rule as Figure 2: control versus the ASD CCL5 fold change.")
        _show(plot_release_histogram(ASD_CCL5_DELTA, seed=1, n_samples=20_000))

    st.subheader("Observed vs additive Wnt × CCL5 interaction")
    measure = st.radio(
        "Measure",
        ("auc", "final_loss"),
        format_func=lambda name: {
            "auc": "AUC (mean training loss)",
            "final_loss": "Final training loss",
        }[name],
        horizontal=True,
        key="paper_measure",
    )
    estimates = observed_additive_estimates(bundle["per_run"], image_set, measure)
    interaction = estimates["interaction"]
    interaction_stats = interaction_summary(bundle["statistics"], image_set)
    metric_cols = st.columns(4)
    metric_cols[0].metric("Observed − additive", f"{interaction[0]:+.2f}")
    metric_cols[1].metric("95% CI", f"[{interaction[1]:+.2f}, {interaction[2]:+.2f}]")
    metric_cols[2].metric("ANOVA interaction p", f"{interaction_stats['anova_p']:.2e}")
    metric_cols[3].metric("Permutation p", f"{interaction_stats['perm_p']:.2f}")
    ylabel = "AUC (mean training loss)" if measure == "auc" else "Final training loss"
    _show(plot_observed_vs_additive(estimates, ylabel))
    st.caption(
        "The additive prediction is CCL5 + Wnt − control. A positive observed-minus-additive difference means "
        "the two perturbations together slowed learning more than the sum of their separate effects."
    )
    st.dataframe(anova_table(bundle["statistics"], image_set, "auc"), hide_index=True)

    st.subheader("Per-run summary statistics")
    st.dataframe(per_run_display_table(bundle["per_run"], image_set), hide_index=True, height=320)


def _model_tab():
    st.subheader("Wnt / mTOR–CCL5 mechanism")
    st.markdown(
        "ASD is associated with elevated Wnt signaling and with mTOR-driven CCL5 release. In this model, "
        "Wnt is a layer-growth rule that adds units and connections; CCL5 is a stochastic synaptic gain "
        "applied to every weight. Both perturbations slow the fall of training loss, and together they slow "
        "it more than the sum of their separate effects. Held-out accuracy stays near chance because each "
        "image set has only three training and three test images per class, so the result is about learning "
        "speed rather than classification."
    )
    st.subheader("Equations")
    st.markdown(
        """
- **Visual input.** Each image is converted to grayscale, resized to a square of side `sqrt(n)`, scaled to
  `[0, 1]`, and flattened to a vector of length `n` (`n = 900` in the paper; `n = 100` in the live lab).
- **Wnt layer growth.** Hidden layers start equal to the input width. With fold change `wnt_delta`,
  `n_next = n_prev + int(n_prev * wnt_delta)`. Control (`wnt_delta = 0`) keeps every hidden layer at the
  input width. The paper's ASD value is `wnt_delta = 0.41859`.
- **CCL5 release maps.** For every weight matrix, a release map `M` is drawn independently on each pass:
  `M_ij = Poisson(100 * (1 + ccl5_delta)) / 100`. Effective weights are `W * M`. The paper's ASD value is
  `ccl5_delta = 0.40467`.
- **Forward pass.** Hidden units use a sigmoid; the output is a softmax over four classes.
- **Loss.** Cross-entropy between the softmax output and the one-hot label. Gradients are clipped to a global
  norm of 1.0. The default learning rate is 0.03.
        """
    )
    st.subheader("Methods-to-code map")
    st.markdown(
        f"""
| Step | Code |
|---|---|
| Image loading and one-hot labels | `src/asd_model/visual_input.py` |
| Layer sizes, Wnt growth, training and testing | `src/asd_model/neural_network.py` |
| Release maps, sigmoid, softmax | `src/asd_model/network_tuning.py` |
| Loss plot and spreadsheet for one CLI run | `src/asd_model/loss_outputs.py` |
| One seeded paper run | `src/asd_model/experiment.py` |
| Statistics, tables, Figures 3–6 and S1–S3 | `src/asd_model/paper_analysis.py` |
| Figures 1 and 2 | `src/asd_model/model_figures.py` |
| Re-create every paper figure and table | `python reproduce.py` |
| Full map | [`docs/methods_to_code.md`]({METHODS_TO_CODE_URL}) |
        """
    )
    st.subheader("How to run the model")
    st.markdown(
        f"""
- **This app:** `python main.py` or `streamlit run main.py`
- **One network from the command line:** `python -m asd_model.main`
  with optional `--learning-rate`, `--sessions`, `--wnt-delta` and `--ccl5-delta`
  (needs images in `image_set/`; see the README)
- **Full paper reproduction:** `python reproduce.py` (re-analyzes the shipped 20-seed runs in about 30 seconds)
- **Paper PDF:** [paper.pdf]({PAPER_PDF_URL})
        """
    )
    with st.container(horizontal=True):
        st.link_button("Open paper (PDF)", PAPER_PDF_URL)
        if os.path.exists(PAPER_PDF):
            with open(PAPER_PDF, "rb") as handle:
                st.download_button("Download paper.pdf", handle, file_name="paper.pdf", mime="application/pdf")
    st.caption(
        "Marri & Amodeo (2023). Modeling the effects of the Wnt and mTOR signaling pathways on ASD-impacted "
        "visual processing using neural networks to reflect population dynamics."
    )


def main():
    """Draw the workbench."""
    st.set_page_config(
        page_title="ASD Neurodevelopment Model",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    _ensure_defaults()
    st.markdown('<div class="hero-kicker">Scientific workbench</div>', unsafe_allow_html=True)
    st.title("ASD Neurodevelopment Model")
    st.markdown(
        '<p class="hero-copy">Elevated Wnt grows the hidden layers; elevated CCL5 scales every weight by a '
        "stochastic release map. Both can slow learning in a visual classifier. The live lab is a smaller "
        "illustration; the paper tab shows the published 20-seed results.</p>",
        unsafe_allow_html=True,
    )
    st.link_button("Open paper (PDF)", PAPER_PDF_URL)
    wnt_delta, ccl5_delta, learning_rate, sessions, seed = _sidebar()
    highlight = PRESET_CONDITIONS.get(matching_preset(wnt_delta, ccl5_delta))
    lab, paper, model = st.tabs([TAB_LAB, TAB_PAPER, TAB_MODEL])
    with lab:
        _lab_tab(wnt_delta, ccl5_delta, learning_rate, sessions, seed, demo_images_available())
    with paper:
        _paper_tab(highlight)
    with model:
        _model_tab()
