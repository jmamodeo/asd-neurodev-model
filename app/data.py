"""Paths, demo-image loading, live training helpers, and cached paper-result readers.

The helpers in this module do not draw Streamlit widgets, so tests can call them directly.
"""

import gzip
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from asd_model.experiment import CONDITIONS, RELEASE_MAP_SEED_OFFSET, SHUFFLE_SEED_OFFSET
from asd_model.network_tuning import POISSON_MEAN_SCALE
from asd_model.neural_network import (
    ASD_CCL5_DELTA,
    ASD_WNT_DELTA,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SESSIONS,
    SUPPLEMENT_LEARNING_RATE,
    NeuralNetwork,
)
from asd_model.paper_analysis import CONDITION_ORDER, LN4
from asd_model.visual_input import encode_image_labels, image_to_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_IMAGE_DIR = os.path.join(ROOT, "demo_images")
BUNDLE_DIR = os.path.join(ROOT, "reproduce_data")
TABLE_DIR = os.path.join(ROOT, "tables")
PAPER_PDF = os.path.join(ROOT, "docs", "paper", "paper.pdf")
METHODS_MAP = os.path.join(ROOT, "docs", "methods_to_code.md")

DEMO_IMAGE_VECTOR_SIZE = 100
DEMO_HIDDEN_LAYERS = 4
DEMO_SESSIONS = 50
DEMO_CLASS_NAMES = ["trucks", "dogs", "cats", "cars"]
DEMO_N_CLASSES = len(DEMO_CLASS_NAMES)
MIN_POOL_SIZE = 500_000  # floats; about 2 MB at float32
POOL_WEIGHT_FACTOR = 4  # the pool holds at least this many times the number of weights of the network
PRESETS = {
    "Control": (0.0, 0.0),
    "CCL5": (0.0, ASD_CCL5_DELTA),
    "Wnt": (ASD_WNT_DELTA, 0.0),
    "Wnt + CCL5": (ASD_WNT_DELTA, ASD_CCL5_DELTA),
}  # label: (wnt_delta, ccl5_delta)
PRESET_CONDITIONS = {"Control": "control", "CCL5": "ccl5", "Wnt": "wnt", "Wnt + CCL5": "both"}
DEFAULT_PRESET = "Control"
LEARNING_RATES = [DEFAULT_LEARNING_RATE, SUPPLEMENT_LEARNING_RATE]
DIAGRAM_SHAPE_CAPTION = (
    "In Control (wnt_delta = 0), every hidden layer stays flat at the input width "
    "(the 1-to-1 sparse baseline); when wnt_delta > 0, each hidden layer grows by "
    "(1 + wnt_delta) over the previous layer, so the network flares out only when Wnt is increased."
)
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 1.x only has trapz


def demo_layer_sizes(
    wnt_delta,
    image_vector_size=DEMO_IMAGE_VECTOR_SIZE,
    hidden_layer_number=DEMO_HIDDEN_LAYERS,
    n_classes=DEMO_N_CLASSES,
):
    """Return the layer sizes of the network with the growth rule of ``NeuralNetwork.__init__``.

    Parameters
    ----------
    wnt_delta : float
        Fold change of Wnt above normal; every hidden layer is ``int(previous * wnt_delta)`` units larger.
    image_vector_size : int
        Number of input units.
    hidden_layer_number : int
        Number of hidden layers.
    n_classes : int
        Number of output units.

    Returns
    -------
    list of int
        Input size, the hidden layer sizes and the output size.
    """
    sizes = [image_vector_size]
    for _ in range(hidden_layer_number):
        sizes.append(sizes[-1] + int(sizes[-1] * wnt_delta))
    sizes.append(n_classes)
    return sizes


def demo_images_available():
    """Return True when every class folder of ``demo_images/train_subset`` and ``test_subset`` holds a PNG."""
    for subset in ("train_subset", "test_subset"):
        for name in DEMO_CLASS_NAMES:
            folder = os.path.join(DEMO_IMAGE_DIR, subset, name)
            if not os.path.isdir(folder) or not any(file.lower().endswith(".png") for file in os.listdir(folder)):
                return False
    return True


def _to_float32(image_dict):
    return {
        image_class: [vector.astype(np.float32) for vector in vectors] for image_class, vectors in image_dict.items()
    }


@st.cache_data(show_spinner=False)
def load_demo_images(image_vector_size=DEMO_IMAGE_VECTOR_SIZE):
    """Load the shipped demo images.

    Parameters
    ----------
    image_vector_size : int
        Length of each image vector.

    Returns
    -------
    train_images : dict
        Class name to list of float32 image vectors (training set).
    test_images : dict
        Class name to list of float32 image vectors (held-out set).
    labels : dict
        Class name to float32 one-hot label.
    """
    train_images = _to_float32(
        image_to_matrix(os.path.join(DEMO_IMAGE_DIR, "train_subset"), DEMO_CLASS_NAMES, image_vector_size)
    )
    test_images = _to_float32(
        image_to_matrix(os.path.join(DEMO_IMAGE_DIR, "test_subset"), DEMO_CLASS_NAMES, image_vector_size)
    )
    labels = {key: value.astype(np.float32) for key, value in encode_image_labels(train_images).items()}
    return train_images, test_images, labels


def list_demo_image_records():
    """Return one record per shipped demo PNG (path, subset, class name, file name)."""
    records = []
    for subset in ("train_subset", "test_subset"):
        for class_name in DEMO_CLASS_NAMES:
            folder = os.path.join(DEMO_IMAGE_DIR, subset, class_name)
            if not os.path.isdir(folder):
                continue
            for file_name in sorted(os.listdir(folder)):
                if file_name.lower().endswith(".png"):
                    records.append(
                        {
                            "path": os.path.join(folder, file_name),
                            "subset": subset,
                            "class_name": class_name,
                            "file_name": file_name,
                            "label": f"{subset.replace('_subset', '')} · {class_name} · {file_name}",
                        }
                    )
    return records


def image_path_to_vector(image_path, image_vector_size=DEMO_IMAGE_VECTOR_SIZE):
    """Return one demo PNG as a float32 column vector, using the same steps as ``image_to_matrix``."""
    image_matrix = cv2.imread(image_path)
    gray_matrix = cv2.cvtColor(image_matrix, cv2.COLOR_BGR2GRAY)
    side = int(image_vector_size**0.5)
    resized_matrix = cv2.resize(gray_matrix, (side, side))
    normalized_matrix = resized_matrix.astype(np.float32) / 255.0
    return normalized_matrix.flatten().reshape(-1, 1)


def demo_pool_size(layer_sizes):
    """Return the number of floats in the release-map pool for a network (a few times its weight count)."""
    n_weights = sum(layer_sizes[i] * layer_sizes[i + 1] for i in range(len(layer_sizes) - 1))
    return max(MIN_POOL_SIZE, POOL_WEIGHT_FACTOR * n_weights)


def make_demo_release_sampler(ccl5_delta, seed, pool_size=MIN_POOL_SIZE):
    """Return a release-map sampler (same signature as ``get_release_maps``) that reads windows of a small pool.

    The pool is drawn once from Poisson(100 * (1 + ccl5_delta)) / 100 as float32; each call returns one random
    window of the pool, reshaped to the shape of every weight matrix.
    """
    rng = np.random.default_rng(seed)
    pool = (rng.poisson(POISSON_MEAN_SCALE * (1 + ccl5_delta), size=pool_size) / POISSON_MEAN_SCALE).astype(np.float32)

    def sampler(layer_weights, _ccl5_delta):
        release_maps = []
        for weights in layer_weights:
            if weights.size > pool_size:
                raise ValueError("The release-map pool is smaller than a weight matrix.")
            offset = int(rng.integers(0, pool_size - weights.size + 1))
            release_maps.append(pool[offset : offset + weights.size].reshape(weights.shape))
        return release_maps

    return sampler


def area_under_training_loss(train_loss):
    """Return the area under the per-session training-loss curve (trapezoid rule, one unit per session)."""
    return float(_trapezoid(np.asarray(train_loss, dtype=float)))


def sessions_to_criterion(train_loss, threshold=LN4):
    """Return the first 1-based session whose training loss is at or below ``threshold``, or None."""
    for session, loss in enumerate(train_loss, start=1):
        if loss <= threshold:
            return session
    return None


def train_live_network(
    ccl5_delta,
    wnt_delta,
    sessions,
    learning_rate,
    seed,
    train_images,
    test_images,
    labels,
    progress=None,
):
    """Train one seeded network and return its curves together with the trained ``NeuralNetwork``.

    The initial weights use ``seed``; the shuffle order uses ``SHUFFLE_SEED_OFFSET + seed`` and the release maps
    ``RELEASE_MAP_SEED_OFFSET + seed``, so a seed gives the same result every time.
    """
    start_time = time.time()
    image_vector_size = len(next(iter(train_images.values()))[0])
    np.random.seed(seed)
    net = NeuralNetwork(
        DEMO_CLASS_NAMES, image_vector_size, DEMO_HIDDEN_LAYERS, ccl5_delta=ccl5_delta, wnt_delta=wnt_delta
    )
    net.layer_weights = [weights.astype(np.float32) for weights in net.layer_weights]
    net.layer_biases = [biases.astype(np.float32) for biases in net.layer_biases]
    net.release_map_fn = make_demo_release_sampler(
        ccl5_delta, RELEASE_MAP_SEED_OFFSET + seed, demo_pool_size(net.layer_sizes)
    )
    np.random.seed(SHUFFLE_SEED_OFFSET + seed)
    train_loss, val_loss, val_acc = [], [], []
    for session in range(sessions):
        losses, _ = net.run_session(train_images, labels, learning_rate)
        train_loss.append(float(np.mean(losses)))
        session_val_loss, session_val_acc = net.evaluate(test_images, labels, True)
        val_loss.append(float(session_val_loss))
        val_acc.append(float(session_val_acc))
        if progress is not None:
            progress(session + 1)
    result = dict(
        train_loss=train_loss,
        val_loss=val_loss,
        val_acc=val_acc,
        layer_sizes=list(net.layer_sizes),
        final_train_loss=train_loss[-1],
        final_val_loss=val_loss[-1],
        final_val_acc=val_acc[-1],
        sessions_to_criterion=sessions_to_criterion(train_loss),
        seconds=time.time() - start_time,
        wnt_delta=wnt_delta,
        ccl5_delta=ccl5_delta,
        learning_rate=learning_rate,
        seed=seed,
        sessions=sessions,
    )
    return result, net


def run_live_condition(
    ccl5_delta,
    wnt_delta,
    sessions,
    learning_rate,
    seed,
    train_images,
    test_images,
    labels,
    progress=None,
):
    """Train one seeded network and record its learning curves.

    Parameters
    ----------
    ccl5_delta, wnt_delta : float
        Fold changes of CCL5 and Wnt above normal.
    sessions : int
        Number of training sessions.
    learning_rate : float
        Learning rate.
    seed : int
        Seed of the run.
    train_images, test_images : dict
        Class name to list of image vectors.
    labels : dict
        Class name to one-hot label.
    progress : callable, optional
        Called with the number of finished sessions after each session.

    Returns
    -------
    dict
        ``train_loss``, ``val_loss`` and ``val_acc`` per session, ``layer_sizes``, ``final_train_loss``,
        ``final_val_loss``, ``final_val_acc``, ``sessions_to_criterion`` and ``seconds``.
    """
    result, _net = train_live_network(
        ccl5_delta, wnt_delta, sessions, learning_rate, seed, train_images, test_images, labels, progress
    )
    return result


def run_live_comparison(sessions, learning_rate, seed, progress=None):
    """Train the four paper conditions at the paper ASD deltas on the demo images.

    Parameters
    ----------
    sessions : int
        Number of training sessions.
    learning_rate : float
        Learning rate.
    seed : int
        Seed shared by the four conditions.
    progress : callable, optional
        Called with the fraction (0 to 1) of the work that is done.

    Returns
    -------
    results : dict
        Result of ``run_live_condition`` for each of control, ccl5, wnt and both.
    networks : dict
        Trained ``NeuralNetwork`` for each of those conditions.
    """
    train_images, test_images, labels = load_demo_images()
    results = {}
    networks = {}
    for index, condition in enumerate(CONDITION_ORDER):
        ccl5_delta, wnt_delta = CONDITIONS[condition]

        def session_progress(done, index=index):
            if progress is not None:
                progress((index + done / sessions) / len(CONDITION_ORDER))

        results[condition], networks[condition] = train_live_network(
            ccl5_delta, wnt_delta, sessions, learning_rate, seed, train_images, test_images, labels, session_progress
        )
    return results, networks


def snapshot_trained_network(net, ccl5_delta, wnt_delta, seed):
    """Return a pickle-friendly copy of a trained network for Streamlit session state.

    Nested release-map samplers are not stored; they are rebuilt from ``ccl5_delta`` and ``seed``.
    """
    return {
        "layer_sizes": list(net.layer_sizes),
        "layer_weights": [weights.copy() for weights in net.layer_weights],
        "layer_biases": [biases.copy() for biases in net.layer_biases],
        "ccl5_delta": float(ccl5_delta),
        "wnt_delta": float(wnt_delta),
        "seed": int(seed),
    }


def restore_trained_network(snapshot):
    """Rebuild a ``NeuralNetwork`` from ``snapshot_trained_network`` and reattach the demo sampler."""
    wnt_delta = snapshot["wnt_delta"]
    image_vector_size = snapshot["layer_sizes"][0]
    hidden_layer_number = len(snapshot["layer_sizes"]) - 2
    net = NeuralNetwork(
        DEMO_CLASS_NAMES,
        image_vector_size,
        hidden_layer_number,
        ccl5_delta=snapshot["ccl5_delta"],
        wnt_delta=wnt_delta,
    )
    net.layer_weights = [weights.copy() for weights in snapshot["layer_weights"]]
    net.layer_biases = [biases.copy() for biases in snapshot["layer_biases"]]
    net.layer_sizes = list(snapshot["layer_sizes"])
    net.release_map_fn = make_demo_release_sampler(
        snapshot["ccl5_delta"], RELEASE_MAP_SEED_OFFSET + snapshot["seed"], demo_pool_size(net.layer_sizes)
    )
    return net


def predict_with_network(net, image_vector, use_release_maps=True):
    """Return the predicted class name and the four softmax probabilities for one image vector."""
    output = net.feedforward(image_vector, use_release_maps)[-1].flatten()
    predicted = DEMO_CLASS_NAMES[int(np.argmax(output))]
    probabilities = {name: float(output[index]) for index, name in enumerate(DEMO_CLASS_NAMES)}
    return predicted, probabilities


def _lr_tag(learning_rate):
    return f"{learning_rate:g}"


@st.cache_data(show_spinner=False)
def load_run_bundle(learning_rate):
    """Return the shipped runs for ``learning_rate`` from ``reproduce_data/runs_lr*.json.gz``."""
    path = os.path.join(BUNDLE_DIR, f"runs_lr{_lr_tag(learning_rate)}.json.gz")
    if not os.path.exists(path):
        return []
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def load_statistics(learning_rate):
    """Return the paper statistics dictionary from ``tables/statistics_lr*.json``."""
    path = os.path.join(TABLE_DIR, f"statistics_lr{_lr_tag(learning_rate)}.json")
    with open(path) as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def load_per_run_table(learning_rate):
    """Return the per-run summary table from ``tables/per_run_lr*.csv``."""
    path = os.path.join(TABLE_DIR, f"per_run_lr{_lr_tag(learning_rate)}.csv")
    return pd.read_csv(path)


def matching_preset(wnt_delta, ccl5_delta):
    """Return the preset label that matches the current deltas, or None."""
    for label, (preset_wnt, preset_ccl5) in PRESETS.items():
        if abs(wnt_delta - preset_wnt) < 1e-12 and abs(ccl5_delta - preset_ccl5) < 1e-12:
            return label
    return None


# Keep DEFAULT_SESSIONS imported for the live-training session cap in the UI.
LIVE_SESSION_CAP = DEFAULT_SESSIONS
