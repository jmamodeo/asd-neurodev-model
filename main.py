#!/usr/bin/env python
"""Launch the Streamlit workbench.

    python main.py
    streamlit run main.py

``python main.py`` starts Streamlit when this process is not already inside a Streamlit runtime.
``streamlit run main.py`` detects the active runtime and draws the app directly.
The single-run command-line trainer is ``python -m asd_model.main``.
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.isdir(SRC) and SRC not in sys.path:
    sys.path.insert(0, SRC)


def _in_streamlit_runtime():
    """Return True when this process is already executing inside Streamlit."""
    try:
        from streamlit.runtime import exists
    except ImportError:
        return False
    return exists()


def _launch_streamlit():
    """Start Streamlit against this file and forward any extra command-line arguments."""
    try:
        from streamlit.web.cli import main as streamlit_main
    except ImportError as error:
        raise SystemExit("streamlit is not installed. From the repository root run: pip install -e .") from error
    sys.argv = ["streamlit", "run", os.path.abspath(__file__), *sys.argv[1:]]
    raise SystemExit(streamlit_main())


def _run_app():
    """Import and draw the Streamlit workbench."""
    try:
        from app.ui import main
    except ModuleNotFoundError as error:
        if error.name not in ("app", "asd_model", "streamlit"):
            raise
        raise SystemExit(f"{error.name} is not installed. From the repository root run: pip install -e .") from error
    main()


if __name__ == "__main__":
    if _in_streamlit_runtime():
        _run_app()
    else:
        _launch_streamlit()
