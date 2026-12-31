# ECHO-AI

ECHO is an experimental project exploring a continuously stateful neural architecture. The first prototype is a byte-level recurrent neural field for English text, combining recurrent state with learned concept slots and adaptive relationships.

## Windows desktop application

ECHO-AI has a native Windows desktop interface built with Python's built-in Tkinter toolkit. The packaged executable runs the PyTorch models locally. You do not need Streamlit, a browser, Python, or an API key to use the executable.

### Download the executable

Open the [Windows executable build workflow](https://github.com/Raaniscool/Echo-AI/actions/workflows/build-windows.yml), select the newest successful run, and download the ECHO-AI-Windows artifact. Extract it and run ECHO-AI.exe.

The executable saves model checkpoints under %LOCALAPPDATA%\ECHO-AI\checkpoints, so your models remain separate from the application.

### Desktop screens

- Chat: select a saved checkpoint and generate a text continuation.
- Train: choose a UTF-8 text file, architecture, and training settings. Training runs locally and saves a checkpoint.
- Models: inspect, select, and delete saved checkpoints.
- Research: inspect the recorded ECHO vs GRU benchmark results.

The application includes ECHO, the GRU baseline, ECHO without relationship message passing, and ECHO without concept slots.

### Important model limitation

These are byte-level next-text predictors, not instruction-tuned assistants. The Chat tab performs prompt continuation rather than reliable question answering. The models may produce incoherent or repetitive output, especially before substantial training. Validation cross-entropy measures next-byte prediction, not intelligence or understanding.

## Development setup

For running tests or modifying the Python source:

~~~bash
python -m venv .venv
pip install -e ".[test]"
pytest
python desktop_entry.py
~~~

## Research status

Two five-seed, paired comparisons have completed on public-domain fiction by different authors and genres. ECHO achieved about 9.27% lower mean held-out byte loss on Alice and 9.47% lower on The Wonderful Wizard of Oz; all five seeds favored ECHO on both books. ECHO trained about 3.9 times slower in these runs. This is preliminary evidence, not proof of general superiority or human-like understanding. See the research folder for detailed reports.

## Project layout

- src/echo/model.py — recurrent neural field and concept activations.
- src/echo/baseline.py — conventional byte-level GRU baseline.
- src/echo/data.py — UTF-8 byte encoding and next-byte batch sampling.
- src/echo/train.py — ECHO training and checkpoint utilities.
- src/echo/workbench.py — local training, checkpoint, evaluation, and generation helpers.
- src/echo/desktop.py — native Windows desktop interface.
- desktop_entry.py — PyInstaller entry point.
- src/echo/experiment.py — shared training, held-out evaluation, and comparison CLI.
- src/echo/ablation.py — paired component ablations and CLI.
- src/echo/probe.py — held-out concept-slot diagnostics.
- src/echo/linguistic_probe.py — frozen linear probes for next-byte surface categories.
- scripts/ — public-domain corpus preparation.
- tests/ — automated model and research tests.
- research/ — architecture, experiment plans, and recorded results.
