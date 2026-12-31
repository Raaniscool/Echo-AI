# Local dashboard quick start

The dashboard is a local Streamlit application. It runs on the user's PC and uses the ECHO-AI PyTorch models directly. No hosted inference service or API key is involved.

## Windows

~~~powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dashboard,test]"
python -m streamlit run app.py
~~~

Open the local URL printed in the terminal. Leave the terminal running while using the dashboard.

## Screens

- Chat: prompt-continuation interface for any saved checkpoint.
- Train: upload or paste a UTF-8 corpus, choose the architecture and hyperparameters, optionally resume from a compatible checkpoint, then save locally.
- Models: inspect and delete saved checkpoints.
- Research: quick view of the recorded benchmark results.

Model checkpoints are stored in checkpoints/dashboard/. The directory is ignored by Git.

## Model behavior

ECHO and its GRU comparison are next-byte language models. They are not instruction-tuned assistants. Chat is therefore text continuation conditioned on the conversation transcript, not reliable question answering. Training loss and validation loss are byte-level cross-entropy metrics, not intelligence scores.
