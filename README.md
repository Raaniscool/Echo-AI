# ECHO-AI

**ECHO** is an experimental project exploring a continuously stateful neural architecture. The first prototype is a byte-level recurrent neural field for English text, combining recurrent state with learned concept slots and adaptive relationships.

## Status

Neural Field v0.1 and a parameter-matched plain byte-level GRU comparison baseline are implemented. Two five-seed, paired comparisons have completed on public-domain fiction by different authors and in different genres. ECHO achieved about 9.27% lower mean held-out byte loss on Alice and 9.47% lower on The Wonderful Wizard of Oz; all five seeds favored ECHO on both books. ECHO trained about 3.9 times slower in these runs. This is encouraging preliminary evidence, not proof of general superiority or human-like understanding. See the detailed reports in the research folder.

## Local desktop workbench

The project includes a local PC dashboard for chatting with trained checkpoints, training each architecture, and managing saved models. It runs on your computer and does not use an API key.

### Windows setup

Install Python 3.10 or newer, open a terminal in the repository folder, then run:

~~~powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dashboard,test]"
python -m streamlit run app.py
~~~

The dashboard opens in your browser at a local address, usually http://localhost:8501. Keep the terminal open while using it. To stop the dashboard, press Ctrl+C in that terminal.

### Using the dashboard

- **Chat:** choose a saved ECHO, GRU, or ablation checkpoint and provide a prompt.
- **Train:** upload a UTF-8 .txt corpus or paste text, choose an architecture and training settings, and start a local training run. You can continue from a previous checkpoint.
- **Models:** view and delete saved checkpoints.
- **Research:** view the existing benchmark reference results.

Checkpoints are saved under checkpoints/dashboard/ and are not uploaded to GitHub. The default run is intentionally small; increase training steps gradually and monitor validation loss.

**Important:** ECHO and the GRU are byte-level next-text predictors, not instruction-tuned chat assistants. The chat screen performs prompt continuation. They may produce incoherent, repetitive, or unrelated text, especially before substantial training. Lower validation loss measures better next-byte prediction on held-out text, not understanding or conversational ability.

## Command-line quick start

Create an environment and install the core package:

~~~bash
python -m venv .venv
pip install -e ".[test]"
pytest
~~~

Train ECHO:

~~~bash
echo-train path/to/english.txt --steps 100 --checkpoint checkpoints/echo-v0.1.pt
~~~

Compare ECHO with the GRU baseline:

~~~bash
echo-compare train.txt --validation-file validation.txt --seeds 101,202,303,404,505 --steps 250 --batch-size 8 --sequence-length 64 --output results/five-seed.json
~~~

Prepare the two public-domain corpora locally:

~~~bash
python scripts/prepare_gutenberg.py --output-dir data/alice --validation-chapters 2
python scripts/prepare_oz.py --output-dir data/oz --validation-chapters 5
~~~

The corpus scripts download texts at runtime. GitHub Actions runs tests, five-seed comparisons, component ablations, and concept-slot probes on Alice and Oz, then runs frozen linguistic probes on Alice, Oz, and Darwin. JSON reports and source metadata are uploaded as a workflow artifact.

## Project layout

- src/echo/model.py — recurrent neural field and concept activations.
- src/echo/baseline.py — conventional byte-level GRU baseline.
- src/echo/data.py — UTF-8 byte encoding and next-byte batch sampling.
- src/echo/train.py — ECHO training and checkpoint utilities.
- src/echo/workbench.py — local training, checkpoint, evaluation, and generation helpers.
- src/echo/dashboard.py and app.py — local PC dashboard.
- src/echo/experiment.py — shared training, held-out evaluation, and comparison CLI.
- src/echo/ablation.py — paired component ablations and CLI.
- src/echo/probe.py — held-out concept-slot diagnostics.
- src/echo/linguistic_probe.py — frozen linear probes for next-byte surface categories.
- scripts/ — public-domain corpus preparation.
- tests/ — model, data, training, comparison, ablation, and probe tests.
- research/ — architecture, experiment plans, and recorded results.

## Important limitations

- Concept slots are learned latent vectors, not guaranteed human-interpretable concepts.
- The first version has a fixed maximum number of slots; automatic node creation, merging, and pruning are not implemented.
- The objective is next-byte prediction. Curiosity, semantic understanding, and autonomous experimentation are future research questions, not current capabilities.
- Text-only training does not ground language in physical experience.
- Two books are still a very small benchmark. Results must be replicated on more authors, genres, and independently sourced corpora.
