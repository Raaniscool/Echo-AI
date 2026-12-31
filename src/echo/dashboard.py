"""Streamlit UI for the local ECHO-AI desktop workbench."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import torch

from .workbench import (
    MODEL_LABELS,
    build_model,
    generate_text,
    load_workbench_checkpoint,
    save_workbench_checkpoint,
    split_training_text,
    train_workbench_model,
)

CHECKPOINT_DIR = Path.cwd() / "checkpoints" / "dashboard"


def _checkpoints() -> list[Path]:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda item: item.stat().st_mtime, reverse=True)


def _checkpoint_info(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format_version") == 1:
        kind = "echo"
    else:
        kind = payload.get("model_kind", "unknown")
    return {
        "path": path,
        "kind": kind,
        "label": MODEL_LABELS.get(kind, kind),
        "step": int(payload.get("step", 0)),
        "metrics": payload.get("metrics") or {},
        "source": payload.get("source_label", ""),
        "created": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
    }


def _device_choice(choice: str) -> str:
    if choice in ("CUDA if available", "Auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cpu"


def _chat_page(st) -> None:
    st.title("Chat with your models")
    st.caption("Prompt-completion mode. These models predict the next byte; they have not been instruction-tuned to behave like ChatGPT.")
    checkpoints = _checkpoints()
    if not checkpoints:
        st.info("No trained checkpoints yet. Open Train and run your first training session.")
        return
    records = [_checkpoint_info(path) for path in checkpoints]
    labels = {
        f"{item['label']} · {item['step']:,} steps · {item['created']}": str(item["path"])
        for item in records
    }
    selected_label = st.selectbox("Model", list(labels.keys()))
    selected_path = Path(labels[selected_label])
    selected_info = _checkpoint_info(selected_path)
    col1, col2, col3 = st.columns(3)
    col1.metric("Architecture", selected_info["label"].split(" · ")[0])
    col2.metric("Training steps", f"{selected_info['step']:,}")
    col3.metric("Device", "CUDA" if torch.cuda.is_available() else "CPU")
    st.divider()

    if "echo_chat_history" not in st.session_state:
        st.session_state.echo_chat_history = []
    if st.button("Clear chat"):
        st.session_state.echo_chat_history = []
        st.rerun()

    for turn in st.session_state.echo_chat_history:
        with st.chat_message("user"):
            st.markdown(turn["user"])
        with st.chat_message("assistant"):
            st.markdown(turn["assistant"])

    user_text = st.chat_input("Write a prompt or a message...")
    if user_text:
        history = st.session_state.echo_chat_history[-4:]
        prompt_parts = []
        for item in history:
            prompt_parts.append(f"User: {item['user']}\nModel: {item['assistant']}")
        prompt_parts.append(f"User: {user_text}\nModel:")
        prompt = "\n\n".join(prompt_parts)
        with st.chat_message("user"):
            st.markdown(user_text)
        with st.chat_message("assistant"):
            with st.spinner("Generating..."):
                try:
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    model, _ = load_workbench_checkpoint(selected_path, device=device)
                    answer = generate_text(
                        model,
                        prompt,
                        max_new_bytes=st.session_state.get("echo_generation_length", 180),
                        temperature=st.session_state.get("echo_temperature", 0.8),
                        top_k=st.session_state.get("echo_top_k", 24),
                    )
                    st.markdown(answer if answer.strip() else "…")
                    st.session_state.echo_chat_history.append(
                        {"user": user_text, "assistant": answer}
                    )
                except Exception as exc:
                    st.error(f"Generation failed: {exc}")
    with st.expander("Generation settings"):
        st.session_state.echo_generation_length = st.slider(
            "New bytes", 32, 512, st.session_state.get("echo_generation_length", 180), 16
        )
        st.session_state.echo_temperature = st.slider(
            "Temperature", 0.1, 1.5, float(st.session_state.get("echo_temperature", 0.8)), 0.05
        )
        st.session_state.echo_top_k = st.slider(
            "Top-k sampling", 1, 100, int(st.session_state.get("echo_top_k", 24))
        )


def _train_page(st) -> None:
    st.title("Train a model")
    st.caption("Training runs on this PC. Checkpoints are saved locally in checkpoints/dashboard.")
    left, right = st.columns([1.1, 0.9])
    with left:
        model_kind = st.selectbox(
            "Architecture",
            list(MODEL_LABELS.keys()),
            format_func=lambda key: MODEL_LABELS[key],
        )
        options = ["Start from fresh weights"]
        matching = []
        for path in _checkpoints():
            try:
                info = _checkpoint_info(path)
                if info["kind"] == model_kind:
                    matching.append(path)
                    options.append(f"{path.name} · step {info['step']:,}")
            except Exception:
                continue
        resume_choice = st.selectbox("Starting weights", options)
        resume_path = matching[options.index(resume_choice) - 1] if resume_choice != options[0] else None
        uploaded = st.file_uploader("Training text (.txt)", type=["txt"])
        validation_upload = st.file_uploader("Optional separate validation text (.txt)", type=["txt"])
        if uploaded is not None:
            train_source = uploaded.getvalue().decode("utf-8", errors="replace")
            st.caption(f"Loaded {uploaded.name} · {len(train_source):,} characters")
            with st.expander("Preview training text"):
                st.text(train_source[:1600])
        else:
            train_source = st.text_area(
                "Or paste training text",
                height=180,
                placeholder="Paste a substantial amount of text here...",
            )
        validation_source = (
            validation_upload.getvalue().decode("utf-8", errors="replace")
            if validation_upload is not None else None
        )
    with right:
        st.subheader("Training settings")
        steps = st.number_input("Training steps", min_value=10, max_value=20000, value=250, step=50)
        batch_size = st.select_slider("Batch size", options=[1, 2, 4, 8, 12, 16], value=4)
        sequence_length = st.select_slider(
            "Sequence length (bytes)", options=[32, 48, 64, 96, 128, 160], value=64
        )
        learning_rate = st.number_input(
            "Learning rate", min_value=0.00001, max_value=0.02, value=0.003,
            step=0.0005, format="%.5f"
        )
        seed = st.number_input("Random seed", min_value=0, max_value=2147483647, value=1234)
        device_choice = st.selectbox("Compute device", ["Auto", "CPU", "CUDA if available"])
        st.caption("On a CPU-only PC, Auto uses the CPU. Larger step counts take longer.")

    if st.button("Start training", type="primary", use_container_width=True):
        if not train_source.strip():
            st.error("Upload or paste training text first.")
            return
        try:
            train_text, valid_text = split_training_text(train_source, validation_source)
            device = _device_choice(device_choice)
            if resume_path is not None:
                model, old_payload = load_workbench_checkpoint(resume_path, device=device)
                optimizer_state = old_payload.get("optimizer_state")
                previous_steps = int(old_payload.get("step", 0))
            else:
                model = build_model(model_kind).to(device)
                optimizer_state = None
                previous_steps = 0

            progress = st.progress(0)
            status = st.empty()
            chart = st.empty()

            def update(step, total, loss, losses):
                progress.progress(min(1.0, step / total))
                status.write(f"Step **{step:,} / {total:,}** · latest training loss **{loss:.4f}**")
                if step == total or step % max(1, total // 20) == 0:
                    chart.line_chart({"Training loss": losses})

            with st.spinner("Training is running on this computer..."):
                metrics, optimizer = train_workbench_model(
                    model,
                    train_text,
                    valid_text,
                    steps=int(steps),
                    batch_size=int(batch_size),
                    sequence_length=int(sequence_length),
                    learning_rate=float(learning_rate),
                    seed=int(seed),
                    optimizer_state=optimizer_state,
                    on_step=update,
                )
            total_steps = previous_steps + int(steps)
            metrics["steps"] = total_steps
            filename = f"{model_kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
            destination = save_workbench_checkpoint(
                model,
                CHECKPOINT_DIR / filename,
                kind=model_kind,
                step=total_steps,
                metrics=metrics,
                optimizer=optimizer,
                source_label=(uploaded.name if uploaded is not None else "Pasted text"),
            )
            st.success(f"Training complete. Saved checkpoint: {destination}")
            metric_cols = st.columns(4)
            metric_cols[0].metric("Final train loss", f"{metrics['final_train_loss']:.4f}")
            metric_cols[1].metric("Validation loss", f"{metrics['validation_cross_entropy']:.4f}")
            metric_cols[2].metric("Training time", f"{metrics['training_seconds']:.1f}s")
            metric_cols[3].metric("Total steps", f"{total_steps:,}")
            st.info("A lower validation cross-entropy is better. It measures next-byte prediction, not conversation quality or intelligence.")
        except Exception as exc:
            st.exception(exc)


def _models_page(st) -> None:
    st.title("Models & checkpoints")
    st.caption("These files are stored on your PC. You can keep separate checkpoints for different datasets and training runs.")
    records = []
    for path in _checkpoints():
        try:
            records.append(_checkpoint_info(path))
        except Exception as exc:
            st.warning(f"Could not read {path.name}: {exc}")
    if not records:
        st.info("No saved models yet. Train one from the Train page.")
        return
    for item in records:
        with st.container(border=True):
            top = st.columns([3, 1, 1])
            top[0].subheader(item["label"])
            top[1].metric("Steps", f"{item['step']:,}")
            val = item["metrics"].get("validation_cross_entropy")
            top[2].metric("Validation loss", f"{val:.4f}" if isinstance(val, (int, float)) else "Not recorded")
            st.caption(f"{item['path'].name} · {item['created']} · Source: {item['source'] or 'Unknown'}")
            button_cols = st.columns([1, 5])
            with button_cols[0]:
                if st.button("Delete", key=f"delete-{item['path'].name}"):
                    item["path"].unlink(missing_ok=True)
                    st.rerun()


def _research_page(st) -> None:
    st.title("Research results")
    st.caption("Reference results from the current research branch. These are separate from models you train in this dashboard.")
    st.subheader("Five-seed held-out byte prediction")
    a, b = st.columns(2)
    with a:
        st.markdown("**Alice’s Adventures in Wonderland**")
        st.metric("ECHO validation loss", "1.7784")
        st.metric("GRU baseline", "1.9601")
    with b:
        st.markdown("**The Wonderful Wizard of Oz**")
        st.metric("ECHO validation loss", "1.7548")
        st.metric("GRU baseline", "1.9385")
    st.info("These were short 250-step experiments. They support further investigation, not a claim that ECHO understands language or is generally better than a GRU.")
    st.markdown("Reports: research/ABLATION_RESULTS.md and research/CONCEPT_PROBE_RESULTS.md. The frozen linguistic-probe run has completed; its detailed results report is still pending.")


def main() -> None:
    try:
        import streamlit as st
    except ImportError as exc:
        raise SystemExit(
            'Streamlit is not installed. Install the dashboard extra with: pip install -e ".[dashboard]"'
        ) from exc

    st.set_page_config(page_title="ECHO-AI Workbench", page_icon="🧠", layout="wide")
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.6rem; max-width: 1450px;}
        [data-testid="stMetric"] {background: rgba(128,128,128,.07); padding: 14px; border-radius: 12px;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    with st.sidebar:
        st.title("ECHO-AI")
        st.caption("Local model workbench")
        page = st.radio("Workspace", ["Chat", "Train", "Models", "Research"], label_visibility="collapsed")
        st.divider()
        st.caption(f"PyTorch {torch.__version__}")
        st.caption("CUDA available" if torch.cuda.is_available() else "CPU mode")
        st.caption("No API key required")
    if page == "Chat":
        _chat_page(st)
    elif page == "Train":
        _train_page(st)
    elif page == "Models":
        _models_page(st)
    else:
        _research_page(st)
