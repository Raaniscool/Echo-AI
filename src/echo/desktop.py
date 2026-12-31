"""Native Tkinter desktop application for ECHO-AI."""
from __future__ import annotations

import os
import queue
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import torch

from .workbench import (
    MODEL_LABELS, build_model, generate_text, load_workbench_checkpoint,
    save_workbench_checkpoint, split_training_text, train_workbench_model,
)

APP_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ECHO-AI"
CHECKPOINT_DIR = APP_DIR / "checkpoints"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def checkpoints() -> list[Path]:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)


def checkpoint_info(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    kind = "echo" if payload.get("format_version") == 1 else payload.get("model_kind", "unknown")
    return {
        "path": path,
        "kind": kind,
        "label": MODEL_LABELS.get(kind, kind),
        "step": int(payload.get("step", 0)),
        "metrics": payload.get("metrics") or {},
        "source": payload.get("source_label", ""),
        "created": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
    }


class EchoDesktop:
    BG, PANEL, PANEL2 = "#0b1020", "#121a2b", "#172238"
    FG, MUTED, ACCENT = "#e8eef8", "#93a4bd", "#70a5ff"
    GREEN, BORDER = "#5bd6a2", "#25334b"

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ECHO-AI Workbench")
        self.root.geometry("1160x780")
        self.root.minsize(940, 660)
        self.root.configure(bg=self.BG)
        APP_DIR.mkdir(parents=True, exist_ok=True)
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        self.events: queue.Queue = queue.Queue()
        self.busy = False
        self.history: list[dict[str, str]] = []
        self.train_path = tk.StringVar()
        self.validation_path = tk.StringVar()
        self.model_kind = tk.StringVar(value="echo")
        self.resume_name = tk.StringVar(value="Fresh model")
        self.steps = tk.IntVar(value=250)
        self.batch_size = tk.IntVar(value=4)
        self.sequence = tk.IntVar(value=64)
        self.learning_rate = tk.StringVar(value="0.003")
        self.seed = tk.IntVar(value=1234)
        self.temperature = tk.DoubleVar(value=0.8)
        self.top_k = tk.IntVar(value=24)
        self.new_bytes = tk.IntVar(value=180)
        self.chat_model = tk.StringVar()
        self._style()
        self._layout()
        self.refresh_models()
        self.root.after(100, self._poll)

    def _style(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", font=("Segoe UI", 10))
        style.configure("TFrame", background=self.BG)
        style.configure("TLabel", background=self.BG, foreground=self.FG)
        style.configure("TButton", padding=(11, 7), background=self.PANEL2, foreground=self.FG, borderwidth=0)
        style.map("TButton", background=[("active", "#263957"), ("disabled", "#202a3b")])
        style.configure("Accent.TButton", padding=(13, 9), background="#315d9e",
                        foreground="#ffffff", font=("Segoe UI Semibold", 10))
        style.map("Accent.TButton", background=[("active", "#4074bd")])
        style.configure("TEntry", fieldbackground=self.PANEL2, foreground=self.FG,
                        insertcolor=self.FG, bordercolor=self.BORDER, padding=7)
        style.configure("TCombobox", fieldbackground=self.PANEL2, foreground=self.FG,
                        background=self.PANEL2, arrowcolor=self.FG, padding=6)
        style.map("TCombobox", fieldbackground=[("readonly", self.PANEL2)],
                  foreground=[("readonly", self.FG)])
        style.configure("TNotebook", background=self.BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=self.PANEL, foreground=self.MUTED, padding=(20, 11))
        style.map("TNotebook.Tab", background=[("selected", self.PANEL2)],
                  foreground=[("selected", self.FG)])
        style.configure("Horizontal.TProgressbar", troughcolor=self.PANEL2,
                        background=self.ACCENT, bordercolor=self.PANEL2)

    def panel(self, parent: tk.Widget, **kwargs) -> tk.Frame:
        return tk.Frame(parent, bg=self.PANEL, padx=17, pady=15, **kwargs)

    def label(self, parent: tk.Widget, text: str, muted: bool = False, **kwargs) -> tk.Label:
        color = kwargs.pop("fg", None) or (self.MUTED if muted else self.FG)
        return tk.Label(parent, text=text, bg=self.PANEL, fg=color, **kwargs)

    def field(self, parent: tk.Widget, text: str, variable: tk.Variable, width: int = 0) -> ttk.Entry:
        self.label(parent, text, muted=True, font=("Segoe UI Semibold", 9)).pack(anchor="w", pady=(9, 4))
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.pack(fill="x")
        return entry

    def _layout(self) -> None:
        header = tk.Frame(self.root, bg=self.BG)
        header.pack(fill="x", padx=28, pady=(21, 7))
        tk.Label(header, text="ECHO-AI", bg=self.BG, fg=self.FG,
                 font=("Segoe UI Semibold", 24)).pack(side="left")
        tk.Label(header, text="LOCAL MODEL WORKBENCH", bg=self.BG, fg=self.MUTED,
                 font=("Segoe UI Semibold", 9)).pack(side="left", padx=14, pady=(9, 0))
        tk.Label(header, text=f" {DEVICE.upper()}  |  NO API KEY ",
                 bg="#173b35", fg=self.GREEN, font=("Segoe UI Semibold", 9), padx=9, pady=7).pack(side="right")
        tk.Label(self.root, text="Train, compare, and chat with your locally running model experiments.",
                 bg=self.BG, fg=self.MUTED).pack(anchor="w", padx=30, pady=(0, 14))

        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=24, pady=(0, 14))
        self.chat_tab, self.train_tab, self.models_tab, self.research_tab = [
            tk.Frame(self.tabs, bg=self.BG) for _ in range(4)
        ]
        self.tabs.add(self.chat_tab, text="  CHAT  ")
        self.tabs.add(self.train_tab, text="  TRAIN  ")
        self.tabs.add(self.models_tab, text="  MODELS  ")
        self.tabs.add(self.research_tab, text="  RESEARCH  ")
        self._chat_ui()
        self._train_ui()
        self._models_ui()
        self._research_ui()
        tk.Label(self.root, text=f"Saved models are stored in {CHECKPOINT_DIR}",
                 bg=self.BG, fg=self.MUTED, font=("Segoe UI", 8)).pack(anchor="w", padx=29, pady=(0, 8))

    def _chat_ui(self) -> None:
        area = tk.Frame(self.chat_tab, bg=self.BG)
        area.pack(fill="both", expand=True, padx=11, pady=11)
        head = self.panel(area)
        head.pack(fill="x", pady=(0, 10))
        self.label(head, "Chat with a saved model", font=("Segoe UI Semibold", 14)).pack(side="left")
        self.chat_combo = ttk.Combobox(head, textvariable=self.chat_model, state="readonly", width=54)
        self.chat_combo.pack(side="right")
        self.chat_combo.bind("<<ComboboxSelected>>", lambda _e: self._chat_stats())
        self.chat_stats_label = self.label(head, "No saved checkpoint", muted=True)
        self.chat_stats_label.pack(side="right", padx=12)

        box = self.panel(area)
        box.pack(fill="both", expand=True)
        self.label(box, "PROMPT CONTINUATION", fg=self.ACCENT,
                   font=("Segoe UI Semibold", 9)).pack(anchor="w")
        self.chat_log = ScrolledText(box, wrap="word", height=18, bg="#0e1728", fg=self.FG,
                                     insertbackground=self.FG, relief="flat", padx=13, pady=11,
                                     font=("Segoe UI", 10), state="disabled")
        self.chat_log.pack(fill="both", expand=True, pady=9)
        self.chat_log.tag_configure("user", foreground="#8eb8ff", font=("Segoe UI Semibold", 10))
        self.chat_log.tag_configure("model", foreground="#74deb5", font=("Segoe UI Semibold", 10))
        self.chat_log.tag_configure("body", foreground=self.FG)

        row = tk.Frame(box, bg=self.PANEL)
        row.pack(fill="x", pady=(0, 8))
        for text, var, low, high, inc, width in [
            ("Temp", self.temperature, 0.1, 1.5, 0.05, 6),
            ("Top-k", self.top_k, 1, 100, 1, 5),
            ("New bytes", self.new_bytes, 32, 512, 16, 6),
        ]:
            self.label(row, text, muted=True).pack(side="left", padx=(0, 5))
            tk.Spinbox(row, from_=low, to=high, increment=inc, width=width, textvariable=var,
                       bg=self.PANEL2, fg=self.FG, buttonbackground=self.PANEL2,
                       insertbackground=self.FG, relief="flat").pack(side="left", padx=(0, 13))
        ttk.Button(row, text="Clear", command=self.clear_chat).pack(side="right")
        send = tk.Frame(box, bg=self.PANEL)
        send.pack(fill="x")
        self.chat_entry = ttk.Entry(send)
        self.chat_entry.pack(side="left", fill="x", expand=True, ipady=7)
        self.chat_entry.bind("<Return>", lambda _e: self.send_chat())
        self.send_btn = ttk.Button(send, text="Generate →", style="Accent.TButton", command=self.send_chat)
        self.send_btn.pack(side="right", padx=(9, 0))
        self.label(box, "ECHO predicts the next bytes. It has not been instruction-tuned, so output is raw text continuation.",
                   muted=True, font=("Segoe UI", 8)).pack(anchor="w", pady=(10, 0))

    def _train_ui(self) -> None:
        area = tk.Frame(self.train_tab, bg=self.BG)
        area.pack(fill="both", expand=True, padx=11, pady=11)
        head = self.panel(area)
        head.pack(fill="x", pady=(0, 10))
        self.label(head, "Train a model", font=("Segoe UI Semibold", 15)).pack(anchor="w")
        self.label(head, "Training executes locally. Choose a corpus, an architecture, and run settings.",
                   muted=True).pack(anchor="w", pady=(4, 0))
        split = tk.Frame(area, bg=self.BG)
        split.pack(fill="both", expand=True)
        left, right = self.panel(split), self.panel(split, width=305)
        left.pack(side="left", fill="both", expand=True, padx=(0, 7))
        right.pack(side="right", fill="y", padx=(7, 0))
        right.pack_propagate(False)

        self.label(left, "TRAINING DATA", muted=True, font=("Segoe UI Semibold", 9)).pack(anchor="w")
        self.field(left, "Training .txt file", self.train_path)
        ttk.Button(left, text="Browse training file", command=self.pick_train).pack(anchor="w", pady=(5, 0))
        self.field(left, "Validation .txt file (optional)", self.validation_path)
        ttk.Button(left, text="Browse validation file", command=self.pick_validation).pack(anchor="w", pady=(5, 0))
        self.label(left, "Or paste training text", muted=True, font=("Segoe UI Semibold", 9)).pack(anchor="w", pady=(12, 5))
        self.paste_text = ScrolledText(left, wrap="word", height=10, bg="#0e1728", fg=self.FG,
                                        insertbackground=self.FG, relief="flat", padx=10, pady=9,
                                        font=("Consolas", 9))
        self.paste_text.pack(fill="both", expand=True)
        self.label(left, "Use a larger, varied corpus for more useful language patterns.",
                   muted=True, font=("Segoe UI", 8)).pack(anchor="w", pady=(8, 0))

        self.label(right, "MODEL", muted=True, font=("Segoe UI Semibold", 9)).pack(anchor="w")
        self.label(right, "Architecture", muted=True, font=("Segoe UI Semibold", 9)).pack(anchor="w", pady=(9, 4))
        self.kind_combo = ttk.Combobox(right, textvariable=self.model_kind, state="readonly",
                                       values=list(MODEL_LABELS))
        self.kind_combo.pack(fill="x")
        self.kind_combo.bind("<<ComboboxSelected>>", lambda _e: self.refresh_resume())
        self.label(right, "Starting checkpoint", muted=True, font=("Segoe UI Semibold", 9)).pack(anchor="w", pady=(9, 4))
        self.resume_combo = ttk.Combobox(right, textvariable=self.resume_name, state="readonly")
        self.resume_combo.pack(fill="x")
        self.label(right, "Training steps", muted=True, font=("Segoe UI Semibold", 9)).pack(anchor="w", pady=(9, 4))
        tk.Spinbox(right, from_=10, to=50000, increment=50, textvariable=self.steps,
                   bg=self.PANEL2, fg=self.FG, buttonbackground=self.PANEL2, relief="flat").pack(fill="x", ipady=5)
        self.label(right, "Batch size", muted=True, font=("Segoe UI Semibold", 9)).pack(anchor="w", pady=(9, 4))
        ttk.Combobox(right, textvariable=self.batch_size, state="readonly",
                     values=[1, 2, 4, 8, 12, 16]).pack(fill="x")
        self.label(right, "Sequence length", muted=True, font=("Segoe UI Semibold", 9)).pack(anchor="w", pady=(9, 4))
        ttk.Combobox(right, textvariable=self.sequence, state="readonly",
                     values=[32, 48, 64, 96, 128, 160]).pack(fill="x")
        self.field(right, "Learning rate", self.learning_rate)
        self.label(right, "Random seed", muted=True, font=("Segoe UI Semibold", 9)).pack(anchor="w", pady=(9, 4))
        tk.Spinbox(right, from_=0, to=2147483647, textvariable=self.seed,
                   bg=self.PANEL2, fg=self.FG, buttonbackground=self.PANEL2, relief="flat").pack(fill="x", ipady=5)
        self.train_btn = ttk.Button(right, text="Start training →", style="Accent.TButton", command=self.start_training)
        self.train_btn.pack(fill="x", pady=(16, 7))
        self.progress = ttk.Progressbar(right, maximum=100)
        self.progress.pack(fill="x", pady=5)
        self.train_status = self.label(right, "Choose a corpus to begin.", muted=True,
                                       wraplength=260, justify="left")
        self.train_status.pack(anchor="w", pady=3)
        self.loss_label = self.label(right, "Training loss: —", font=("Segoe UI Semibold", 9))
        self.loss_label.pack(anchor="w", pady=5)
        self.chart = tk.Canvas(right, height=85, bg="#0e1728", highlightthickness=0)
        self.chart.pack(fill="x", pady=4)

    def _models_ui(self) -> None:
        area = tk.Frame(self.models_tab, bg=self.BG)
        area.pack(fill="both", expand=True, padx=11, pady=11)
        box = self.panel(area)
        box.pack(fill="both", expand=True)
        head = tk.Frame(box, bg=self.PANEL)
        head.pack(fill="x", pady=(0, 10))
        self.label(head, "Saved checkpoints", font=("Segoe UI Semibold", 15)).pack(side="left")
        ttk.Button(head, text="Refresh", command=self.refresh_models).pack(side="right")
        self.tree = ttk.Treeview(box, columns=("model", "steps", "val", "date", "source"),
                                 show="headings", height=13)
        for key, title, width in [
            ("model", "Architecture", 245), ("steps", "Steps", 90),
            ("val", "Validation loss", 120), ("date", "Saved", 150),
            ("source", "Training source", 260),
        ]:
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, anchor="w")
        self.tree.pack(fill="both", expand=True)
        actions = tk.Frame(box, bg=self.PANEL)
        actions.pack(fill="x", pady=(12, 0))
        ttk.Button(actions, text="Open in Chat", command=self.use_selected).pack(side="left")
        ttk.Button(actions, text="Delete", command=self.delete_selected).pack(side="left", padx=8)
        self.count_label = self.label(actions, "", muted=True)
        self.count_label.pack(side="right")

    def _research_ui(self) -> None:
        area = tk.Frame(self.research_tab, bg=self.BG)
        area.pack(fill="both", expand=True, padx=11, pady=11)
        intro = self.panel(area)
        intro.pack(fill="x", pady=(0, 10))
        self.label(intro, "Research snapshot", font=("Segoe UI Semibold", 15)).pack(anchor="w")
        self.label(intro, "Previously completed five-seed held-out byte prediction comparisons. Lower is better.",
                   muted=True).pack(anchor="w", pady=(4, 0))
        row = tk.Frame(area, bg=self.BG)
        row.pack(fill="x")
        for title, echo, gru, delta in [
            ("ALICE", "1.7784", "1.9601", "9.27% lower"),
            ("WIZARD OF OZ", "1.7548", "1.9385", "9.47% lower"),
        ]:
            card = self.panel(row)
            card.pack(side="left", fill="both", expand=True, padx=(0, 8))
            self.label(card, title, muted=True, font=("Segoe UI Semibold", 9)).pack(anchor="w")
            self.label(card, "ECHO  " + echo, font=("Segoe UI Semibold", 16)).pack(anchor="w", pady=(9, 2))
            self.label(card, "GRU   " + gru, muted=True).pack(anchor="w")
            self.label(card, delta, fg=self.GREEN).pack(anchor="w", pady=(8, 0))
        note = self.panel(area)
        note.pack(fill="both", expand=True, pady=(10, 0))
        self.label(note, "Interpretation", font=("Segoe UI Semibold", 12)).pack(anchor="w")
        self.label(
            note,
            "Both comparisons used five paired random seeds and 250 optimizer updates per seed. "
            "All five seeds favored ECHO on each book. ECHO trained about four times slower.\n\n"
            "These are small next-byte prediction benchmarks on two public-domain books. They do not "
            "show that ECHO understands meaning, follows instructions, or is generally better than "
            "other language models. Broader training and testing are still needed.",
            muted=True, justify="left", wraplength=820
        ).pack(anchor="w", pady=(10, 0))

    def pick_train(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if path:
            self.train_path.set(path)

    def pick_validation(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if path:
            self.validation_path.set(path)

    def refresh_models(self) -> None:
        if not hasattr(self, "tree"):
            return
        self.tree.delete(*self.tree.get_children())
        items = []
        for path in checkpoints():
            try:
                info = checkpoint_info(path)
                val = info["metrics"].get("validation_cross_entropy")
                self.tree.insert("", "end", iid=str(path), values=(
                    info["label"], f"{info['step']:,}",
                    f"{val:.4f}" if isinstance(val, (int, float)) else "—",
                    info["created"], info["source"] or "Unknown"
                ))
                items.append(info)
            except Exception:
                continue
        self.count_label.configure(text=f"{len(items)} checkpoint(s)")
        self.refresh_resume()
        self.refresh_chat_choices()

    def refresh_resume(self) -> None:
        if not hasattr(self, "resume_combo"):
            return
        kind = self.model_kind.get()
        matches = []
        for path in checkpoints():
            try:
                if checkpoint_info(path)["kind"] == kind:
                    matches.append(path)
            except Exception:
                pass
        choices = ["Fresh model"] + [f"{p.name}  |  {checkpoint_info(p)['step']:,} steps" for p in matches]
        self.resume_map = {label: path for label, path in zip(choices[1:], matches)}
        self.resume_combo.configure(values=choices)
        if self.resume_name.get() not in choices:
            self.resume_name.set(choices[0])

    def refresh_chat_choices(self) -> None:
        if not hasattr(self, "chat_combo"):
            return
        choices, self.chat_map = [], {}
        for path in checkpoints():
            try:
                info = checkpoint_info(path)
                label = f"{info['label']}  |  {info['step']:,} steps  |  {path.name}"
                choices.append(label)
                self.chat_map[label] = path
            except Exception:
                pass
        self.chat_combo.configure(values=choices)
        if self.chat_model.get() not in choices:
            self.chat_model.set(choices[0] if choices else "")
        self._chat_stats()

    def _chat_stats(self) -> None:
        if not hasattr(self, "chat_stats_label"):
            return
        path = getattr(self, "chat_map", {}).get(self.chat_model.get())
        self.chat_stats_label.configure(
            text=f"{checkpoint_info(path)['step']:,} steps" if path else "No saved checkpoint"
        )

    def clear_chat(self) -> None:
        self.history.clear()
        self.chat_log.configure(state="normal")
        self.chat_log.delete("1.0", "end")
        self.chat_log.configure(state="disabled")

    def write_chat(self, who: str, content: str, tag: str) -> None:
        self.chat_log.configure(state="normal")
        self.chat_log.insert("end", who + "\n", tag)
        self.chat_log.insert("end", (content.strip() or "…") + "\n\n", "body")
        self.chat_log.see("end")
        self.chat_log.configure(state="disabled")

    def send_chat(self) -> None:
        if self.busy:
            return
        message = self.chat_entry.get().strip()
        path = getattr(self, "chat_map", {}).get(self.chat_model.get())
        if not message:
            return
        if not path:
            messagebox.showinfo("No checkpoint", "Train a model first, then choose it here.")
            return
        self.chat_entry.delete(0, "end")
        self.write_chat("YOU", message, "user")
        parts = [f"User: {x['user']}\nModel: {x['model']}" for x in self.history[-4:]]
        parts.append(f"User: {message}\nModel:")
        prompt = "\n\n".join(parts)
        self.history.append({"user": message, "model": ""})
        temp, topk, count = float(self.temperature.get()), int(self.top_k.get()), int(self.new_bytes.get())
        self.busy = True
        self.send_btn.configure(state="disabled", text="Generating...")
        def work() -> None:
            try:
                model, _ = load_workbench_checkpoint(path, device=DEVICE)
                answer = generate_text(model, prompt, max_new_bytes=count,
                                       temperature=temp, top_k=topk)
                self.events.put(("chat", answer))
            except Exception as exc:
                self.events.put(("error", "Generation failed: " + str(exc)))
        threading.Thread(target=work, daemon=True).start()

    def start_training(self) -> None:
        if self.busy:
            return
        try:
            if self.train_path.get():
                train_source = Path(self.train_path.get()).read_text(encoding="utf-8", errors="replace")
                source_name = Path(self.train_path.get()).name
            else:
                train_source = self.paste_text.get("1.0", "end").strip()
                source_name = "Pasted text"
            if not train_source.strip():
                raise ValueError("Choose a training text file or paste text first.")
            validation = None
            if self.validation_path.get():
                validation = Path(self.validation_path.get()).read_text(encoding="utf-8", errors="replace")
            train_text, valid_text = split_training_text(train_source, validation)
            kind, steps = self.model_kind.get(), int(self.steps.get())
            batch, seq, seed = int(self.batch_size.get()), int(self.sequence.get()), int(self.seed.get())
            lr = float(self.learning_rate.get())
            if lr <= 0:
                raise ValueError("Learning rate must be positive.")
            resume = getattr(self, "resume_map", {}).get(self.resume_name.get())
            if resume:
                model, payload = load_workbench_checkpoint(resume, device=DEVICE)
                optimizer_state, prior_steps = payload.get("optimizer_state"), int(payload.get("step", 0))
            else:
                model, optimizer_state, prior_steps = build_model(kind).to(DEVICE), None, 0
        except Exception as exc:
            messagebox.showerror("Training setup", str(exc))
            return
        self.busy = True
        self.train_btn.configure(state="disabled", text="Training...")
        self.progress.configure(value=0)
        self.train_status.configure(text="Training is running on this PC.")
        self.loss_label.configure(text="Training loss: starting...")
        self.chart.delete("all")
        def work() -> None:
            try:
                def on_step(step, total, loss, history):
                    self.events.put(("progress", step, total, loss, history[-100:]))
                metrics, optimizer = train_workbench_model(
                    model, train_text, valid_text, steps=steps, batch_size=batch,
                    sequence_length=seq, learning_rate=lr, seed=seed,
                    optimizer_state=optimizer_state, on_step=on_step
                )
                total = prior_steps + steps
                metrics["steps"] = total
                name = f"{kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
                saved = save_workbench_checkpoint(
                    model, CHECKPOINT_DIR / name, kind=kind, step=total,
                    metrics=metrics, optimizer=optimizer, source_label=source_name
                )
                self.events.put(("done", metrics, str(saved), total))
            except Exception as exc:
                self.events.put(("error", "Training failed: " + str(exc)))
        threading.Thread(target=work, daemon=True).start()

    def draw_loss(self, values: list[float]) -> None:
        canvas = self.chart
        canvas.delete("all")
        if len(values) < 2:
            return
        width, height = max(12, canvas.winfo_width()), max(12, canvas.winfo_height())
        low, high = min(values), max(values)
        spread = max(1e-6, high - low)
        coords = []
        for i, value in enumerate(values):
            coords.extend((5 + i * (width - 10) / (len(values) - 1),
                           height - 7 - (value - low) / spread * (height - 14)))
        canvas.create_line(*coords, fill=self.ACCENT, width=2, smooth=True)

    def _poll(self) -> None:
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "chat":
                    answer = event[1]
                    self.write_chat("ECHO", answer, "model")
                    if self.history:
                        self.history[-1]["model"] = answer
                    self.busy = False
                    self.send_btn.configure(state="normal", text="Generate →")
                elif kind == "progress":
                    _, step, total, loss, values = event
                    self.progress.configure(value=100 * step / total)
                    self.train_status.configure(text=f"Training step {step:,} / {total:,}")
                    self.loss_label.configure(text=f"Training loss: {loss:.4f}")
                    self.draw_loss(values)
                elif kind == "done":
                    _, metrics, saved, total = event
                    self.busy = False
                    self.train_btn.configure(state="normal", text="Start training →")
                    self.train_status.configure(text=f"Saved {Path(saved).name}")
                    self.loss_label.configure(text=f"Validation loss: {metrics['validation_cross_entropy']:.4f}")
                    self.progress.configure(value=100)
                    self.refresh_models()
                    messagebox.showinfo(
                        "Training complete",
                        f"Saved checkpoint.\nSteps: {total:,}\nTrain loss: {metrics['final_train_loss']:.4f}"
                        f"\nValidation loss: {metrics['validation_cross_entropy']:.4f}"
                        f"\nTraining time: {metrics['training_seconds']:.1f}s\n\n{saved}"
                    )
                elif kind == "error":
                    self.busy = False
                    self.send_btn.configure(state="normal", text="Generate →")
                    self.train_btn.configure(state="normal", text="Start training →")
                    self.train_status.configure(text="Operation stopped.")
                    messagebox.showerror("ECHO-AI", event[1])
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def use_selected(self) -> None:
        selection = self.tree.selection()
        if not selection:
            messagebox.showinfo("Select checkpoint", "Select a model first.")
            return
        path = Path(selection[0])
        for label, item in self.chat_map.items():
            if item == path:
                self.chat_model.set(label)
                break
        self.tabs.select(self.chat_tab)

    def delete_selected(self) -> None:
        selection = self.tree.selection()
        if not selection:
            messagebox.showinfo("Select checkpoint", "Select a model first.")
            return
        path = Path(selection[0])
        if messagebox.askyesno("Delete checkpoint", f"Delete {path.name}? This cannot be undone."):
            path.unlink(missing_ok=True)
            self.refresh_models()


def main() -> None:
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    root = tk.Tk()
    EchoDesktop(root)
    root.mainloop()


if __name__ == "__main__":
    main()
