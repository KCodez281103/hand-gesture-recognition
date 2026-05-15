import json
import time
from datetime import timedelta
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

METRICS_DIR = Path("outputs/metrics")
REPORTS_DIR = Path("outputs/reports")
SUPPORTED_MODELS = ("alexnet", "efficientnet_b0", "resnet18", "mobilenet_v3_small")


# ── Data ─────────────────────────────────────────────────────────────────────

def load_metrics(model_name: str) -> list[dict]:
    path = METRICS_DIR / f"{model_name}_metrics.jsonl"
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def load_notes() -> list[dict]:
    path = REPORTS_DIR / "results_notes.json"
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def save_note(note: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / "results_notes.json"
    notes = load_notes()
    notes.append(note)
    with open(path, "w") as f:
        json.dump(notes, f, indent=2)


# ── ETA ───────────────────────────────────────────────────────────────────────

def eta_str(metrics: list[dict]) -> str:
    if not metrics:
        return "—"
    max_epochs = metrics[0]["max_epochs"]
    current = metrics[-1]["epoch"]
    if current >= max_epochs:
        return "Done"
    if len(metrics) < 2:
        return "Estimating…"
    avg_s = sum(r["epoch_time_s"] for r in metrics) / len(metrics)
    return str(timedelta(seconds=int(avg_s * (max_epochs - current))))


# ── Charts ───────────────────────────────────────────────────────────────────

def loss_fig(metrics: list[dict]) -> go.Figure:
    epochs = [r["epoch"] for r in metrics]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=epochs, y=[r["train_loss"] for r in metrics],
        name="Train", line=dict(color="#4C9BE8", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=epochs, y=[r["val_loss"] for r in metrics],
        name="Val", line=dict(color="#F28B30", width=2),
    ))
    fig.update_layout(
        title="Loss", xaxis_title="Epoch", yaxis_title="Loss",
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=0, r=0, t=40, b=0),
        hovermode="x unified",
    )
    return fig


def accuracy_fig(metrics: list[dict]) -> go.Figure:
    epochs = [r["epoch"] for r in metrics]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=epochs, y=[r["train_acc"] for r in metrics],
        name="Train acc", line=dict(color="#4C9BE8", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=epochs, y=[r["val_acc"] for r in metrics],
        name="Val acc", line=dict(color="#F28B30", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=epochs, y=[r["val_macro_acc"] for r in metrics],
        name="Val macro", line=dict(color="#50C878", width=2, dash="dot"),
    ))
    fig.update_layout(
        title="Accuracy", xaxis_title="Epoch", yaxis_title="Accuracy",
        yaxis=dict(range=[0, 1]),
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=0, r=0, t=40, b=0),
        hovermode="x unified",
    )
    return fig


def per_class_fig(metrics: list[dict]) -> go.Figure:
    latest = metrics[-1]["per_class_acc"]
    classes = list(latest.keys())
    accs = list(latest.values())
    colors = ["#50C878" if a >= 0.8 else "#F28B30" if a >= 0.5 else "#E85D5D" for a in accs]
    fig = go.Figure(go.Bar(
        x=classes, y=accs,
        marker_color=colors,
        text=[f"{a:.2f}" for a in accs],
        textposition="outside",
    ))
    fig.update_layout(
        title="Per-class accuracy (latest epoch)",
        xaxis_title="Class", yaxis_title="Accuracy",
        yaxis=dict(range=[0, 1.15]),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def lr_fig(metrics: list[dict]) -> go.Figure:
    epochs = [r["epoch"] for r in metrics]
    fig = go.Figure(go.Scatter(
        x=epochs, y=[r["lr"] for r in metrics],
        line=dict(color="#A78BFA", width=2), fill="tozeroy", fillcolor="rgba(167,139,250,0.1)",
    ))
    fig.update_layout(
        title="Learning rate", xaxis_title="Epoch", yaxis_title="LR",
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


# ── App ───────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(page_title="Training Dashboard", layout="wide", page_icon="📈")
    st.title("📈 Gesture Recognition — Training Dashboard")

    # Sidebar
    with st.sidebar:
        st.header("Controls")
        model_name = st.selectbox("Model", SUPPORTED_MODELS)
        st.divider()
        auto_refresh = st.checkbox("Auto-refresh", value=True)
        refresh_interval = st.slider("Refresh every (s)", 2, 10, 3)
        if st.button("↺  Refresh now"):
            st.rerun()

    metrics = load_metrics(model_name)

    # ── Status header ──────────────────────────────────────────────────────
    if not metrics:
        st.info(f"No metrics yet for **{model_name}**. Start training and this page will update live.")
    else:
        latest = metrics[-1]
        max_epochs = latest["max_epochs"]
        current_epoch = latest["epoch"]
        is_done = current_epoch >= max_epochs
        best_macro = max(r["val_macro_acc"] for r in metrics)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Epoch", f"{current_epoch} / {max_epochs}")
        c2.metric("ETA", eta_str(metrics))
        c3.metric("Best val macro", f"{best_macro:.3f}")
        c4.metric("Latest val acc", f"{latest['val_acc']:.3f}")
        c5.metric("Latest train acc", f"{latest['train_acc']:.3f}")

        label = "✅ Complete" if is_done else f"Training… epoch {current_epoch}/{max_epochs}"
        st.progress(current_epoch / max_epochs, text=label)

        # ── Main charts ──────────────────────────────────────────────────
        col_l, col_r = st.columns(2)
        with col_l:
            st.plotly_chart(loss_fig(metrics), use_container_width=True)
        with col_r:
            st.plotly_chart(accuracy_fig(metrics), use_container_width=True)

        st.plotly_chart(per_class_fig(metrics), use_container_width=True)

        col_lr, col_time = st.columns(2)
        with col_lr:
            st.plotly_chart(lr_fig(metrics), use_container_width=True)
        with col_time:
            avg_epoch_s = sum(r["epoch_time_s"] for r in metrics) / len(metrics)
            st.metric("Avg epoch time", f"{avg_epoch_s:.1f} s")
            total_s = sum(r["epoch_time_s"] for r in metrics)
            st.metric("Total training time", str(timedelta(seconds=int(total_s))))

        # ── Epoch table ──────────────────────────────────────────────────
        with st.expander("Epoch history table", expanded=False):
            import pandas as pd
            df = pd.DataFrame([{
                "epoch": r["epoch"],
                "train_loss": round(r["train_loss"], 4),
                "val_loss":   round(r["val_loss"],   4),
                "train_acc":  round(r["train_acc"],  3),
                "val_acc":    round(r["val_acc"],     3),
                "val_macro":  round(r["val_macro_acc"], 3),
                "epoch_time_s": round(r["epoch_time_s"], 1),
                "lr": r.get("lr", "—"),
            } for r in metrics])
            st.dataframe(df, use_container_width=True, hide_index=True)

    # ── Result notes ──────────────────────────────────────────────────────
    st.divider()
    st.subheader("📝 Submit Result Notes")
    with st.form("result_notes", clear_on_submit=True):
        note_model = st.selectbox("Model", SUPPORTED_MODELS,
                                  index=SUPPORTED_MODELS.index(model_name))
        observations = st.text_area(
            "Observations",
            placeholder="e.g. Converged well by epoch 12. Class 'Ok' struggles — possible label noise.",
        )
        tags = st.multiselect(
            "Tags",
            ["Good convergence", "Overfitting", "Underfitting",
             "Class imbalance", "Recommend deployment", "Needs more data", "Investigate class"],
        )
        submitted = st.form_submit_button("💾 Save note")
        if submitted:
            if observations.strip():
                best = max(
                    (r["val_macro_acc"] for r in load_metrics(note_model)),
                    default=None,
                )
                save_note({
                    "model": note_model,
                    "observations": observations.strip(),
                    "tags": tags,
                    "best_val_macro": round(best, 4) if best else None,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                })
                st.success("Note saved to outputs/reports/results_notes.json")
            else:
                st.warning("Add some observations before saving.")

    # ── Previous notes ────────────────────────────────────────────────────
    all_notes = load_notes()
    if all_notes:
        with st.expander(f"Previous notes ({len(all_notes)})", expanded=False):
            for note in reversed(all_notes):
                cols = st.columns([3, 1])
                cols[0].markdown(f"**{note['model']}** — {note['timestamp']}")
                if note.get("best_val_macro") is not None:
                    cols[1].caption(f"macro: {note['best_val_macro']:.3f}")
                st.write(note["observations"])
                if note.get("tags"):
                    st.caption("Tags: " + "  ·  ".join(note["tags"]))
                st.divider()

    # ── Auto-refresh (only while training is active) ──────────────────────
    training_active = bool(metrics) and metrics[-1]["epoch"] < metrics[-1]["max_epochs"]
    if auto_refresh and (training_active or not metrics):
        time.sleep(refresh_interval)
        st.rerun()


if __name__ == "__main__":
    main()
