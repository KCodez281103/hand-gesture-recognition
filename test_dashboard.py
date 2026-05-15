import json
import subprocess
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from PIL import Image

REPORT_PATH = Path("outputs/reports/test_results.json")
SUPPORTED_MODELS = ("alexnet", "efficientnet_b0", "resnet18", "mobilenet_v3_small")


# ── Data ─────────────────────────────────────────────────────────────────────

def load_results() -> list[dict]:
    if not REPORT_PATH.exists():
        return []
    with REPORT_PATH.open() as f:
        return json.load(f)


def results_by_model(results: list[dict]) -> dict[str, dict]:
    return {r["model"]: r for r in results}


# ── Charts ───────────────────────────────────────────────────────────────────

def comparison_fig(results: list[dict]) -> go.Figure:
    models = [r["model"] for r in results]
    overall = [r["overall_acc"] for r in results]
    macro = [r["macro_acc"] for r in results]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Overall acc", x=models, y=overall,
        marker_color="#4C9BE8",
        text=[f"{v:.4f}" for v in overall], textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Macro acc", x=models, y=macro,
        marker_color="#50C878",
        text=[f"{v:.4f}" for v in macro], textposition="outside",
    ))
    fig.update_layout(
        title="Model Comparison — Test Set",
        barmode="group",
        yaxis=dict(range=[0, 1.12], title="Accuracy"),
        xaxis_title="Model",
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=0, r=0, t=50, b=0),
    )
    return fig


def per_class_fig(result: dict) -> go.Figure:
    class_names = result["class_names"]
    accs = [result["per_class_acc"][c] for c in class_names]
    colors = ["#50C878" if a >= 0.90 else "#F28B30" if a >= 0.70 else "#E85D5D" for a in accs]

    fig = go.Figure(go.Bar(
        x=class_names, y=accs,
        marker_color=colors,
        text=[f"{a:.4f}" for a in accs], textposition="outside",
    ))
    fig.update_layout(
        title=f"Per-class Accuracy — {result['model']}",
        xaxis_title="Class", yaxis_title="Accuracy",
        yaxis=dict(range=[0, 1.15]),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def confusion_fig(result: dict) -> go.Figure:
    class_names = result["class_names"]
    confusion = result["confusion_matrix"]
    n = len(class_names)

    totals = [sum(confusion[i]) for i in range(n)]
    norm = [
        [confusion[i][j] / totals[i] if totals[i] > 0 else 0.0 for j in range(n)]
        for i in range(n)
    ]
    text = [
        [f"{confusion[i][j]}<br>({norm[i][j]:.1%})" for j in range(n)]
        for i in range(n)
    ]

    fig = go.Figure(go.Heatmap(
        z=norm,
        x=class_names,
        y=class_names,
        text=text,
        texttemplate="%{text}",
        colorscale="Blues",
        showscale=True,
        xgap=1,
        ygap=1,
    ))
    fig.update_layout(
        title=f"Confusion Matrix — {result['model']} (row-normalised)",
        xaxis_title="Predicted",
        yaxis_title="True",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=0, r=0, t=50, b=0),
        height=520,
    )
    return fig


# ── App ───────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(page_title="Test Evaluation", layout="wide", page_icon="🧪")
    st.title("🧪 Gesture Recognition — Test Evaluation")

    results = load_results()
    by_model = results_by_model(results)

    with st.sidebar:
        st.header("Controls")

        if results:
            available = [r["model"] for r in results]
            selected_model = st.selectbox("Model (for detail view)", available)
        else:
            selected_model = None

        st.divider()
        st.caption("Run evaluation in your terminal:")
        st.code("python -m src.training.evaluate", language="bash")
        st.caption("Or for a single model:")
        st.code("python -m src.training.evaluate efficientnet_b0", language="bash")

        st.divider()
        if st.button("↺  Reload results"):
            st.rerun()

        if results:
            st.divider()
            st.caption(f"{len(results)} model(s) evaluated")
            for r in sorted(results, key=lambda x: x["macro_acc"], reverse=True):
                st.metric(r["model"], f"{r['macro_acc']:.4f}", label_visibility="visible")

    if not results:
        st.info(
            "No test results found. Run the evaluation in your terminal first:\n\n"
            "```bash\npython -m src.training.evaluate\n```\n\n"
            "Results will appear here once saved to `outputs/reports/test_results.json`."
        )
        return

    # ── 1. Model comparison ───────────────────────────────────────────────────
    st.plotly_chart(comparison_fig(results), use_container_width=True)

    if selected_model is None or selected_model not in by_model:
        return

    result = by_model[selected_model]
    st.divider()

    # ── 2. Per-class accuracy + confusion matrix ──────────────────────────────
    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(per_class_fig(result), use_container_width=True)
    with col_r:
        st.plotly_chart(confusion_fig(result), use_container_width=True)

    # ── 3. Misclassified images ───────────────────────────────────────────────
    st.divider()
    misclassified = result.get("misclassified", [])
    st.subheader(f"Misclassified Samples — {selected_model}  ({len(misclassified)} stored)")

    if not misclassified:
        st.success("No misclassified samples stored — perfect test accuracy!")
    else:
        class_names = result["class_names"]
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            filter_true = st.multiselect(
                "Filter by true label", class_names, default=[], key="filter_true"
            )
        with filter_col2:
            filter_pred = st.multiselect(
                "Filter by predicted label", class_names, default=[], key="filter_pred"
            )

        filtered = misclassified
        if filter_true:
            filtered = [m for m in filtered if m["true_label"] in filter_true]
        if filter_pred:
            filtered = [m for m in filtered if m["pred_label"] in filter_pred]

        st.caption(f"Showing {len(filtered)} of {len(misclassified)} misclassified samples")

        cols_per_row = 4
        for row_start in range(0, min(len(filtered), 40), cols_per_row):
            row_items = filtered[row_start : row_start + cols_per_row]
            cols = st.columns(cols_per_row)
            for col, item in zip(cols, row_items):
                img_path = Path(item["path"])
                if img_path.exists():
                    with col:
                        st.image(
                            Image.open(img_path).convert("RGB"),
                            caption=f"True: {item['true_label']}\nPred: {item['pred_label']}",
                            use_container_width=True,
                        )
                else:
                    col.caption(f"Image not found:\n{img_path.name}")

        if len(filtered) > 40:
            st.caption(f"… and {len(filtered) - 40} more (apply filters to narrow down)")


if __name__ == "__main__":
    main()
