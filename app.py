
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

REPORTS_DIR = Path("reports")

METRIC_LABELS = {
    "correctness_score": "Correctness",
    "faithfulness_score": "Faithfulness",
    "relevancy_score": "Relevancy",
    "hallucination_score": "Claim support (heuristic)",
}


# ============================================================
# DATA LOADING
# ============================================================

def load_json_report(filename):
    """Load a JSON report from the reports directory."""

    file_path = REPORTS_DIR / filename

    if not file_path.exists():
        st.error(f"Report not found: {file_path}")
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError) as error:
        st.error(f"Could not load {filename}: {error}")
        return None


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MiniEval | LLM Evaluation",
    page_icon="🧪",
    layout="wide",
)

st.title("🧪 MiniEval")
st.caption("A lightweight framework for evaluating LLM-generated answers.")

st.divider()


# ============================================================
# LOAD REPORTS
# ============================================================

summary = load_json_report("evaluation_summary.json")
error_analysis = load_json_report("error_analysis.json")


if summary is None or error_analysis is None:
    st.warning(
        "Generate the evaluation and error analysis reports before "
        "opening the dashboard."
    )
    st.stop()


# ============================================================
# OVERVIEW METRICS
# ============================================================

st.header("Evaluation Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Examples",
        summary["total_examples"],
    )

with col2:
    st.metric(
        "Evaluated",
        summary["evaluated_examples"],
    )

with col3:
    st.metric(
        "Failed",
        summary["failed_examples"],
    )

with col4:
    st.metric(
        "Unsupported Claims",
        error_analysis["total_unsupported_claims"],
    )


st.divider()


# ============================================================
# EVALUATION SCORES
# ============================================================

st.subheader("Evaluation Scores")

metric_data = []

for metric, label in METRIC_LABELS.items():

    score = summary.get(metric)

    if score is not None:
        metric_data.append({
            "Metric": label,
            "Score": score,
        })


if metric_data:

    metric_df = pd.DataFrame(metric_data)

    fig = px.bar(
        metric_df,
        x="Metric",
        y="Score",
        text="Score",
        title="Average Evaluation Scores",
        range_y=[0, 1],
    )

    fig.update_traces(
        texttemplate="%{text:.3f}",
        textposition="outside",
    )

    fig.update_layout(
        yaxis_title="Score",
        xaxis_title="",
        showlegend=False,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


st.caption(
    "Scores are heuristic evaluation signals, not calibrated probabilities. "
    "The claim-support score measures the proportion of claims classified "
    "as supported by the current evaluation rules."
)


st.divider()


# ============================================================
# ERROR ANALYSIS SUMMARY
# ============================================================

st.subheader("Error Analysis")

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Examples with Low Scores",
        error_analysis["examples_with_low_scores"],
    )

    st.write("Metric Failure Counts")

    failure_counts = error_analysis["metric_failure_counts"]

    failure_df = pd.DataFrame([
        {
            "Metric": METRIC_LABELS.get(metric, metric),
            "Failures": count,
        }
        for metric, count in failure_counts.items()
    ])

    fig = px.bar(
        failure_df,
        x="Metric",
        y="Failures",
        title="Failures by Metric",
        text="Failures",
    )

    fig.update_layout(
        xaxis_title="",
        yaxis_title="Number of Failures",
        showlegend=False,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


with col2:

    st.write("Examples Requiring Attention")

    low_score_examples = error_analysis["low_score_examples"]

    if low_score_examples:

        for example in low_score_examples:

            with st.expander(
                f"Example {example['id']}: {example['question']}"
            ):

                for failure in example["failed_metrics"]:

                    label = METRIC_LABELS.get(
                        failure["metric"],
                        failure["metric"],
                    )

                    st.write(
                        f"**{label}:** "
                        f"{failure['score']:.3f} "
                        f"(threshold: {failure['threshold']:.2f})"
                    )

    else:
        st.success("No low-scoring examples found.")


st.divider()


# ============================================================
# FOOTER
# ============================================================

st.caption(
    "MiniEval | Local LLM Evaluation Framework | "
    "Powered by Python, Streamlit, Pandas and Plotly"
)
