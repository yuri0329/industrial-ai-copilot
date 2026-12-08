
import os
import io
import json
import pandas as pd
import altair as alt
import streamlit as st

from pathlib import Path
from PIL import Image, ImageOps
from mlflow.tracking import MlflowClient

from src.aws_storage import run_storage_demo
from src.optimization import optimize_conditions
from src.vision import predict_image
from src.rag import answer_question
from src.databricks_client import (
    get_pipeline_summary,
    get_predictions
)


# Project paths
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"


# Page configuration
st.set_page_config(
    page_title="Industrial AI Copilot",
    page_icon="🏭",
    layout="wide"
)

st.title("Industrial AI Copilot")
st.caption(
    "Intelligent Process Optimization "
    "| Vision AI | RAG | MLOps"
)


# Sidebar
with st.sidebar:

    st.header("System Information")

    st.success("Optimization Model: Ready")
    st.success("Vision Model: Ready")
    st.success("Vector DB: Configured")

    if os.getenv("GEMINI_API_KEY"):
        st.success("Gemini API Key: Configured")
    else:
        st.warning("Gemini: Retrieval-only mode")

    st.divider()

    st.markdown("""
    **Technology Stack**

    - XGBoost
    - Constraint-based Optimization
    - HOG + SVM
    - ChromaDB
    - FastEmbed
    - Gemini
    - MLflow
    - Docker
    - Streamlit
    """)

    st.caption("CPU-based AI System")
    st.caption("Research & Portfolio Prototype")


# Model performance
with open(MODEL_DIR / "metrics.json") as f:
    metrics = json.load(f)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
c2.metric("AUROC", f"{metrics['auroc']:.2%}")
c3.metric("F1-score", f"{metrics['f1']:.2%}")
c4.metric("Recall", f"{metrics['recall']:.2%}")

st.divider()


# Service tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Process Optimization",
    "Vision AI",
    "Knowledge Assistant",
    "MLOps",
    "Data Engineering",
    "Cloud Storage"
])


# =====================================
# 1. Process Optimization
# =====================================
with tab1:

    st.header("AI-driven Process Optimization")

    st.write(
        "Predict machine failure risk and "
        "recommend operating conditions."
    )

    samples = pd.read_csv(
        MODEL_DIR / "test_samples.csv"
    )

    samples = samples.sort_values(
        "predicted_risk",
        ascending=False
    ).reset_index(drop=True)

    sample_idx = st.selectbox(
        "Select operating sample",
        options=list(range(len(samples))),
        format_func=lambda i: (
            f"Sample {i + 1} | "
            f"Risk: {samples.iloc[i]['predicted_risk']:.2%}"
        )
    )

    current = samples.iloc[sample_idx]

    st.subheader("Current Operating Conditions")
    st.dataframe(
        current.to_frame("Value"),
        use_container_width=True
    )

    if st.button(
        "Run AI Optimization",
        key="optimization"
    ):

        try:

            result, before, after, reduction, count = (
                optimize_conditions(current)
            )

            a, b, c = st.columns(3)

            a.metric(
                "Current Risk",
                f"{before:.2%}"
            )

            b.metric(
                "Optimized Risk",
                f"{after:.2%}"
            )

            c.metric(
                "Predicted Risk Reduction",
                f"{reduction:.2f}%"
            )

            st.subheader("Recommended Conditions")

            st.dataframe(
                result.round(4),
                use_container_width=True
            )

            # Risk comparison: baseline vs. optimized conditions
            chart_data = pd.DataFrame({
                "Condition": ["Current", "Optimized"],
                "Risk Score": [float(before), float(after)]
            })

            base = alt.Chart(chart_data).encode(
                x=alt.X(
                    "Condition:N",
                    sort=["Current", "Optimized"],
                    title=None,
                    axis=alt.Axis(labelAngle=0, labelFontSize=13)
                ),
                y=alt.Y(
                    "Risk Score:Q",
                    title="Predicted Risk Score",
                    scale=alt.Scale(domain=[0, 1], nice=False),
                    axis=alt.Axis(format=".1f")
                )
            )

            bars = base.mark_bar(
                size=100,
                cornerRadiusTopLeft=5,
                cornerRadiusTopRight=5
            ).encode(
                color=alt.Color(
                    "Condition:N",
                    scale=alt.Scale(
                        domain=["Current", "Optimized"],
                        range=["#E57373", "#4CAF80"]
                    ),
                    legend=None
                ),
                tooltip=[
                    alt.Tooltip("Condition:N"),
                    alt.Tooltip("Risk Score:Q", format=".4f")
                ]
            )

            labels = base.mark_text(
                dy=-10,
                fontSize=14,
                fontWeight="bold",
                color="#FFFFFF"
            ).encode(
                text=alt.Text(
                    "Risk Score:Q",
                    format=".4f"
                )
            )

            risk_chart = (bars + labels).properties(
                height=350,
                padding={"top": 24, "bottom": 5, "left": 5, "right": 5}
            )

            st.altair_chart(
                risk_chart,
                use_container_width=True
            )

            st.caption(
                "Colors distinguish current and optimized conditions; "
                "green does not indicate a validated safe operating state."
            )

            st.caption(
                f"Feasible candidates: {count}"
            )

            st.download_button(
                "Download Optimization Result",
                result.to_csv(),
                file_name="optimization_result.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(str(e))

    st.warning(
        "Prototype only. Predicted risk reduction "
        "does not represent validated industrial "
        "performance or safety limits."
    )



# =====================================
# 2. Vision AI
# =====================================
with tab2:

    st.header("Industrial Vision Inspection")

    st.write(
        "Classify industrial product images "
        "as normal or defective."
    )

    uploaded = st.file_uploader(
        "Upload Product Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:

        image_bytes = uploaded.getvalue()

        input_image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        if st.button(
            "Run Vision Inspection",
            key="vision"
        ):

            try:

                result = predict_image(
                    io.BytesIO(image_bytes)
                )

                is_defective = (
                    result["prediction"] == 1
                )

                status_color = (
                    "#E57373"
                    if is_defective
                    else "#4CAF80"
                )

                status_label = (
                    "DEFECTIVE PRODUCT"
                    if is_defective
                    else "NORMAL PRODUCT"
                )

                result_image = ImageOps.expand(
                    input_image,
                    border=8,
                    fill=status_color
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.image(
                        input_image,
                        caption="Original Image",
                        use_container_width=True
                    )

                with col2:

                    st.image(
                        result_image,
                        caption="Inspection Result",
                        use_container_width=True
                    )

                st.markdown(
                    f"""
                    <div style="
                        border: 2px solid {status_color};
                        border-radius: 10px;
                        padding: 18px;
                        text-align: center;
                        color: {status_color};
                        font-size: 24px;
                        font-weight: bold;
                    ">
                        {status_label}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.metric(
                    "SVM Decision Score",
                    f"{result['decision_score']:.4f}"
                )

                st.caption(
                    "Decision score is not a probability. "
                    "The colored border indicates "
                    "image-level classification."
                )

            except Exception as e:

                st.error(str(e))

        else:

            st.image(
                input_image,
                caption="Input Image",
                width=300
            )

    st.divider()

    st.subheader("Vision Model Performance")

    st.caption(
        "Pre-trained Model | Held-out Test Dataset"
    )

    st.info(
        "These metrics represent the overall "
        "performance of the pre-trained model, "
        "not the uploaded image."
    )

    with open(
        MODEL_DIR / "vision_metrics.json"
    ) as f:

        vision_metrics = json.load(f)

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "AUROC"
    ]

    metric_values = [
        vision_metrics["accuracy"],
        vision_metrics["precision"],
        vision_metrics["recall"],
        vision_metrics["f1"],
        vision_metrics["auroc"]
    ]

    cols = st.columns(5)

    for i, (name, value) in enumerate(
        zip(metric_names, metric_values)
    ):

        cols[i].metric(
            name,
            f"{value:.2%}"
        )

    performance_df = pd.DataFrame({
        "Metric": metric_names,
        "Score": metric_values
    })

    base = alt.Chart(performance_df).encode(
        y=alt.Y(
            "Metric:N",
            sort=metric_names,
            title=None
        ),
        x=alt.X(
            "Score:Q",
            scale=alt.Scale(
                domain=[0, 1.12],
                nice=False
            ),
            axis=alt.Axis(
                format=".0%",
                values=[0, 0.25, 0.5, 0.75, 1]
            ),
            title="Performance"
        )
    )

    bars = base.mark_bar(
        color="#64B5F6",
        size=28,
        cornerRadiusEnd=5
    )

    labels = base.mark_text(
        align="left",
        dx=8,
        fontSize=14,
        fontWeight="bold",
        color="#FFFFFF"
    ).encode(
        text=alt.Text(
            "Score:Q",
            format=".2%"
        )
    )

    st.altair_chart(
        (bars + labels).properties(
            height=280
        ),
        use_container_width=True
    )

    st.caption(
        "HOG + SVM | Magnetic Tile Defect Classification"
    )


# =====================================
# 3. RAG Knowledge Assistant
# =====================================
with tab3:

    st.header("Industrial Knowledge Assistant")

    st.write(
        "Document-grounded question answering "
        "with Gemini and ChromaDB."
    )

    st.caption(
        "Retrieval-Augmented Generation | "
        "FastEmbed | ChromaDB | Gemini"
    )

    with st.form("rag_form"):

        question = st.text_area(
            "Ask a question",
            placeholder=(
                "What are the objectives and "
                "constraints of process optimization?"
            ),
            height=100
        )

        submitted = st.form_submit_button(
            "Generate Answer",
            type="primary"
        )

    if submitted and question.strip():

        with st.spinner(
            "Retrieving documents and generating answer..."
        ):

            try:

                result = answer_question(question)

                st.session_state["rag_result"] = result

            except Exception as e:

                st.session_state.pop("rag_result", None)
                st.error(str(e))

    if "rag_result" in st.session_state:

        result = st.session_state["rag_result"]

        st.divider()

        st.subheader("AI Generated Answer")

        if result["mode"] == "rag":

            st.success(
                "RAG Mode | Gemini + Retrieved Documents"
            )

        else:

            st.warning(
                "Retrieval-only Mode"
            )

        st.markdown(result["answer"])

        st.divider()

        st.subheader("Retrieved Sources")

        st.metric(
            "Retrieved Documents",
            len(result["sources"])
        )

        for i, source in enumerate(result["sources"]):

            with st.expander(
                f"Source {i + 1}: "
                f"{source['document']} "
                f"| Page {source['page']}",
                expanded=(i == 0)
            ):

                st.write(source["text"])

                st.caption(
                    f"Retrieval Distance: "
                    f"{source['distance']:.4f}"
                )

                if source["is_demo"]:

                    st.info("Demonstration Document")

    st.caption(
        "Gemini is called only when "
        "Generate Answer is submitted."
    )



# =====================================
# 4. MLOps
# =====================================
with tab4:

    st.header("MLOps Experiment Tracking")

    st.caption(
        "MLflow | Experiment Management | "
        "Model Artifacts"
    )

    # ---------------------------------
    # Predictive AI Performance
    # ---------------------------------
    st.subheader("Predictive AI Metrics")

    st.caption(
        "XGBoost | Held-out Test Dataset"
    )

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "AUROC",
        "Average Precision"
    ]

    metric_values = [
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        metrics["auroc"],
        metrics["pr_auc_ap"]
    ]

    performance_df = pd.DataFrame({
        "Metric": metric_names,
        "Score": metric_values
    })

    base = alt.Chart(performance_df).encode(
        y=alt.Y(
            "Metric:N",
            sort=metric_names,
            title=None,
            axis=alt.Axis(
                labelFontSize=12
            )
        ),
        x=alt.X(
            "Score:Q",
            scale=alt.Scale(
                domain=[0, 1.12],
                nice=False
            ),
            axis=alt.Axis(
                format=".0%",
                values=[0, 0.25, 0.5, 0.75, 1],
                labelFontSize=12
            ),
            title="Performance"
        )
    )

    bars = base.mark_bar(
        color="#64B5F6",
        size=28,
        cornerRadiusEnd=5
    ).encode(
        tooltip=[
            alt.Tooltip("Metric:N"),
            alt.Tooltip(
                "Score:Q",
                format=".2%"
            )
        ]
    )

    labels = base.mark_text(
        align="left",
        dx=8,
        fontSize=14,
        fontWeight="bold",
        color="#FFFFFF"
    ).encode(
        text=alt.Text(
            "Score:Q",
            format=".2%"
        )
    )

    st.altair_chart(
        (bars + labels).properties(
            height=320
        ),
        use_container_width=True
    )

    st.divider()

    # ---------------------------------
    # MLflow Experiment History
    # ---------------------------------
    st.subheader("MLflow Experiment History")

    st.caption(
        "Local MLflow | Training and "
        "Optimization Experiment Tracking"
    )

    try:

        client = MlflowClient(
            tracking_uri=f"sqlite:///{ROOT / 'mlflow.db'}"
        )

        experiments = client.search_experiments()

        experiment_ids = [
            exp.experiment_id
            for exp in experiments
        ]

        experiment_names = {
            exp.experiment_id: exp.name
            for exp in experiments
        }

        rows = []

        if experiment_ids:

            runs = client.search_runs(
                experiment_ids=experiment_ids,
                max_results=30
            )

            for run in runs:

                rows.append({
                    "Experiment": experiment_names.get(
                        run.info.experiment_id
                    ),
                    "Run": run.data.tags.get(
                        "mlflow.runName", ""
                    ),
                    "Status": run.info.status,
                    "Run ID": run.info.run_id,
                    **run.data.metrics
                })

        runs_df = pd.DataFrame(rows)

        if not runs_df.empty:

            total_runs = len(runs_df)

            finished_runs = int(
                (runs_df["Status"] == "FINISHED").sum()
            )

            failed_runs = int(
                (runs_df["Status"] == "FAILED").sum()
            )

            # Experiment summary
            summary_items = [
                ("Total Runs", total_runs, "#FFFFFF"),
                ("Finished", finished_runs, "#4CAF80"),
                ("Failed", failed_runs, "#E57373")
            ]

            summary_cols = st.columns(3)

            for col, (label, value, color) in zip(
                summary_cols, summary_items
            ):

                with col:

                    html = (
                        '<div style="'
                        'border: 1px solid #555555;'
                        'border-radius: 10px;'
                        'padding: 20px;'
                        'text-align: center;'
                        '">'
                        '<div style="'
                        'font-size: 16px;'
                        'color: #BBBBBB;'
                        'margin-bottom: 8px;'
                        '">'
                        f'{label}'
                        '</div>'
                        '<div style="'
                        'font-size: 36px;'
                        'font-weight: bold;'
                        f'color: {color};'
                        '">'
                        f'{value}'
                        '</div>'
                        '</div>'
                    )

                    st.markdown(
                        html,
                        unsafe_allow_html=True
                    )

            st.caption(
                "Summary of the latest retrieved runs "
                "(up to 30 runs)."
            )



            # Experiment status colors
            def style_status(value):

                colors = {
                    "FINISHED": "#4CAF80",
                    "FAILED": "#E57373",
                    "RUNNING": "#64B5F6",
                    "KILLED": "#FFB74D",
                    "SCHEDULED": "#B39DDB"
                }

                color = colors.get(
                    value, "#FFFFFF"
                )

                return (
                    f"color: {color}; "
                    "font-weight: bold;"
                )

            # Compatible with pandas Styler
            styled_runs = runs_df.style

            if hasattr(styled_runs, "map"):

                styled_runs = styled_runs.map(
                    style_status,
                    subset=["Status"]
                )

            else:

                styled_runs = styled_runs.applymap(
                    style_status,
                    subset=["Status"]
                )

            st.dataframe(
                styled_runs,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Both successful and failed runs "
                "are retained for experiment traceability."
            )

        else:

            st.info(
                "No experiment history found."
            )

    except Exception as e:

        st.warning(
            f"MLflow connection error: {e}"
        )

    st.divider()

    # ---------------------------------
    # Model Artifacts
    # ---------------------------------
    st.subheader("Model Artifacts")

    st.caption(
        "Trained Models | Evaluation Metrics | "
        "Prediction Results"
    )

    files = []

    # Artifacts used by the final application
    active_artifacts = {
        "xgboost_model.pkl",
        "vision_model.pkl",
        "metrics.json",
        "vision_metrics.json",
        "test_samples.csv",
        "optimization_result.csv",
        "vision_predictions.csv"
    }

    if MODEL_DIR.exists():

        for path in sorted(MODEL_DIR.iterdir()):

            if (
                path.is_file()
                and path.name in active_artifacts
            ):

                if path.suffix == ".pkl":

                    artifact_type = "Trained Model"

                elif path.suffix == ".json":

                    artifact_type = "Evaluation Metrics"

                elif path.suffix == ".csv":

                    artifact_type = "Prediction Data"

                else:

                    artifact_type = "Other"

                files.append({
                    "File": path.name,
                    "Type": artifact_type,
                    "Size (KB)": round(
                        path.stat().st_size / 1024, 2
                    )
                })

    artifacts_df = pd.DataFrame(files)

    if not artifacts_df.empty:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Artifacts",
            len(artifacts_df)
        )

        c2.metric(
            "Trained Models",
            int(
                (
                    artifacts_df["Type"]
                    == "Trained Model"
                ).sum()
            )
        )

        c3.metric(
            "Total Size",
            f"{artifacts_df['Size (KB)'].sum():,.2f} KB"
        )

        st.dataframe(
            artifacts_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No model artifacts found."
        )


st.divider()

st.caption(
    "Industrial AI Copilot | "
    "AI Optimization · Vision AI · RAG · "
    "MLOps · Data Engineering · Cloud Storage"
)


# =====================================
# 5. Data Engineering
# =====================================
with tab5:

    st.header("Cloud Data Engineering")

    st.caption(
        "Databricks | PySpark | Delta Lake "
        "| Unity Catalog"
    )

    if st.button("Load Databricks Data"):

        try:

            with st.spinner(
                "Connecting to Databricks..."
            ):

                summary = get_pipeline_summary()
                predictions = get_predictions()

                st.session_state["db_summary"] = summary
                st.session_state["db_predictions"] = predictions

            st.success("Databricks data loaded successfully.")

        except Exception as e:

            st.error(str(e))

    if "db_summary" in st.session_state:

        summary = st.session_state["db_summary"]

        st.subheader("Medallion Architecture")

        cols = st.columns(4)

        for i, layer in enumerate([
            "Bronze",
            "Silver",
            "Gold",
            "Inference"
        ]):

            rows = summary.loc[
                summary["layer"] == layer,
                "rows"
            ]

            if not rows.empty:

                cols[i].metric(
                    layer,
                    f"{int(rows.iloc[0]):,}"
                )

        
        # Medallion Architecture Visualization
        layer_order = [
            "Bronze",
            "Silver",
            "Gold",
            "Inference"
        ]

        layer_colors = [
            "#CD9965",
            "#BFC5CE",
            "#E9C54B",
            "#4CAF80"
        ]

        chart_df = summary.copy()

        chart_df["rows"] = pd.to_numeric(
            chart_df["rows"]
        )

        max_rows = max(
            float(chart_df["rows"].max()), 1
        )

        base = alt.Chart(chart_df).encode(
            x=alt.X(
                "layer:N",
                sort=layer_order,
                title=None,
                axis=alt.Axis(
                    labelAngle=0,
                    labelFontSize=13
                )
            ),
            y=alt.Y(
                "rows:Q",
                title="Number of Records",
                scale=alt.Scale(
                    domain=[0, max_rows * 1.15],
                    nice=False
                ),
                axis=alt.Axis(
                    format=",d",
                    labelFontSize=12
                )
            )
        )

        bars = base.mark_bar(
            size=100,
            cornerRadiusTopLeft=5,
            cornerRadiusTopRight=5
        ).encode(
            color=alt.Color(
                "layer:N",
                scale=alt.Scale(
                    domain=layer_order,
                    range=layer_colors
                ),
                legend=None
            ),
            tooltip=[
                alt.Tooltip(
                    "layer:N",
                    title="Pipeline Layer"
                ),
                alt.Tooltip(
                    "rows:Q",
                    title="Records",
                    format=",d"
                )
            ]
        )

        labels = base.mark_text(
            dy=-12,
            fontSize=14,
            fontWeight="bold",
            color="#FFFFFF"
        ).encode(
            text=alt.Text(
                "rows:Q",
                format=",d"
            )
        )

        st.altair_chart(
            (bars + labels).properties(
                height=350
            ),
            use_container_width=True
        )

        st.caption(
            "Databricks | Data Processing "
            "& Batch Inference"
        )


        st.subheader("Batch Inference Results")

        predictions = st.session_state["db_predictions"]

        st.dataframe(
            predictions,
            use_container_width=True
        )

        if "model_version" in predictions.columns:

            versions = predictions["model_version"].dropna().unique()

            version_text = ", ".join(
                str(v) for v in versions
            )

            st.metric(
                "Registered Model Version",
                version_text
            )

            st.caption(
                "Unity Catalog | Registered Model"
            )

        st.subheader("Top 20 High-risk Samples")

        st.caption(
            "Ranked by predicted machine failure risk"
        )

        
        risk_df = (
            predictions
            .sort_values(
                "predicted_risk",
                ascending=False
            )
            .head(20)
            .copy()
            .reset_index(drop=True)
        )

        risk_df["Sample"] = risk_df.index + 1

        risk_chart = alt.Chart(risk_df).mark_bar(
            color="#E57373",
            cornerRadiusTopLeft=4,
            cornerRadiusTopRight=4
        ).encode(
            x=alt.X(
                "Sample:O",
                title="Risk Rank",
                sort="ascending",
                axis=alt.Axis(labelAngle=0)
            ),
            y=alt.Y(
                "predicted_risk:Q",
                title="Predicted Risk Score",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%")
            ),
            tooltip=[
                alt.Tooltip("Sample:O"),
                alt.Tooltip(
                    "predicted_risk:Q",
                    title="Predicted Risk",
                    format=".2%"
                )
            ]
        ).properties(
            height=300
        )

        st.altair_chart(
            risk_chart,
            use_container_width=True
        )


        st.download_button(
            "Download Predictions",
            predictions.to_csv(index=False),
            file_name="databricks_predictions.csv",
            mime="text/csv"
        )

    st.info(
        "Databricks Free Edition | On-demand data retrieval"
    )


# =====================================
# 6. Cloud Storage
# =====================================

with tab6:

    st.header("AWS S3 Artifact Management")

    st.caption(
        "AWS S3 | Boto3 | Moto"
    )

    st.info(
        "Local AWS S3 simulation. "
        "No real AWS resources are created."
    )

    if st.button("Run S3 Storage Test"):

        try:

            with st.spinner("Testing S3 storage..."):

                results = run_storage_demo()

                st.session_state[
                    "s3_results"
                ] = results

            st.success("AWS S3 Mock Test: PASS")

        except Exception as e:

            st.error(str(e))

    
    if "s3_results" in st.session_state:

        df = pd.DataFrame(
            st.session_state["s3_results"]
        )

        integrity_pass = (
            not df.empty
            and df["integrity"].eq("PASS").all()
        )

        integrity_status = (
            "PASS" if integrity_pass else "FAIL"
        )

        integrity_color = (
            "#4CAF80" if integrity_pass else "#E57373"
        )

        # Storage summary
        summary_items = [
            ("Artifacts", len(df), "#FFFFFF"),
            (
                "Storage (KB)",
                f"{df['size_kb'].sum():,.2f}",
                "#FFFFFF"
            ),
            (
                "Integrity",
                integrity_status,
                integrity_color
            )
        ]

        cols = st.columns(3)

        for col, (label, value, color) in zip(
            cols, summary_items
        ):

            with col:

                html = (
                    '<div style="'
                    'border: 1px solid #555555;'
                    'border-radius: 10px;'
                    'padding: 20px;'
                    'text-align: center;'
                    '">'
                    '<div style="'
                    'font-size: 16px;'
                    'color: #BBBBBB;'
                    'margin-bottom: 8px;'
                    '">'
                    f'{label}'
                    '</div>'
                    '<div style="'
                    'font-size: 36px;'
                    'font-weight: bold;'
                    f'color: {color};'
                    '">'
                    f'{value}'
                    '</div>'
                    '</div>'
                )

                st.markdown(
                    html,
                    unsafe_allow_html=True
                )

        st.divider()

        st.subheader("S3 Artifact Registry")

        st.caption(
            "Object Versioning | Upload & Download "
            "| SHA-256 Integrity Verification"
        )

        display_df = df.rename(columns={
            "artifact": "Artifact",
            "size_kb": "Size (KB)",
            "version_id": "Version ID",
            "integrity": "Integrity"
        })

        def style_integrity(value):

            color = (
                "#4CAF80"
                if value == "PASS"
                else "#E57373"
            )

            return (
                f"color: {color}; "
                "font-weight: bold;"
            )

        styled_df = display_df.style.format({
            "Size (KB)": "{:.2f}"
        })

        if hasattr(styled_df, "map"):

            styled_df = styled_df.map(
                style_integrity,
                subset=["Integrity"]
            )

        else:

            styled_df = styled_df.applymap(
                style_integrity,
                subset=["Integrity"]
            )

        st.dataframe(
            styled_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "AWS S3 API compatibility validated "
            "using Moto in a local environment."
        )

