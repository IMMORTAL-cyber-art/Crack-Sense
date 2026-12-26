"""Model Performance section: 1,000-image benchmark, METU metadata, and U-Net evaluation metrics."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import load_settings, resolve_project_path
from src.classification.benchmark_results import load_verified_classification_benchmark
from src.segmentation.inference import get_unet_checkpoint_status


def render_model_performance(palette: dict[str, str], on_navigate) -> None:
    """Render verified model evaluation & benchmark outputs without fabricated figures."""
    st.markdown(
        """
        <div class="cs-page-header">
            <p class="cs-page-description">Registered candidate/baseline checkpoint metadata and verified validation-only results. Validation metrics are not independent test metrics.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cfg = load_settings()
    st.markdown('<div class="cs-section-header">1. Selected Candidate and Baseline — CrackUNet</div>', unsafe_allow_html=True)
    unet_status = get_unet_checkpoint_status()
    st.dataframe(pd.DataFrame([unet_status]), width="stretch", hide_index=True)
    model_registry = cfg.get("segmentation_models", {})
    registered_rows = []
    for registry_name in ("candidate", "baseline", "dataset_1695"):
        entry = model_registry.get(registry_name)
        if not entry:
            continue
        metrics = entry.get("validation_metrics", {})
        registered_rows.append({
            "Role": entry.get("role", registry_name),
            "Model": entry.get("model_version"),
            "Input": " × ".join(map(str, entry.get("input_size", []))),
            "Best epoch": entry.get("best_epoch", "N/A"),
            "Metric scope": metrics.get("scope", "Not recorded"),
            "Validation Dice": metrics.get("dice", "—"),
            "Validation IoU": metrics.get("iou", "—"),
            "Validation precision": metrics.get("precision", "—"),
            "Validation recall": metrics.get("recall", "—"),
            "Test metrics": "Not evaluated" if entry.get("test_metrics") is None else "See scoped report",
        })
    if registered_rows:
        st.dataframe(pd.DataFrame(registered_rows), width="stretch", hide_index=True)
    st.info(
        "CrackUNet-v2-384 is the current candidate; CrackUNet-v1 remains the baseline. "
        "The values above are validation-only macro metrics at original image resolution (129 validation images). "
        "No independent test evaluation has been performed."
    )

    st.caption("Candidate and baseline U-Net validation results are recorded separately. U-Net segmentation metrics are pixel-level Dice/IoU; classification metrics below are image-level label metrics and are not directly comparable.")

    st.markdown('<div class="cs-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="cs-section-header">2. Classification Benchmark — 1,000 Images</div>', unsafe_allow_html=True)
    st.caption(
        "Image-level crack/non-crack classification. This benchmark uses the supplied 700/150/150 split. "
        "Validation metrics drove checkpoint/model selection; the held-out test set was evaluated once afterward."
    )
    benchmark_cfg = cfg.get("classification_benchmark", {})
    summary_path = resolve_project_path(benchmark_cfg.get("summary_path", "")) if benchmark_cfg.get("summary_path") else None
    if summary_path is None or not summary_path.is_file():
        st.error("The registered completed classification benchmark summary is missing.")
        return
    try:
        benchmark = load_verified_classification_benchmark(summary_path)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        st.error(f"Classification benchmark artifacts failed consistency checks: {exc}")
        return

    selected_name = benchmark["selected_model"]
    if selected_name != benchmark_cfg.get("selected_model"):
        st.error("The selected classifier in settings does not match the verified benchmark artifacts.")
        return
    selected_row = next(row for row in benchmark["results"] if row["architecture"] == selected_name)
    st.success(
        f"Validation-selected classification model: **{benchmark_cfg.get('selected_model_display_name', selected_name)}** "
        f"(minimum validation loss {selected_row['best_validation_loss']:.5f}, epoch {selected_row['best_epoch']}). "
        "ResNet-50 and EfficientNet-B0 remain comparison models."
    )
    st.caption(
        f"Artifact checks passed: train {benchmark['split_counts']['train']}, validation {benchmark['split_counts']['validation']}, "
        f"test {benchmark['split_counts']['test']}; manifest labels: {benchmark['manifest_class_counts']['crack']} crack / "
        f"{benchmark['manifest_class_counts']['non_crack']} non-crack. Test predictions for all held-out images match the supplied test paths and labels and agree with saved metrics. "
        "Test results did not affect selection."
    )

    st.markdown('<div class="cs-subsection-header">Validation results and checkpoint selection</div>', unsafe_allow_html=True)
    st.caption("Validation metrics are image-level results on 150 validation images. Training loss is shown at that model's best-validation-loss epoch.")
    validation_rows = []
    for result in benchmark["results"]:
        val = result["best_validation_metrics"]
        role = "Validation-selected" if result["architecture"] == selected_name else "Comparison model"
        validation_rows.append({
            "Architecture": result["architecture"],
            "Role": role,
            "Best epoch": result["best_epoch"],
            "Training loss @ best epoch": result["best_epoch_train_loss"],
            "Validation loss": val["loss"],
            "Validation accuracy": val["accuracy"],
            "Validation precision": val["precision"],
            "Validation recall": val["recall"],
            "Validation F1": val["f1_score"],
            "Training duration (s)": result["training_time_seconds"],
            "Parameters (M)": result["parameter_count"] / 1_000_000,
            "Weights (MiB)": result["parameter_size_mb"],
            "Checkpoint (MiB)": result["checkpoint_size_bytes"] / (1024**2),
            "Peak GPU allocated (GiB)": result["peak_allocated_gib"],
            "Peak GPU reserved (GiB)": result["peak_reserved_gib"],
        })
    st.dataframe(pd.DataFrame(validation_rows), width="stretch", hide_index=True)

    st.markdown('<div class="cs-subsection-header">Final held-out test results</div>', unsafe_allow_html=True)
    st.caption("These are final independent test metrics on 150 images per model. They are reported for transparency and were not used to tune or select a model.")
    test_rows = []
    for result in benchmark["results"]:
        test = result["test_metrics"]
        cm = test["confusion_matrix"]
        test_rows.append({
            "Architecture": result["architecture"],
            "Test accuracy": test["accuracy"],
            "Test precision": test["precision"],
            "Test recall": test["recall"],
            "Test F1": test["f1_score"],
            "Test loss": test["loss"],
            "Inference (ms/image)": test["inference_ms_per_image"],
            "TN": cm["tn"], "FP": cm["fp"], "FN": cm["fn"], "TP": cm["tp"],
        })
    st.dataframe(pd.DataFrame(test_rows), width="stretch", hide_index=True)

    with st.expander("Confusion matrices and per-epoch loss history"):
        for result in benchmark["results"]:
            architecture = result["architecture"]
            st.markdown(f"**{architecture}**")
            val_cm = result["best_validation_metrics"]["confusion_matrix"]
            test_cm = result["test_metrics"]["confusion_matrix"]
            cm1, cm2 = st.columns(2)
            for column, title, cm in ((cm1, "Validation confusion matrix (150 images)", val_cm), (cm2, "Test confusion matrix (150 images)", test_cm)):
                with column:
                    st.caption(title)
                    st.dataframe(pd.DataFrame(
                        [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                        index=["Actual non_crack", "Actual crack"],
                        columns=["Predicted non_crack", "Predicted crack"],
                    ), width="stretch")
            history_frame = pd.DataFrame(result["epoch_history"]).set_index("epoch")
            st.line_chart(history_frame[["train_loss", "validation_loss"]].rename(columns={
                "train_loss": "Training loss", "validation_loss": "Validation loss"
            }))

    st.markdown('<div class="cs-subsection-header">How to read the classification metrics</div>', unsafe_allow_html=True)
    st.markdown(
        "- **Accuracy** is the share of all images classified correctly.\n"
        "- **Precision** is the share of images predicted as cracked that are truly cracked; lower precision means more false crack alarms.\n"
        "- **Recall** is the share of truly cracked images detected; lower recall means more missed cracks.\n"
        "- **F1** is the harmonic mean of precision and recall, balancing false alarms and missed cracks."
    )
    st.caption(
        "Classification accuracy measures image-level labels. It is not U-Net segmentation accuracy, Dice, or IoU. "
        f"Verified source: `{summary_path.relative_to(resolve_project_path('.'))}`."
    )