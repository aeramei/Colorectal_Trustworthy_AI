import sys
from pathlib import Path

# Ensure the project root is available for package imports.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from PIL import Image, UnidentifiedImageError

from app.utils.model_utils import (
    CLASS_NAMES,
    predict_image,
    predict_with_mc_dropout
)

from app.utils.gradcam_utils import generate_gradcam


# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="Trustworthy CRC Histopathology AI",
    page_icon="🔬",
    layout="wide"
)


# 2. APPLICATION HEADER

st.title("🔬 Trustworthy AI for Colorectal Histopathology")

st.markdown(
    """
    **Research Demonstration Prototype**

    This application demonstrates colorectal tissue classification,
    model uncertainty estimation and Grad-CAM visual explanations.

    *Not intended for clinical diagnosis.*
    """
)

st.divider()


# 3. IMAGE UPLOAD

uploaded_file = st.file_uploader(
    "Upload a colorectal histopathology image",
    type=["png", "jpg", "jpeg", "tif", "tiff"]
)

num_passes = st.select_slider(
    "MC Dropout passes",
    options=[5, 10, 20],
    value=10
)


# 4. IMAGE ANALYSIS

if uploaded_file is not None:

    # 4.1 IMAGE VALIDATION AND LOADING

    try:

        uploaded_file.seek(0)

        # Verify that the uploaded file contains valid image data.
        with Image.open(uploaded_file) as opened_image:
            opened_image.verify()

        # Reopen the image after verification.
        uploaded_file.seek(0)

        with Image.open(uploaded_file) as opened_image:
            image = opened_image.convert("RGB")

        st.subheader("Uploaded Histopathology Image")
        st.image(image, width=350)


    except (UnidentifiedImageError, OSError, ValueError):

        st.error(
            "Invalid or corrupted image. "
            "Please upload a valid PNG, JPG, or TIFF image."
        )

        st.stop()


    # 4.2 IMAGE ANALYSIS

    if st.button("Analyze Image", type="primary"):

        try:

            with st.spinner("Analyzing image..."):

                # Deterministic ResNet50 prediction
                prediction = predict_image(image)

                # MC Dropout uncertainty estimation
                uncertainty = predict_with_mc_dropout(
                    image,
                    num_passes=num_passes
                )

                # Grad-CAM explanation
                explanation = generate_gradcam(image)

            st.success("Analysis completed.")

            st.divider()


            # 5. TISSUE CLASSIFICATION

            st.subheader("1. Tissue Classification")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Tissue",
                    prediction["predicted_class"]
                )

            with col2:
                st.metric(
                    "Deterministic Confidence",
                    f'{prediction["confidence"] * 100:.2f}%'
                )


            # 6. CLASS PROBABILITY DISTRIBUTION

            st.subheader("2. Class Probability Distribution")

            probability_df = pd.DataFrame({
                "Tissue Class": CLASS_NAMES,
                "Probability": prediction["probabilities"]
            })

            probability_df["Probability (%)"] = (
                probability_df["Probability"] * 100
            )

            # Create two probability charts
            fig, axes = plt.subplots(
                1,
                2,
                figsize=(13, 5)
            )

            # Linear scale chart

            axes[0].bar(
                probability_df["Tissue Class"],
                probability_df["Probability (%)"]
            )

            axes[0].set_title(
                "Class Probabilities (Linear Scale)"
            )

            axes[0].set_xlabel("Tissue Class")
            axes[0].set_ylabel("Probability (%)")
            axes[0].set_ylim(0, 105)

            axes[0].grid(
                axis="y",
                linestyle="--",
                alpha=0.3
            )

            # Logarithmic scale chart

            # A small positive floor prevents log(0).
            log_probabilities = np.maximum(
                probability_df["Probability (%)"].to_numpy(
                    dtype=float
                ),
                1e-8
            )

            axes[1].barh(
                probability_df["Tissue Class"],
                log_probabilities
            )

            axes[1].set_xscale("log")

            axes[1].set_title(
                "Class Probabilities (Log Scale)"
            )

            axes[1].set_xlabel("Probability (%)")
            axes[1].set_ylabel("Tissue Class")

            axes[1].set_xlim(left=1e-8)

            axes[1].grid(
                axis="x",
                linestyle="--",
                alpha=0.3
            )

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                "The logarithmic chart uses a minimum display value "
                "of 1e-8% for zero or extremely small probabilities. "
                "The exact probability table below retains the original values."
            )

            # Exact probability table

            with st.expander("View exact class probabilities"):

                st.dataframe(
                    probability_df[
                        [
                            "Tissue Class",
                            "Probability",
                            "Probability (%)"
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True
                )


            # 7. GRAD-CAM VISUAL EXPLANATION

            st.subheader("3. Grad-CAM Explanation")

            heatmap = explanation["heatmap"]

            display_image = image.resize((224, 224))

            fig, axes = plt.subplots(
                1,
                2,
                figsize=(10, 5)
            )

            # Original image
            axes[0].imshow(display_image)
            axes[0].set_title("Original Image")
            axes[0].axis("off")

            # Grad-CAM overlay
            axes[1].imshow(display_image)

            heatmap_display = axes[1].imshow(
                heatmap,
                cmap="jet",
                alpha=0.4,
                vmin=0,
                vmax=1
            )

            axes[1].set_title(
                f"Grad-CAM: {explanation['target_class']}"
            )

            axes[1].axis("off")

            fig.colorbar(
                heatmap_display,
                ax=axes[1],
                fraction=0.046,
                pad=0.04,
                label="Activation Intensity"
            )

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                "Grad-CAM highlights image regions that contribute "
                "to the selected model prediction. It is not a "
                "segmentation mask or proof of biological relevance."
            )


            # 8. MC DROPOUT UNCERTAINTY

            st.subheader("4. MC Dropout Uncertainty")

            st.write(
                "MC Dropout Prediction:",
                uncertainty["predicted_class"]
            )

            st.metric(
                "MC Dropout Confidence",
                f'{uncertainty["confidence"] * 100:.2f}%'
            )

            metric_col1, metric_col2 = st.columns(2)

            metric_col1.metric(
                "Predictive Entropy",
                f'{uncertainty["predictive_entropy"]:.6f}'
            )

            metric_col2.metric(
                "Mutual Information",
                f'{uncertainty["mutual_information"]:.6f}'
            )

            st.metric(
                "Mean Prediction Variance",
                f'{uncertainty["mean_prediction_variance"]:.6f}'
            )


            # 9. HUMAN REVIEW RECOMMENDATION

            st.subheader("5. Human Review Recommendation")

            # Provisional research demonstration rule.
            # The confidence threshold is validated only for 10 passes.

            if num_passes == 10:

                review_recommended = (
                    uncertainty["confidence"] < 0.595599
                    or uncertainty["predicted_class"] == "STR"
                )

                review_rule_description = (
                    "10-pass rule: confidence below 59.5599% "
                    "or predicted class STR."
                )

            else:

                review_recommended = (
                    uncertainty["predicted_class"] == "STR"
                )

                review_rule_description = (
                    f"{num_passes}-pass rule: predicted class STR only. "
                    "The confidence threshold has not been validated "
                    "for this pass count."
                )

            if review_recommended:

                st.warning(
                    "Human review recommended. "
                    "The prediction should be reviewed by a qualified reviewer."
                )

            else:

                st.info(
                    "No review flag triggered by the prototype rule. "
                    "This does not establish that the prediction is correct."
                )

            st.caption(
                review_rule_description
                + " This is a provisional research demonstration rule, "
                "not a clinically validated decision threshold."
            )


            # 10. RESEARCH DISCLAIMER

            st.divider()

            st.markdown(
                """
                **Research Disclaimer**

                This prototype is intended for academic research and
                demonstration purposes only. Predictions, confidence
                values, uncertainty estimates and Grad-CAM explanations
                should not be interpreted as clinical diagnoses.
                """
            )


        except Exception:

            st.error(
                "An unexpected error occurred during image analysis. "
                "Please check the uploaded image and try again."
            )

            st.info(
                "The error has been handled by the application. "
                "Detailed technical information is available in the terminal."
            )

            # Print technical details in the terminal for debugging.
            import traceback
            traceback.print_exc()


else:

    st.info("Upload an image to begin the analysis.")
