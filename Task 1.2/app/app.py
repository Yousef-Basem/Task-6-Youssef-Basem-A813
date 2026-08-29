import os
import sys
import torch
from PIL import Image
import streamlit as st

# Add parent directory to path so src modules can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.feature_extractor import ImageFeatureExtractor
from src.data.preprocessor import Vocabulary
from src.models.captioner import ImageCaptioner
from src.utils.helpers import get_device, load_config


# Page configuration
st.set_page_config(
    page_title="AI Image Caption Generator",
    page_icon="📷",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_system_artifacts():
    """Load model, vocabulary, and feature extractor once."""
    device = get_device()
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    config_path = os.path.join(base_dir, "configs", "config.yaml")
    config = load_config(config_path)

    vocab_path = os.path.join(base_dir, config["data"]["vocab_path"])
    checkpoint_path = os.path.join(base_dir, config["training"]["checkpoint_dir"], "best_model.pt")

    if not os.path.exists(vocab_path) or not os.path.exists(checkpoint_path):
        return None, None, None, None, config

    vocab = Vocabulary.load(vocab_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint.get("model_config", config["model"])

    model = ImageCaptioner(
        feature_dim=cfg["feature_dim"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        vocab_size=len(vocab),
        num_layers=cfg["num_layers"],
        dropout=config["model"]["dropout"],
        decoder_type=cfg.get("decoder_type", "lstm"),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    extractor = ImageFeatureExtractor(device=device)

    return model, vocab, extractor, device, config


def main():
    st.title("📷 Production Image Caption Generator")
    st.markdown(
        "Generate natural language descriptions for any image using a **Transfer Learning CNN (ResNet-50)** encoder and an **Autoregressive LSTM** decoder trained on the Flickr8k dataset."
    )

    model, vocab, extractor, device, config = load_system_artifacts()

    # Sidebar
    st.sidebar.header("⚙️ Generation Settings")

    if model is None:
        st.error("⚠️ Model checkpoint or vocabulary not found! Please run `python train.py` first to train the model.")
        st.info("Once training finishes, refresh this page.")
        return

    decoding_method = st.sidebar.radio(
        "Decoding Strategy",
        ["Beam Search (Recommended)", "Greedy Search"],
        help="Beam search explores multiple high-probability word sequences, while greedy takes the argmax at each step.",
    )

    beam_width = 3
    if "Beam Search" in decoding_method:
        beam_width = st.sidebar.slider("Beam Width (k)", min_value=2, max_value=7, value=3, step=1)

    max_length = st.sidebar.slider("Max Caption Length", min_value=10, max_value=40, value=30, step=5)

    st.sidebar.markdown("---")
    st.sidebar.subheader("ℹ️ Model Specifications")
    st.sidebar.markdown(f"- **Vision Backbone**: Pretrained ResNet-50 (2048-d)")
    st.sidebar.markdown(f"- **Decoder**: LSTM ({config['model']['hidden_dim']}-d hidden)")
    st.sidebar.markdown(f"- **Vocabulary Size**: {len(vocab):,} tokens")
    st.sidebar.markdown(f"- **Device**: `{device}`")

    # Main UI Layout
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("1. Input Image")
        source_mode = st.radio("Choose Input Method", ["Upload Custom Image", "Select Sample Flickr8k Image"], horizontal=True)

        image_to_process = None

        if source_mode == "Upload Custom Image":
            uploaded_file = st.file_uploader("Upload an image (JPG, PNG, JPEG)", type=["jpg", "jpeg", "png"])
            if uploaded_file is not None:
                image_to_process = Image.open(uploaded_file).convert("RGB")
                st.image(image_to_process, caption="Uploaded Image", use_container_width=True)
        else:
            # Sample test images from dataset cache if available
            sample_options = {}
            dataset_dir = config["data"].get("dataset_dir")
            if not dataset_dir or not os.path.exists(dataset_dir):
                import kagglehub
                dataset_dir = kagglehub.dataset_download("adityajn105/flickr8k")

            images_dir = os.path.join(dataset_dir, config["data"]["images_dir"])
            if os.path.exists(images_dir):
                sample_files = [f for f in os.listdir(images_dir) if f.lower().endswith((".jpg", ".jpeg"))][:12]
                selected_sample = st.selectbox("Pick a Sample Image", sample_files)
                if selected_sample:
                    sample_path = os.path.join(images_dir, selected_sample)
                    image_to_process = Image.open(sample_path).convert("RGB")
                    st.image(image_to_process, caption=f"Sample: {selected_sample}", use_container_width=True)

    with col2:
        st.subheader("2. Generated Caption")
        if image_to_process is not None:
            if st.button("✨ Generate Caption", type="primary", use_container_width=True):
                with st.spinner("Extracting visual features & decoding caption..."):
                    # Extract CNN features
                    feature_tensor = extractor.extract_single(image_to_process)

                    # Generate caption
                    if "Beam Search" in decoding_method:
                        caption = model.generate_beam_search(
                            feature=feature_tensor,
                            vocabulary=vocab,
                            beam_width=beam_width,
                            max_length=max_length,
                            device=device,
                        )
                    else:
                        caption = model.generate_greedy(
                            feature=feature_tensor,
                            vocabulary=vocab,
                            max_length=max_length,
                            device=device,
                        )

                # Display result
                st.success("Caption generated successfully!")
                st.markdown(
                    f"""
                    <div style="background-color: #f0f2f6; padding: 20px; border-radius: 10px; border-left: 5px solid #ff4b4b; margin: 15px 0;">
                        <h3 style="margin: 0; color: #1e1e1e; font-size: 1.3rem;">"{caption.capitalize()}."</h3>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("### 📊 Inference Metadata")
                meta_cols = st.columns(3)
                meta_cols[0].metric("Decoding Strategy", decoding_method.split()[0])
                meta_cols[1].metric("Beam Width", beam_width if "Beam" in decoding_method else "1 (Greedy)")
                meta_cols[2].metric("Word Count", len(caption.split()))
        else:
            st.info("👈 Please upload an image or choose a sample from the left panel.")


if __name__ == "__main__":
    main()
