from glob import glob
import streamlit as st
import numpy as np
import torch
from utils import analytic_signal, resample_signal, format_model_name
from riftnet import RiftNet
import types
import faiss
import pandas as pd

# ---- Load file paths and filter users ----
file_paths = glob("Bluetooth_Datasets/Dataset 250 Msps/*/*/*/*")

unknown_users = {
    "4s_013004004984503_oguz_guler",
    "Note2_356261053336200_ismet_buyukkilic",
    "XperiaM5_354188070809491_firat_vural"
}

file_paths_filtered = []
user_names_filtered = []

for file_path in file_paths:
    user = format_model_name(file_path.split("\\")[2:4])
    if user not in unknown_users:
        file_paths_filtered.append(file_path)
        user_names_filtered.append(user)

# ---- Load model ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RiftNet(num_classes=30)
model.load_state_dict(torch.load('best_model_state_dict.pth', map_location=device))
model.to(device)
model.eval()

def forward_latent(self, x_long, x_short):
    x_left = self.left(x_long)
    x_right = self.right(x_short)
    x_left = torch.flatten(x_left, start_dim=1)
    x_right = torch.flatten(x_right, start_dim=1)
    x = torch.cat([x_left, x_right], dim=1)
    x = self.classifier[1](x)  # Linear(400→128)
    x = self.classifier[2](x)  # ReLU
    return x

model.forward = types.MethodType(forward_latent, model)

# ---- Load faiss index ----
index = faiss.read_index('rf_latent_db.index')

# ---- Streamlit UI ----
st.title("RF Signal Fingerprinting")
st.json({"unkown user": unknown_users})

k = st.selectbox("Select number of nearest neighbors (k):", options=[1, 3, 5, 10], index=1)
uploaded_file = st.file_uploader("Upload your RF signal file (.txt)")

if uploaded_file is not None:
    try:
        lines = uploaded_file.read().decode().splitlines()
        signal = np.array([float(line.strip()) for line in lines])

        iq = analytic_signal(signal)
        long_iq = resample_signal(iq, 4000)
        short_iq = resample_signal(iq, 625)

        long_tensor = torch.tensor(
            np.stack([np.real(long_iq), np.imag(long_iq)], axis=0),
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        short_tensor = torch.tensor(
            np.stack([np.real(short_iq), np.imag(short_iq)], axis=0),
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            latent_vector = model(long_tensor, short_tensor)  # [1, 128]

        vec = latent_vector.squeeze(0).cpu().numpy().astype('float32')

        distances, indices = index.search(vec.reshape(1, -1), k)
        closest_idx = indices[0][0]
        closest_dist = distances[0][0]

        if closest_dist < 0.5:
            label = user_names_filtered[closest_idx]
        else:
            label = "unknown"

        st.markdown(
            f"### Predicted user: "
            f"<span style='color: #4CAF50; font-weight: 700; font-size: 24px;'>{label}</span><br>"
            f"Distance: <span style='color: #888;'>{closest_dist:.4f}</span>",
            unsafe_allow_html=True
        )

        # Top k results table
        results = [(user_names_filtered[i], float(distances[0][idx])) for idx, i in enumerate(indices[0])]
        df = pd.DataFrame(results, columns=["Username", "Distance"])

        st.dataframe(df.style.highlight_min(subset=['Distance'], color='#D4EFDF'))

        # Celebration balloon after prediction
        st.balloons()

    except Exception as e:
        st.error(f"Error processing file: {e}")