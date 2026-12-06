import json
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import yfinance as yf
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import models, transforms

APP_DIR = Path(__file__).resolve().parent
ARTIFACTS = APP_DIR / "artifacts"
CNN_PATH = ARTIFACTS / "vegetable_images_classificator.pth"
LSTM_PATH = ARTIFACTS / "lstm_cvx_model.pth"
CLASSES_PATH = ARTIFACTS / "class_names.json"

st.set_page_config(page_title="Vision & Finance AI", page_icon="🌿", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --ink: #20372d;
        --muted: #718078;
        --forest: #244b3b;
        --leaf: #739b68;
        --cream: #f5f6ef;
        --line: #e4e9df;
        --orange: #d8894a;
    }
    .stApp { background: var(--cream); color: var(--ink); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background: #edf1e8; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: var(--forest); }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { color: var(--ink); }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
    .brandbar {
        display: flex; align-items: center; justify-content: space-between;
        gap: 1rem; padding: 1.35rem 1.6rem; margin-bottom: 1.6rem;
        color: #f7f8f2; background: var(--forest); border-radius: 20px;
        box-shadow: 0 12px 30px rgba(36, 75, 59, .12);
    }
    .brandbar .eyebrow {
        margin: 0 0 .45rem; color: #c4d7bb; font-size: .72rem;
        font-weight: 700; letter-spacing: .14em; text-transform: uppercase;
    }
    .brandbar h1 { margin: 0; color: #fff; font-size: clamp(1.5rem, 3vw, 2.2rem); }
    .brandbar p { margin: .45rem 0 0; color: #d7e2d4; font-size: .95rem; }
    .brand-pill {
        padding: .55rem .85rem; border: 1px solid rgba(255,255,255,.25);
        border-radius: 999px; color: #edf4e9; font-size: .78rem;
        font-weight: 650; white-space: nowrap;
    }
    h2, h3 { color: var(--forest); letter-spacing: -.025em; }
    [data-testid="stMetric"] {
        padding: 1rem 1.1rem; background: #fff; border: 1px solid var(--line);
        border-radius: 16px; box-shadow: 0 5px 16px rgba(32,55,45,.035);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--forest); }
    div.stButton > button, div.stDownloadButton > button {
        min-height: 2.8rem; border: 0; border-radius: 10px;
        background: var(--forest); color: #fff; font-weight: 650;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        background: #35654e; color: #fff; border: 0;
    }
    [data-testid="stFileUploader"], [data-testid="stDataFrame"] {
        border-radius: 14px;
    }
    [data-testid="stAlert"] { border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

class LSTMModel(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=1, output_dim=1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])

@st.cache_resource
def load_cnn():
    if not CNN_PATH.exists():
        raise FileNotFoundError(f"Poids CNN introuvables : {CNN_PATH}")
    if not CLASSES_PATH.exists():
        raise FileNotFoundError(
            f"Fichier des classes introuvable : {CLASSES_PATH}. "
            "Génère-le avec export_classes.py (voir README)."
        )
    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    if len(classes) != 4:
        raise ValueError(f"4 classes attendues, {len(classes)} trouvées dans class_names.json.")
    model = models.mobilenet_v3_large(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    state = torch.load(CNN_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, classes

@st.cache_resource
def load_lstm():
    if not LSTM_PATH.exists():
        raise FileNotFoundError(f"Poids LSTM introuvables : {LSTM_PATH}")
    numpy_scalar = (
        np._core.multiarray.scalar
        if hasattr(np, "_core")
        else np.core.multiarray.scalar
    )
    with torch.serialization.safe_globals([numpy_scalar]):
        checkpoint = torch.load(
            LSTM_PATH, map_location="cpu", weights_only=False
        )
    model = LSTMModel(input_dim=1, hidden_dim=32, num_layers=1, output_dim=1)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    mu = float(checkpoint["mu"])
    sigma = float(checkpoint["sigma"])
    seq_length = int(checkpoint["seq_length"])
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("L'écart-type sigma sauvegardé dans le checkpoint est invalide.")
    return model, mu, sigma, seq_length

image_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

def forecast_market_days(last_date, horizon):
    """Renvoie les prochaines séances NYSE, en tenant compte des jours fériés."""
    try:
        import pandas_market_calendars as mcal
        cal = mcal.get_calendar("NYSE")
        start = (pd.Timestamp(last_date) + pd.Timedelta(days=1)).date()
        end = (pd.Timestamp(last_date) + pd.Timedelta(days=60)).date()
        sessions = cal.schedule(start_date=start, end_date=end).index
        return pd.DatetimeIndex(sessions[:horizon])
    except Exception:
        # Repli : jours ouvrés, sans calendrier des jours fériés.
        return pd.bdate_range(pd.Timestamp(last_date) + pd.offsets.BDay(1), periods=horizon)

def fetch_cvx_history():
    data = yf.download(
        "CVX", start="2010-01-01", auto_adjust=True,
        progress=False, threads=False
    )
    if data is None or data.empty:
        raise RuntimeError("Yahoo Finance n'a renvoyé aucune donnée pour CVX.")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    if "Close" not in data.columns:
        raise RuntimeError("La colonne Close est absente des données téléchargées.")
    prices = data["Close"].dropna().astype(float)
    prices = prices[~prices.index.duplicated(keep="last")].sort_index()
    if len(prices) < 10:
        raise RuntimeError("Historique CVX insuffisant pour le LSTM.")
    return prices

def recursive_forecast(model, prices, mu, sigma, seq_length, horizon):
    """Prévoit les rendements normalisés puis reconstruit récursivement les prix."""
    values = prices.to_numpy(dtype=np.float64)
    log_returns = np.diff(np.log(values))
    if len(log_returns) < seq_length:
        raise ValueError(f"Il faut au moins {seq_length + 1} cours historiques.")
    scaled_window = ((log_returns[-seq_length:] - mu) / sigma).astype(np.float32)
    current_price = float(values[-1])
    predicted_prices = []
    predicted_returns = []

    for _ in range(horizon):
        x = torch.tensor(scaled_window, dtype=torch.float32).view(1, seq_length, 1)
        with torch.no_grad():
            pred_scaled = float(model(x).item())
        pred_log_return = pred_scaled * sigma + mu
        current_price = current_price * float(np.exp(pred_log_return))
        predicted_prices.append(current_price)
        predicted_returns.append(pred_log_return)
        scaled_window = np.append(scaled_window[1:], np.float32(pred_scaled))

    return np.array(predicted_prices), np.array(predicted_returns)

st.markdown(
    """
    <div class="brandbar">
      <div>
        <p class="eyebrow">Veggie Vault · Intelligence végétale & marchés</p>
        <h1>Des données fraîches, des décisions éclairées.</h1>
        <p>Classification d’images et prévisions du marché dans un espace unique.</p>
      </div>
      <span class="brand-pill">●&nbsp; Espace d’analyse</span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("🌱 Veggie Vault")
    st.caption("Votre espace d’analyse")
    st.divider()
    page = st.radio("Choisir un module", ["Classification végétale (CNN)", "Prévision Chevron (LSTM)"])
    st.divider()
    st.caption("Modèles IA · CNN & LSTM")

if page == "Classification végétale (CNN)":
    st.header("Classification de plusieurs images")
    st.write("Importe plusieurs images de légumes. Le modèle MobileNetV3 Large les classe individuellement.")
    uploads = st.file_uploader(
        "Sélectionner une ou plusieurs images",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True
    )
    if uploads:
        try:
            model, class_names = load_cnn()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)
            results = []
            cols = st.columns(3)
            for idx, uploaded in enumerate(uploads):
                image = Image.open(uploaded).convert("RGB")
                tensor = image_transform(image).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits = model(tensor)
                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                best_idx = int(np.argmax(probs))
                results.append({
                    "Image": uploaded.name,
                    "Classe prédite": class_names[best_idx],
                    "Confiance": float(probs[best_idx]),
                })
                with cols[idx % 3]:
                    st.image(image, caption=uploaded.name, use_container_width=True)
                    st.markdown(f"**Prédiction : {class_names[best_idx]}**")
                    st.metric("Confiance", f"{probs[best_idx] * 100:.2f} %")
                    with st.expander("Probabilités par classe"):
                        for name, prob in sorted(zip(class_names, probs), key=lambda x: x[1], reverse=True):
                            st.write(f"{name} : {prob * 100:.2f} %")
                            st.progress(float(prob))
            st.subheader("Récapitulatif")
            result_df = pd.DataFrame(results)
            st.dataframe(
                result_df.style.format({"Confiance": "{:.2%}"}),
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "Télécharger les résultats (CSV)",
                result_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="classification_vegetaux.csv",
                mime="text/csv"
            )
        except Exception as exc:
            st.error(f"Impossible de lancer la classification : {exc}")
    else:
        st.info("Ajoute des images pour afficher les prédictions.")

else:
    st.header("Prévision du marché · Chevron (CVX)")
    st.write(
        "Le LSTM prédit un rendement logarithmique à une séance. "
        "Pour plusieurs séances, l'application réinjecte chaque rendement prédit dans la fenêtre suivante."
    )
    horizon_label = st.radio(
        "Horizon de prévision",
        ["Une semaine ouvrée (5 séances)", "Un mois de bourse (22 séances)"],
        horizontal=True
    )
    horizon = 5 if horizon_label.startswith("Une semaine") else 22

    if st.button("Calculer la prévision", type="primary"):
        try:
            with st.spinner("Chargement du modèle et récupération de l'historique CVX..."):
                model, mu, sigma, seq_length = load_lstm()
                history = fetch_cvx_history()
                predicted, returns = recursive_forecast(
                    model, history, mu, sigma, seq_length, horizon
                )
                dates = forecast_market_days(history.index[-1], horizon)

            forecast_df = pd.DataFrame({
                "Date": dates.date,
                "Cours prédit (USD)": predicted,
                "Rendement prédit (%)": (np.exp(returns) - 1) * 100,
            })
            last_price = float(history.iloc[-1])
            last_date = history.index[-1].date()
            final_price = float(predicted[-1])
            variation = (final_price / last_price - 1) * 100

            c1, c2, c3 = st.columns(3)
            c1.metric("Dernier cours disponible", f"${last_price:,.2f}", help=f"Donnée du {last_date}")
            c2.metric("Cours estimé à l'échéance", f"${final_price:,.2f}", f"{variation:+.2f} %")
            c3.metric("Séances prévues", str(horizon))

            st.subheader("Historique et trajectoire prévisionnelle")
            fig, ax = plt.subplots(figsize=(12, 5))
            recent = history.tail(90)
            fig.patch.set_facecolor("#ffffff")
            ax.set_facecolor("#ffffff")
            ax.plot(
                recent.index, recent.values, label="Historique CVX",
                color="#739b68", linewidth=2.2
            )
            ax.plot(
                [history.index[-1], *list(dates)],
                [last_price, *predicted], color="#d8894a",
                linestyle="--", marker="o", markersize=4,
                linewidth=2.2, label="Prévision LSTM"
            )
            ax.set_ylabel("Cours ajusté (USD)", color="#718078")
            ax.set_xlabel("Date", color="#718078")
            ax.grid(alpha=0.22, color="#b9c9b8")
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#e4e9df")
            ax.tick_params(colors="#718078")
            ax.legend(frameon=False)
            fig.tight_layout()
            st.pyplot(fig)

            st.subheader("Détail des séances prévues")
            st.dataframe(
                forecast_df.style.format({
                    "Cours prédit (USD)": "${:,.2f}",
                    "Rendement prédit (%)": "{:+.3f} %"
                }),
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "Télécharger la prévision (CSV)",
                forecast_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"prevision_CVX_{horizon}_seances.csv",
                mime="text/csv"
            )
            st.warning(
                "Cette sortie est une projection expérimentale du modèle, pas une garantie ni un conseil "
                "d'investissement. L'incertitude augmente avec l'horizon récursif. Les dates sont celles "
                "du calendrier NYSE si pandas-market-calendars est disponible."
            )
        except Exception as exc:
            st.error(f"Impossible de produire la prévision : {exc}")
    else:
        st.info("Choisis un horizon puis clique sur « Calculer la prévision ».")
