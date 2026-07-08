"""
app.py — API de predicción salarial (SalarIQ)
Sirve 5 modelos entrenados sobre el mismo esquema de datos de entrada.
"""

import os
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from tensorflow import keras

# ============================================================
# RUTAS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
M1_DIR = os.path.join(BASE_DIR, "modelo_1_export")
M2_DIR = os.path.join(BASE_DIR, "modelo_2_export")
M345_DIR = os.path.join(BASE_DIR, "modelo_salario")

EDAD_PROMEDIO_M2 = 39.32  # promedio real de entrenamiento de M2 (Age no se pide en la GUI)

# ============================================================
# CARGA DE MODELOS (una sola vez, al iniciar el servidor)
# ============================================================
print("Cargando modelos...")

m1_model = keras.models.load_model(os.path.join(M1_DIR, "model.h5"), compile=False)
m1_scaler = joblib.load(os.path.join(M1_DIR, "scaler.pkl"))
m1_feature_cols = json.load(open(os.path.join(M1_DIR, "feature_cols.json")))

m2_model = keras.models.load_model(os.path.join(M2_DIR, "model.h5"), compile=False)
m2_scaler = joblib.load(os.path.join(M2_DIR, "scaler.pkl"))
m2_feature_cols = json.load(open(os.path.join(M2_DIR, "feature_cols.json")))

m3_model = joblib.load(os.path.join(M345_DIR, "linear_regression_model.pkl"))
m4_model = joblib.load(os.path.join(M345_DIR, "random_forest_model.pkl"))
m5_model = keras.models.load_model(os.path.join(M345_DIR, "neural_network_model.h5"), compile=False)

m345_ord_encoder = joblib.load(os.path.join(M345_DIR, "ordinal_encoder.pkl"))
m345_scaler_X = joblib.load(os.path.join(M345_DIR, "scaler_X.pkl"))
m345_scaler_y = joblib.load(os.path.join(M345_DIR, "scaler_y.pkl"))
m345_feature_cols = json.load(open(os.path.join(M345_DIR, "feature_cols.json")))

print("Los 5 modelos se cargaron correctamente.")

# ============================================================
# ADAPTADORES
# ============================================================
def preparar_para_m1(experience, qualification, university, role, cert):
    feats = {
        "Experience": experience,
        "Qualification_Msc": 1 if qualification == "Msc" else 0,
        "Qualification_PhD": 1 if qualification == "PhD" else 0,
        "University_Tier2": 1 if university == "Tier2" else 0,
        "University_Tier3": 1 if university == "Tier3" else 0,
        "Role_Mid": 1 if role == "Mid" else 0,
        "Role_Senior": 1 if role == "Senior" else 0,
        "Cert_Yes": 1 if cert == "Yes" else 0,
    }
    ordered = [[feats[c] for c in m1_feature_cols]]
    return m1_scaler.transform(ordered)


def preparar_para_m2(experience, qualification, university, role, cert):
    qual_map = {"Bsc": 0, "Msc": 1, "PhD": 2}
    role_map = {"Junior": 0, "Mid": 1, "Senior": 2}
    cert_map = {"No": 0, "Yes": 1}
    feats = {
        "Experience": experience,
        "Qualification": qual_map[qualification],
        "Role": role_map[role],
        "Cert": cert_map[cert],
        "Age": EDAD_PROMEDIO_M2,
        "University_Tier2": 1 if university == "Tier2" else 0,
        "University_Tier3": 1 if university == "Tier3" else 0,
    }
    ordered = [[feats[c] for c in m2_feature_cols]]
    return m2_scaler.transform(ordered)


def preparar_para_m345(experience, qualification, university, role, cert):
    qual_enc, role_enc = m345_ord_encoder.transform(
        pd.DataFrame([[qualification, role]], columns=["Qualification", "Role"])
    )[0]
    raw = pd.DataFrame([{
        "Experience": experience,
        "Qualification_enc": qual_enc,
        "Role_enc": role_enc,
        "Cert_bin": 1 if cert == "Yes" else 0,
        "Univ_Tier2": 1 if university == "Tier2" else 0,
        "Univ_Tier3": 1 if university == "Tier3" else 0,
    }])[m345_feature_cols]
    scaled = raw.copy()
    scaled[["Experience", "Qualification_enc", "Role_enc"]] = m345_scaler_X.transform(
        raw[["Experience", "Qualification_enc", "Role_enc"]]
    )
    return scaled


# ============================================================
# API
# ============================================================
app = FastAPI(title="SalarIQ API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # en producción: restringe a tu dominio de GitHub Pages
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELOS_VALIDOS = {"m1", "m2", "linear", "random_forest", "neural_network"}
QUALIFICATIONS_VALIDAS = {"Bsc", "Msc", "PhD"}
UNIVERSIDADES_VALIDAS = {"Tier1", "Tier2", "Tier3"}
ROLES_VALIDOS = {"Junior", "Mid", "Senior"}
CERTS_VALIDAS = {"Yes", "No"}


class PrediccionRequest(BaseModel):
    experience: float = Field(..., ge=1, le=5)
    qualification: str
    university: str
    role: str
    cert: str
    model: str


@app.get("/")
def root():
    return {"status": "ok", "message": "SalarIQ API activa. Usa POST /predict."}


@app.post("/predict")
def predecir(req: PrediccionRequest):
    if req.model not in MODELOS_VALIDOS:
        raise HTTPException(400, f"model debe ser uno de: {sorted(MODELOS_VALIDOS)}")
    if req.qualification not in QUALIFICATIONS_VALIDAS:
        raise HTTPException(400, f"qualification debe ser uno de: {sorted(QUALIFICATIONS_VALIDAS)}")
    if req.university not in UNIVERSIDADES_VALIDAS:
        raise HTTPException(400, f"university debe ser uno de: {sorted(UNIVERSIDADES_VALIDAS)}")
    if req.role not in ROLES_VALIDOS:
        raise HTTPException(400, f"role debe ser uno de: {sorted(ROLES_VALIDOS)}")
    if req.cert not in CERTS_VALIDAS:
        raise HTTPException(400, f"cert debe ser uno de: {sorted(CERTS_VALIDAS)}")

    args = (req.experience, req.qualification, req.university, req.role, req.cert)

    if req.model == "m1":
        X = preparar_para_m1(*args)
        pred = float(m1_model.predict(X, verbose=0)[0][0])
    elif req.model == "m2":
        X = preparar_para_m2(*args)
        pred = float(m2_model.predict(X, verbose=0)[0][0])
    elif req.model == "linear":
        X = preparar_para_m345(*args)
        pred = float(m3_model.predict(X)[0])
    elif req.model == "random_forest":
        X = preparar_para_m345(*args)
        pred = float(m4_model.predict(X)[0])
    else:  # neural_network
        X = preparar_para_m345(*args)
        pred_scaled = m5_model.predict(X.values.astype("float32"), verbose=0)
        pred = float(m345_scaler_y.inverse_transform(pred_scaled)[0][0])

    return {"prediction": round(pred, 2), "model_used": req.model}