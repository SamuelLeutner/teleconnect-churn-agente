"""Camada de serviço: expõe o pipeline de churn como API HTTP local."""

import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI

from pipeline_class_churn import MODEL_PATH
from schemas_churn import ClienteEntrada, PrevisaoSaida

LIMIAR_PATH = Path("limiar.json")


def carregar_limiar(caminho: Path = LIMIAR_PATH) -> float:
    """Lê o limiar escolhido no Exercício 4. Falha se o arquivo não existir."""
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    return float(dados["limiar"])


LIMIAR = carregar_limiar()
modelo = joblib.load(MODEL_PATH)
app = FastAPI(title="TeleConnect - Previsão de churn")


@app.post("/predict", response_model=PrevisaoSaida)
def prever(cliente: ClienteEntrada) -> PrevisaoSaida:
    X = pd.DataFrame([cliente.model_dump()])
    probabilidade = float(modelo.predict_proba(X)[0, 1])
    classe = "Yes" if probabilidade >= LIMIAR else "No"
    return PrevisaoSaida(probabilidade_churn=probabilidade, classe_prevista=classe)
