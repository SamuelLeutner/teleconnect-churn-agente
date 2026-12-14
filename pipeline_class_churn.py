"""Camada de modelo: pré-processamento e classificação de churn com scikit-learn."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
CSV_PATH = Path("WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_PATH = Path("pipeline.joblib")

COLUNAS = {
    "tenure": "tenure",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
    "SeniorCitizen": "senior_citizen",
    "Contract": "contract",
    "InternetService": "internet_service",
    "PaymentMethod": "payment_method",
    "TechSupport": "tech_support",
    "OnlineSecurity": "online_security",
    "PaperlessBilling": "paperless_billing",
    "Churn": "churn",
}
NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges", "senior_citizen"]
CATEGORICAL_FEATURES = [
    "contract",
    "internet_service",
    "payment_method",
    "tech_support",
    "online_security",
    "paperless_billing",
]

# alpha = 1 / C na LogisticRegression (C está depreciado nas versões recentes).
PARAM_GRID = {
    "classificador__alpha": [0.1, 1.0, 10.0, 100.0, 1000.0],
    "classificador__class_weight": [None, "balanced"],
}


def carregar_dados(caminho: Path = CSV_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Lê as colunas usadas e converte TotalCharges para numérico.

    A conversão não aprende estatística alguma, então pode ocorrer antes do split.
    A imputação é ajustada apenas dentro do Pipeline, no treino.
    """
    df = pd.read_csv(caminho, usecols=list(COLUNAS)).rename(columns=COLUNAS)
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    y = df["churn"].map({"Yes": 1, "No": 0})
    if y.isna().any():
        raise ValueError("Valores inesperados na coluna Churn.")
    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES], y


def dividir_dados() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X, y = carregar_dados()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def construir_preprocessador() -> ColumnTransformer:
    numerico = Pipeline(
        [
            ("imputador", SimpleImputer(strategy="median")),
            ("escala", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numerico, NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def construir_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("preprocessamento", construir_preprocessador()),
            (
                "classificador",
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            ),
        ]
    )


def treinar(X_treino: pd.DataFrame, y_treino: pd.Series) -> GridSearchCV:
    """Busca exaustiva com validação cruzada estratificada, otimizando F1 da classe churn."""
    busca = GridSearchCV(
        estimator=construir_pipeline(),
        param_grid=PARAM_GRID,
        scoring="f1",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    )
    busca.fit(X_treino, y_treino)
    return busca


if __name__ == "__main__":
    X_treino, X_teste, y_treino, y_teste = dividir_dados()
    busca = treinar(X_treino, y_treino)
    print("Melhores hiperparâmetros:", busca.best_params_)
    print(f"F1 médio em validação cruzada: {busca.best_score_:.4f}")
    print(classification_report(y_teste, busca.predict(X_teste), digits=4))
    joblib.dump(busca.best_estimator_, MODEL_PATH)
    print(f"Pipeline salvo em {MODEL_PATH}")
