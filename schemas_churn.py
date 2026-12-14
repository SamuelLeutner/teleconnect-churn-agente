"""Contratos de dados compartilhados entre o modelo, a API e o agente."""

from typing import Literal

from pydantic import BaseModel


class ClienteEntrada(BaseModel):
    tenure: int
    monthly_charges: float
    total_charges: float | None = None
    senior_citizen: Literal[0, 1]
    contract: Literal["Month-to-month", "One year", "Two year"]
    internet_service: Literal["DSL", "Fiber optic", "No"]
    payment_method: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    tech_support: Literal["Yes", "No", "No internet service"]
    online_security: Literal["Yes", "No", "No internet service"]
    paperless_billing: Literal["Yes", "No"]


class PrevisaoSaida(BaseModel):
    probabilidade_churn: float
    classe_prevista: Literal["Yes", "No"]


class RespostaPolitica(BaseModel):
    resposta: str


class RespostaAgente(BaseModel):
    resposta: str
    probabilidade_churn: float | None = None
    classe_prevista: Literal["Yes", "No"] | None = None
