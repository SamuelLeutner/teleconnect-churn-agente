"""Exercício 11: ferramenta customizada com campos de entrada tipados.

Os campos de entrada são exatamente os que o Pipeline de churn consome
(4 numéricas e 6 categóricas, ver pipeline_class_churn.py). Campos que o
modelo não usa, como gender, Partner ou Dependents, não são exigidos: exigi-los
aumentaria o erro de preenchimento sem mudar a previsão.

Deliberadamente fora desta primeira versão:
- Busca de cliente por ID: a ferramenta recebe os dados, não consulta uma base.
- Explicação por variável (ex.: SHAP): o retorno é só probabilidade e classe.
- Autenticação e limite de chamadas: a API roda localmente, em ambiente de demo.
- Lote de clientes: uma chamada, um cliente, para manter a saída simples de validar.
"""

import json
import os

import requests
from agents import function_tool

from schemas_churn import ClienteEntrada

API_URL = os.getenv("CHURN_API_URL", "http://127.0.0.1:8000")
TIMEOUT_SEGUNDOS = 5
NOME_FERRAMENTA = "prever_churn"


def consultar_api(cliente: ClienteEntrada) -> dict[str, object]:
    """Chama a API de previsão e devolve sempre um dicionário com 'status'."""
    try:
        retorno = requests.post(
            f"{API_URL}/predict",
            json=cliente.model_dump(),
            timeout=TIMEOUT_SEGUNDOS,
        )
        retorno.raise_for_status()
        return {"status": "ok", **retorno.json()}
    except requests.Timeout:
        return {
            "status": "indisponivel",
            "mensagem": "A API de previsão não respondeu no tempo limite.",
        }
    except requests.ConnectionError:
        return {
            "status": "indisponivel",
            "mensagem": "A API de previsão está fora do ar.",
        }
    except requests.HTTPError as erro:
        return {
            "status": "erro",
            "mensagem": (
                f"A API de previsão respondeu com status {erro.response.status_code}."
            ),
        }
    except (requests.RequestException, ValueError):
        return {
            "status": "erro",
            "mensagem": "Falha ao interpretar a resposta da API de previsão.",
        }


@function_tool
def prever_churn(cliente: ClienteEntrada) -> str:
    """Retorna a probabilidade de churn de um cliente específico, com todos os campos informados."""
    return json.dumps(consultar_api(cliente), ensure_ascii=False)


if __name__ == "__main__":
    cliente_exemplo = ClienteEntrada(
        tenure=2,
        monthly_charges=70.5,
        total_charges=141.0,
        senior_citizen=0,
        contract="Month-to-month",
        internet_service="Fiber optic",
        payment_method="Electronic check",
        tech_support="No",
        online_security="No",
        paperless_billing="Yes",
    )
    print(consultar_api(cliente_exemplo))
