"""Ponto de entrada: integra API, ferramenta, agentes, memória e execução concorrente.

A lógica de cada camada fica em seu módulo:
- modelo: pipeline_class_churn.py
- API de serviço: api_http.py
- ferramenta e configuração do agente: tool_campos_entrada.py e agente_api.py
- execução assíncrona e saída estruturada: saida_estruturada_assincrona.py
- memória: memoria.py
"""

import asyncio
import logging

from agents import Agent

from agente_api import criar_agente
from config_agente import configurar_gemini
from memoria import iniciar_banco
from saida_estruturada_assincrona import responder
from schemas_churn import RespostaAgente

SESSAO_DEMO = "demo-retencao"
CLIENTE_DEMO_ID = "0001"

PERGUNTAS_POLITICA = [
    "Qual a multa para cancelar um contrato anual antes do prazo?",
    "E no contrato mensal, ainda há multa? Compare com a pergunta anterior.",
]
PERGUNTA_CHURN = (
    "Avalie o risco de churn do cliente 0001: tenure 2, monthly_charges 70.5, "
    "total_charges 141.0, senior_citizen 0, contract Month-to-month, "
    "internet_service Fiber optic, payment_method Electronic check, "
    "tech_support No, online_security No, paperless_billing Yes."
)
PERGUNTA_REFERENCIA = "Qual foi a última análise de churn feita para este cliente?"
PERGUNTAS_CONCORRENTES = [
    "Qual a multa para contrato anual antes do prazo?",
    "Existe multa no contrato mensal?",
    "Qual o prazo de arrependimento?",
]


def _imprimir(resposta: RespostaAgente) -> None:
    print(resposta.model_dump_json(indent=2, ensure_ascii=False))


async def demo_memoria(agente_politica: Agent, agente_churn: Agent) -> None:
    print("== Memória de curto prazo e ferramenta ==")
    for pergunta in PERGUNTAS_POLITICA:
        _imprimir(await responder(agente_politica, pergunta, SESSAO_DEMO))

    _imprimir(
        await responder(
            agente_churn, PERGUNTA_CHURN, SESSAO_DEMO, cliente_id=CLIENTE_DEMO_ID
        )
    )

    # Sessão nova: o contexto só pode vir da memória de longo prazo do cliente.
    _imprimir(
        await responder(
            agente_politica,
            PERGUNTA_REFERENCIA,
            f"{SESSAO_DEMO}-nova",
            cliente_id=CLIENTE_DEMO_ID,
        )
    )


async def demo_concorrencia(agente_politica: Agent) -> None:
    print("== Execução concorrente ==")
    resultados = await asyncio.gather(
        *(
            responder(agente_politica, pergunta, f"concorrente-{indice}")
            for indice, pergunta in enumerate(PERGUNTAS_CONCORRENTES)
        )
    )
    for resultado in resultados:
        _imprimir(resultado)


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    modelo = configurar_gemini()
    iniciar_banco()
    agente_politica = criar_agente(model=modelo, com_ferramenta=False)
    agente_churn = criar_agente(model=modelo, com_ferramenta=True)

    await demo_memoria(agente_politica, agente_churn)
    await demo_concorrencia(agente_politica)


if __name__ == "__main__":
    asyncio.run(main())
