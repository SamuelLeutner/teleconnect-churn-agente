"""Exercício 12: compara configuração correta e incorreta de tool_choice e tool_use_behavior."""

import asyncio
import logging

from agents import Agent, ModelSettings, Runner
from agents.exceptions import AgentsException, MaxTurnsExceeded
from openai import OpenAIError

from agente_api import INSTRUCOES_CHURN
from config_agente import configurar_gemini
from tool_campos_entrada import NOME_FERRAMENTA, prever_churn

PERGUNTA = (
    "Avalie o risco de churn do cliente 0001: tenure 2, monthly_charges 70.5, "
    "total_charges 141.0, senior_citizen 0, contract Month-to-month, "
    "internet_service Fiber optic, payment_method Electronic check, "
    "tech_support No, online_security No, paperless_billing Yes."
)


def agente_correto(model: str) -> Agent:
    return Agent(
        name="Configuração correta",
        instructions=INSTRUCOES_CHURN,
        model=model,
        tools=[prever_churn],
        model_settings=ModelSettings(tool_choice="auto", temperature=0),
        tool_use_behavior={"stop_at_tool_names": [NOME_FERRAMENTA]},
    )


def agente_incorreto(model: str) -> Agent:
    # Obriga ferramenta em todo turno e não reseta a escolha: o ciclo não tem saída.
    return Agent(
        name="Configuração incorreta",
        instructions=INSTRUCOES_CHURN,
        model=model,
        tools=[prever_churn],
        model_settings=ModelSettings(tool_choice="required"),
        tool_use_behavior="run_llm_again",
        reset_tool_choice=False,
    )


async def executar(nome: str, agente: Agent) -> None:
    try:
        resultado = await Runner.run(agente, PERGUNTA, max_turns=3)
    except MaxTurnsExceeded:
        print(f"{nome}: MaxTurnsExceeded após 3 turnos")
        return
    except (AgentsException, OpenAIError) as erro:
        print(f"{nome}: {type(erro).__name__}: {erro}")
        return

    chamadas = sum(
        type(item).__name__ == "ToolCallItem" for item in resultado.new_items
    )
    print(
        f"{nome}: {chamadas} chamada(s) de ferramenta | saída: {resultado.final_output}"
    )


async def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    modelo = configurar_gemini()
    await executar("Configuração correta", agente_correto(modelo))
    await executar("Configuração incorreta", agente_incorreto(modelo))


if __name__ == "__main__":
    asyncio.run(main())
