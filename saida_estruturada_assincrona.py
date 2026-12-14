"""Exercício 10: saída estruturada e execução assíncrona do agente.

Responsabilidades deste módulo:
- montar a entrada com o histórico de longo prazo do cliente;
- executar o agente com Runner.run, de forma assíncrona;
- validar a saída tipada, sem aceitar texto sem origem;
- converter falhas em respostas explícitas, sem exceção não tratada.

Como as chamadas são assíncronas, consultas diferentes rodam em paralelo com
asyncio.gather, sem bloquear a interface enquanto esperam o modelo.
"""

import json
import logging
import time

from agents import Agent, Runner, ToolCallItem
from agents.exceptions import MaxTurnsExceeded

from memoria import criar_sessao, recuperar_interacoes, registrar_interacao
from schemas_churn import RespostaAgente, RespostaPolitica

logger = logging.getLogger(__name__)

MAX_TURNOS = 3
MENSAGEM_LIMITE = (
    "Não consegui concluir a análise dentro do limite de passos. "
    "Tente reformular a pergunta."
)
MENSAGEM_FALHA = (
    "Ocorreu uma falha interna ao processar a pergunta. Tente novamente em instantes."
)
MENSAGEM_SEM_PREVISAO = (
    "A previsão de churn não está disponível no momento. "
    "Nenhuma estimativa foi gerada para este cliente."
)


def _montar_entrada(pergunta: str, cliente_id: str | None) -> str:
    if cliente_id is None:
        return pergunta
    historico = recuperar_interacoes(cliente_id)
    if not historico:
        return pergunta
    logger.info(
        "Memória de longo prazo: %d interação(ões) do cliente %s",
        len(historico),
        cliente_id,
    )
    contexto = "\n".join(f"- P: {p} | R: {r}" for p, r in historico)
    return (
        "Histórico de interações anteriores com este cliente, para referência. "
        "Não reutilize valores de probabilidade daqui:\n"
        f"{contexto}\n\n"
        f"Pergunta atual: {pergunta}"
    )


def _interpretar_saida_churn(saida: str) -> RespostaAgente:
    """Converte a saída do agente de churn.

    Com stop_at_tool_names, a saída é o JSON de prever_churn. Se a saída não for
    esse JSON, o texto é devolvido como está.
    """
    try:
        dados = json.loads(saida)
    except json.JSONDecodeError:
        return RespostaAgente(resposta=saida)
    if not isinstance(dados, dict) or "status" not in dados:
        return RespostaAgente(resposta=saida)
    if dados["status"] != "ok":
        logger.warning("Previsão indisponível: %s", dados.get("mensagem"))
        return RespostaAgente(resposta=MENSAGEM_SEM_PREVISAO)

    probabilidade = float(dados["probabilidade_churn"])
    classe = dados["classe_prevista"]
    risco = "alto risco" if classe == "Yes" else "baixo risco"
    return RespostaAgente(
        resposta=(
            f"Probabilidade de cancelamento de {probabilidade:.1%}, "
            f"classificação: {risco}."
        ),
        probabilidade_churn=probabilidade,
        classe_prevista=classe,
    )


def _houve_chamada_ferramenta(resultado) -> bool:
    return any(isinstance(item, ToolCallItem) for item in resultado.new_items)


def _resumo_para_memoria(resposta: RespostaAgente) -> str:
    """Guarda a classificação sem o valor de probabilidade, para o modelo não reutilizar números."""
    risco = "alto risco" if resposta.classe_prevista == "Yes" else "baixo risco"
    return f"Análise de churn realizada anteriormente: classificação {risco}."


async def responder(
    agente: Agent,
    pergunta: str,
    sessao_id: str,
    cliente_id: str | None = None,
) -> RespostaAgente:
    entrada = _montar_entrada(pergunta, cliente_id)
    sessao = criar_sessao(sessao_id)

    inicio = time.perf_counter()
    logger.info("[%s] início", sessao_id)
    try:
        resultado = await Runner.run(
            agente, entrada, session=sessao, max_turns=MAX_TURNOS
        )
    except MaxTurnsExceeded:
        logger.exception("Limite de turnos atingido na sessão %s", sessao_id)
        return RespostaAgente(resposta=MENSAGEM_LIMITE)
    except Exception:  # Falha de qualquer natureza não pode vazar para o usuário.
        logger.exception("Falha inesperada na sessão %s", sessao_id)
        return RespostaAgente(resposta=MENSAGEM_FALHA)
    finally:
        logger.info("[%s] fim em %.2fs", sessao_id, time.perf_counter() - inicio)

    saida = resultado.final_output
    if isinstance(saida, RespostaPolitica):
        return RespostaAgente(resposta=saida.resposta)
    if not isinstance(saida, str):
        logger.error("Tipo de saída inesperado: %s", type(saida).__name__)
        return RespostaAgente(resposta=MENSAGEM_FALHA)
    if not _houve_chamada_ferramenta(resultado):
        # Sem a ferramenta, qualquer número no texto não tem origem verificável.
        logger.warning("Agente de churn respondeu sem chamar prever_churn: %s", saida)
        return RespostaAgente(resposta=MENSAGEM_SEM_PREVISAO)

    resposta = _interpretar_saida_churn(saida)
    if cliente_id is not None and resposta.probabilidade_churn is not None:
        registrar_interacao(cliente_id, pergunta, _resumo_para_memoria(resposta))
    return resposta
