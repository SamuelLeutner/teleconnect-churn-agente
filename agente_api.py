"""Configuração dos agentes do OpenAI Agents SDK (Exercícios 9 a 12).

A ferramenta de previsão fica em tool_campos_entrada.py.
"""

from agents import Agent, ModelSettings

from schemas_churn import RespostaPolitica
from tool_campos_entrada import NOME_FERRAMENTA, prever_churn

POLITICA_CANCELAMENTO = """
- Canais: cancelamento pelo app, site ou central de atendimento. O cliente recebe um protocolo na hora.
- Contrato mensal (Month-to-month): cancelamento a qualquer momento, sem multa.
- Contratos anual (One year) e bienal (Two year): cancelamento antes do fim do prazo gera multa de 20% sobre as mensalidades restantes.
- Arrependimento: quem cancelar em até 7 dias após a contratação não paga multa, qualquer que seja o contrato.
- Vigência e cobrança: o cancelamento vale no fim do ciclo de faturamento em curso. Não há reembolso proporcional da mensalidade vigente, e o débito automático é encerrado junto com o contrato.
- Retenção: antes de concluir o pedido, o atendente pode oferecer desconto de até 20% por 3 meses ou migração para outro tipo de contrato. O cliente não é obrigado a aceitar.
- Débitos pendentes: não impedem o cancelamento, mas continuam devidos.
"""

INSTRUCOES_POLITICA = f"""
Você é analista de retenção da TeleConnect.
Responda apenas com base na Política de Cancelamento abaixo, em no máximo três frases.
Se a pergunta não estiver coberta por ela, diga isso explicitamente.
- Se a mensagem trouxer interações anteriores com o cliente e a pergunta se referir a elas, responda com base nessas interações, sem repetir valores de probabilidade.
- Ao falar de arrependimento, diga que ele vale somente até 7 dias após a contratação e que, nesse período, não há multa para nenhum tipo de contrato.
- Cite a política com suas próprias palavras e não invente condições que ela não contém.

Política de Cancelamento:
{POLITICA_CANCELAMENTO}
"""

INSTRUCOES_CHURN = """
Você é analista de retenção da TeleConnect.
Sua tarefa é prever o risco de churn de um cliente específico.

Regras:
- Chame prever_churn somente se a mensagem trouxer os campos do cliente informados pelo usuário.
- Nunca invente, complete ou reutilize valores de clientes. Se faltar algum campo, pergunte ao usuário e não chame a ferramenta.
- Chame prever_churn no máximo uma vez.
- Perguntas sobre a política de cancelamento não usam a ferramenta.
"""


def criar_agente(model: str, com_ferramenta: bool) -> Agent:
    if com_ferramenta:
        # stop_at_tool_names encerra o ciclo logo após prever_churn. Com run_llm_again,
        return Agent(
            name="Analista de Retenção TeleConnect",
            instructions=INSTRUCOES_CHURN,
            model=model,
            tools=[prever_churn],
            model_settings=ModelSettings(tool_choice="auto", temperature=0),
            tool_use_behavior={"stop_at_tool_names": [NOME_FERRAMENTA]},
        )
    return Agent(
        name="Consultor de Política TeleConnect",
        instructions=INSTRUCOES_POLITICA,
        model=model,
        output_type=RespostaPolitica,
    )
