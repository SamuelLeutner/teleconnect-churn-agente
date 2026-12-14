"""Configuração do provedor de LLM: Google AI Studio (Gemini) via endpoint compatível com OpenAI."""

import os

from agents import (
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from dotenv import load_dotenv
from openai import AsyncOpenAI

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODELO_PADRAO = "gemini-3.1-flash-lite"


def configurar_gemini() -> str:
    """Registra o cliente Gemini como padrão do SDK e devolve o nome do modelo."""
    load_dotenv()
    chave = os.getenv("GEMINI_API_KEY")
    if not chave:
        raise RuntimeError("GEMINI_API_KEY não definida. Configure-a no arquivo .env.")

    cliente = AsyncOpenAI(api_key=chave, base_url=GEMINI_BASE_URL)
    set_default_openai_client(cliente, use_for_tracing=False)
    set_default_openai_api("chat_completions")
    set_tracing_disabled(True)
    return os.getenv("GEMINI_MODEL", MODELO_PADRAO)
