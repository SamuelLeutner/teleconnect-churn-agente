"""Memória: curto prazo com SQLiteSession e longo prazo por cliente em SQLite."""

import sqlite3
from contextlib import closing
from pathlib import Path

from agents import SQLiteSession

BANCO = Path("memoria_teleconnect.db")
LIMITE_RECUPERACAO = 3


def criar_sessao(session_id: str) -> SQLiteSession:
    return SQLiteSession(session_id, db_path=str(BANCO))


def iniciar_banco() -> None:
    with closing(sqlite3.connect(BANCO)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS interacoes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cliente_id TEXT NOT NULL,
                criado_em TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                pergunta TEXT NOT NULL,
                resposta TEXT NOT NULL
            )
            """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_interacoes_cliente ON interacoes (cliente_id, id)"
        )
        conn.commit()


def registrar_interacao(cliente_id: str, pergunta: str, resposta: str) -> None:
    with closing(sqlite3.connect(BANCO)) as conn:
        conn.execute(
            "INSERT INTO interacoes (cliente_id, pergunta, resposta) VALUES (?, ?, ?)",
            (cliente_id, pergunta, resposta),
        )
        conn.commit()


def recuperar_interacoes(cliente_id: str) -> list[tuple[str, str]]:
    """Critério: as LIMITE_RECUPERACAO interações mais recentes do cliente, em ordem cronológica."""
    with closing(sqlite3.connect(BANCO)) as conn:
        linhas = conn.execute(
            """
            SELECT pergunta, resposta FROM interacoes
            WHERE cliente_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (cliente_id, LIMITE_RECUPERACAO),
        ).fetchall()
    return list(reversed(linhas))
