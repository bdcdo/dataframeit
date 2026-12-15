"""O número de tentativas que `_error_details` grava é o que a linha fez.

A contagem vem do laço de `retry_with_backoff`; a falha levantada fora dele,
como a da construção do modelo, que acontece antes do laço, não teve nova
tentativa.
"""

import threading
import warnings
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from pydantic import BaseModel

from dataframeit import dataframeit
from dataframeit.errors import _take_attempts, retry_with_backoff


class Resposta(BaseModel):
    campo: str


_MODOS = {
    "sem_busca": {},
    "agente": {"use_search": True},
    "por_campo": {"use_search": True, "search_per_field": True},
}


def _rodar(textos, **opcoes):
    with (
        patch("dataframeit.core.validate_provider_dependencies"),
        patch("dataframeit.core.validate_search_dependencies"),
        warnings.catch_warnings(),
    ):
        # Os avisos de falha e de nova tentativa não são o que se confere aqui.
        warnings.simplefilter("ignore")
        return dataframeit(
            pd.DataFrame({"texto": textos}),
            questions=Resposta,
            prompt="{texto}",
            track_tokens=False,
            base_delay=0.0,
            max_delay=0.0,
            **opcoes,
        )


def _busca_falsa(monkeypatch):
    class FerramentaFalsa:
        name = "busca_web"

    provider = MagicMock()
    provider.create_tool = lambda **kwargs: FerramentaFalsa()
    monkeypatch.setattr("dataframeit.agent.get_provider", lambda *a, **k: provider)


@pytest.mark.parametrize("paralelo", [1, 2])
@pytest.mark.parametrize("modo", list(_MODOS))
def test_erro_na_construcao_do_modelo_fica_sem_nova_tentativa(monkeypatch, modo, paralelo):
    construcoes = []

    def construir(*args, **kwargs):
        construcoes.append(args)
        msg = "sem endpoint"
        raise ValueError(msg)

    _busca_falsa(monkeypatch)
    monkeypatch.setattr("dataframeit.llm._create_langchain_llm", construir)

    saida = _rodar(["a", "b", "c"], parallel_requests=paralelo, **_MODOS[modo])

    # A falha não fica em cache: cada linha tenta construir uma vez.
    assert len(construcoes) == 3
    assert (
        saida["_error_details"].tolist()
        == ["[Falhou sem nova tentativa] ValueError: sem endpoint"] * 3
    )


@pytest.mark.parametrize("paralelo", [1, 2])
@pytest.mark.parametrize("modo", ["agente", "por_campo"])
def test_agente_registra_as_tentativas_feitas(monkeypatch, modo, paralelo):
    chamadas = []

    class AgenteSemResposta:
        def invoke(self, payload, config=None):
            chamadas.append(payload)
            return {"messages": []}

    _busca_falsa(monkeypatch)
    monkeypatch.setattr("dataframeit.llm._create_langchain_llm", lambda *a, **k: object())
    monkeypatch.setattr("langchain.agents.create_agent", lambda **kwargs: AgenteSemResposta())

    saida = _rodar(["a", "b"], max_retries=2, parallel_requests=paralelo, **_MODOS[modo])

    assert len(chamadas) == 4
    assert (
        saida["_error_details"].tolist()
        == ["[Falhou após 2 tentativa(s)] ValueError: Agente não retornou resposta estruturada"] * 2
    )


def test_contagem_vale_so_para_a_excecao_que_saiu_do_laco():
    """A mesma exceção levantada de novo fora do laço, como um SDK que a reusa, fica sem contagem."""
    erro = ConnectionError("rede")

    def falha():
        raise erro

    with pytest.warns(UserWarning, match="Tentativa 1/2"), pytest.raises(ConnectionError):
        retry_with_backoff(falha, 2, base_delay=0.0, max_delay=0.0)

    assert _take_attempts(ConnectionError("outra")) is None
    # Ler limpa: a contagem de uma linha não passa à seguinte.
    with pytest.warns(UserWarning, match="Tentativa 1/2"), pytest.raises(ConnectionError):
        retry_with_backoff(falha, 2, base_delay=0.0, max_delay=0.0)
    assert _take_attempts(erro) == 2
    assert _take_attempts(erro) is None


def test_contagem_fica_no_worker_que_tentou():
    erro = ConnectionError("rede")

    def falha():
        raise erro

    with pytest.warns(UserWarning, match="Tentativa 1/2"), pytest.raises(ConnectionError):
        retry_with_backoff(falha, 2, base_delay=0.0, max_delay=0.0)

    noutro_worker = []
    worker = threading.Thread(target=lambda: noutro_worker.append(_take_attempts(erro)))
    worker.start()
    worker.join()
    assert noutro_worker == [None]
    assert _take_attempts(erro) == 2
