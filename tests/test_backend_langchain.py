"""Um modelo LangChain por execução, e não por linha."""

import subprocess
import sys
import threading
import time
import warnings
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from pydantic import BaseModel, Field
from typing_extensions import override

from dataframeit import llm as llm_module
from dataframeit.core import dataframeit
from dataframeit.errors import ProviderUsageLimitError, get_friendly_error_message
from dataframeit.llm import _BuildOnce, building


class Resposta(BaseModel):
    campo: str


class DoisCampos(BaseModel):
    primeiro: str
    segundo: str


TEXTOS = ["a", "b", "c", "d", "e"]


def _llm_falso():
    llm = MagicMock()
    llm.with_structured_output.return_value.invoke.return_value = {
        "parsed": Resposta(campo="ok"),
        "raw": None,
        "parsing_error": None,
    }
    return llm


@pytest.mark.parametrize("parallel_requests", [1, 3])
def test_sem_busca_modelo_e_structured_output_uma_vez(parallel_requests):
    llm = _llm_falso()

    with (
        patch("dataframeit.llm._create_langchain_llm", return_value=llm) as criar,
        patch("dataframeit.core.validate_provider_dependencies"),
    ):
        resultado = dataframeit(
            pd.DataFrame({"texto": TEXTOS}),
            Resposta,
            "Responda {texto}",
            parallel_requests=parallel_requests,
        )

    assert resultado["campo"].tolist() == ["ok"] * len(TEXTOS)
    assert criar.call_count == 1
    assert llm.with_structured_output.call_count == 1
    assert llm.with_structured_output.return_value.invoke.call_count == len(TEXTOS)


def _agente_falso(modelo):
    """create_agent falso que devolve um valor preenchido para cada campo do schema."""
    montagens = []

    def create_agent(**kwargs):
        montagens.append(kwargs)
        schema = kwargs["response_format"].schema
        agente = MagicMock()
        agente.invoke.return_value = {
            "structured_response": schema(**dict.fromkeys(schema.model_fields, "ok")),
            "messages": [],
        }
        return agente

    return montagens, create_agent


def _rodar_com_busca(modelo, parallel_requests, **kwargs):
    resultado, _, _, criar, montagens = _executar(
        pd.DataFrame({"texto": TEXTOS}), modelo, parallel_requests, use_search=True, **kwargs
    )
    return resultado, criar, montagens


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("parallel_requests", [1, 3])
def test_agente_unico_montado_uma_vez(parallel_requests):
    resultado, criar, montagens = _rodar_com_busca(Resposta, parallel_requests)

    assert resultado["campo"].tolist() == ["ok"] * len(TEXTOS)
    assert criar.call_count == 1
    assert len(montagens) == 1


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "kwargs",
    [
        {"search_per_field": True},
        {"search_per_field": True, "search_groups": {"g": {"fields": ["primeiro", "segundo"]}}},
    ],
)
@pytest.mark.parametrize("parallel_requests", [1, 3])
def test_por_campo_e_por_grupo_reusam_o_modelo(parallel_requests, kwargs):
    resultado, criar, montagens = _rodar_com_busca(DoisCampos, parallel_requests, **kwargs)

    assert resultado["primeiro"].tolist() == ["ok"] * len(TEXTOS)
    assert resultado["segundo"].tolist() == ["ok"] * len(TEXTOS)
    assert criar.call_count == 1
    # O agente segue montado por chamada, porque o modelo de cada campo ou
    # grupo é criado na hora; todos recebem o mesmo modelo LangChain.
    assert len(montagens) >= len(TEXTOS)
    assert len({id(m["model"]) for m in montagens}) == 1


class ComOverrides(BaseModel):
    primeiro: str = Field(json_schema_extra={"max_results": 3, "max_search_calls": 2})
    segundo: str
    terceiro: str


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("parallel_requests", [1, 3])
def test_overrides_por_campo_e_por_grupo_mantem_o_modelo_compartilhado(parallel_requests):
    """A cópia da config com override de busca herda o mesmo modelo."""
    resultado, criar, montagens = _rodar_com_busca(
        ComOverrides,
        parallel_requests,
        search_per_field=True,
        search_groups={"g": {"fields": ["segundo", "terceiro"], "search_depth": "advanced"}},
    )

    assert resultado["primeiro"].tolist() == ["ok"] * len(TEXTOS)
    assert criar.call_count == 1
    assert len({id(m["model"]) for m in montagens}) == 1


_MODOS_DE_BUSCA = [
    {"use_search": True},
    {"use_search": True, "search_per_field": True},
    {
        "use_search": True,
        "search_per_field": True,
        "search_groups": {"g": {"fields": ["primeiro", "segundo"]}},
    },
]
# Cada ponto de montagem com os modos que passam por ele.
_FALHAS_DE_MONTAGEM = [
    *[("modelo", modo) for modo in [{}, *_MODOS_DE_BUSCA]],
    ("modelo estruturado", {}),
    *[("ferramenta de busca", modo) for modo in _MODOS_DE_BUSCA],
    *[("agente de busca", modo) for modo in _MODOS_DE_BUSCA],
]


def _parada(alvo, resto):
    """Começo do aviso da execução interrompida pela falha de montagem."""
    return (
        f"Execução interrompida: ProviderBuildError: A montagem {alvo} falhou, e a mesma "
        f"configuração falharia em toda linha. {resto}"
    )


class _ErroIlegivel(Exception):
    @override
    def __str__(self):
        msg = "str quebrado"
        raise RuntimeError(msg)


def _executar(df, modelo, parallel_requests, falha=None, erro=None, **kwargs):
    """Roda com o provider e o agente falsos; `falha` é o ponto de montagem que levanta `erro`.

    Devolve o resultado, o texto dos avisos, quantas vezes o ponto que falha foi
    montado, o mock que cria o modelo LangChain e as montagens do agente.
    """
    tentativas = []

    def falhar(*_args, **_kwargs):
        tentativas.append(1)
        raise erro or ValueError("sem chave")

    llm: Any = object() if kwargs.get("use_search") else _llm_falso()
    if falha == "modelo estruturado":
        llm.with_structured_output.side_effect = falhar
    montagens, create_agent = _agente_falso(modelo)
    provider = MagicMock()
    provider.create_tool = (
        falhar if falha == "ferramenta de busca" else lambda **_kw: MagicMock(name="ferramenta")
    )
    provider.calculate_credits.return_value = 0
    with (
        patch(
            "dataframeit.llm._create_langchain_llm",
            side_effect=falhar if falha == "modelo" else None,
            return_value=llm,
        ) as criar,
        patch(
            "langchain.agents.create_agent", falhar if falha == "agente de busca" else create_agent
        ),
        patch("dataframeit.agent.get_provider", return_value=provider),
        patch("dataframeit.core.validate_provider_dependencies"),
        patch("dataframeit.core.validate_search_dependencies"),
        warnings.catch_warnings(record=True) as avisos,
    ):
        warnings.simplefilter("always")
        resultado = dataframeit(
            df, modelo, "Responda {texto}", parallel_requests=parallel_requests, **kwargs
        )
    textos = [str(aviso.message) for aviso in avisos]
    return resultado, textos, len(tentativas), criar, montagens


@pytest.mark.parametrize(("falha", "kwargs"), _FALHAS_DE_MONTAGEM)
@pytest.mark.parametrize("parallel_requests", [1, 3])
def test_falha_de_montagem_interrompe_a_execucao(parallel_requests, falha, kwargs):
    modelo = DoisCampos if kwargs.get("search_per_field") else Resposta
    df = pd.DataFrame({"texto": TEXTOS})

    resultado, avisos, montado, _, _ = _executar(df, modelo, parallel_requests, falha, **kwargs)

    # A primeira falha para a execução: nenhuma linha fica com erro, e as que
    # faltam ficam sem status, para a retomada.
    assert resultado["_dataframeit_status"].isna().all()
    assert not any("Falha ao processar linha" in aviso for aviso in avisos)
    interrompida = [aviso for aviso in avisos if aviso.startswith("Execução interrompida")]
    assert len(interrompida) == 1
    alvo = "do agente de busca" if kwargs else "do modelo"
    assert interrompida[0].startswith(_parada(alvo, "ValueError: sem chave\n"))
    assert get_friendly_error_message(ValueError("sem chave"), "openai") in interrompida[0]
    assert f"\n{len(TEXTOS)} linha(s) ficaram sem status." in interrompida[0]
    # Só as linhas já em andamento chegam a montar antes da parada.
    assert 1 <= montado <= parallel_requests

    retomado, avisos, _, _, _ = _executar(
        resultado, modelo, parallel_requests, resume=True, **kwargs
    )

    # Todas processadas: a saída sai sem as colunas de status.
    assert "_dataframeit_status" not in retomado.columns
    for campo in modelo.model_fields:
        assert retomado[campo].tolist() == ["ok"] * len(TEXTOS)
    assert not any("Execução interrompida" in aviso for aviso in avisos)


@pytest.mark.parametrize("parallel_requests", [1, 3])
def test_falha_de_montagem_sem_texto_tambem_interrompe(parallel_requests):
    """A exceção cujo __str__ levanta para a execução, com o repr dela e sem a caixa."""
    resultado, [aviso], _, _, _ = _executar(
        pd.DataFrame({"texto": TEXTOS}),
        Resposta,
        parallel_requests,
        "modelo",
        erro=_ErroIlegivel(),
    )

    assert resultado["_dataframeit_status"].isna().all()
    assert aviso.startswith(
        _parada("do modelo", f"_ErroIlegivel: _ErroIlegivel(). {len(TEXTOS)} linha(s) ficaram")
    )


def test_build_once_nao_guarda_falha():
    tentativas = []

    def construir():
        tentativas.append(1)
        if len(tentativas) == 1:
            msg = "chave ausente"
            raise ValueError(msg)
        return "modelo"

    unico = _BuildOnce(construir)
    with pytest.raises(ValueError, match="chave ausente"):
        unico()
    assert unico() == "modelo"
    assert unico() == "modelo"
    assert len(tentativas) == 2


def test_abort_levantado_na_montagem_segue_como_veio():
    """A montagem que levanta ProviderAbortError não ganha o embrulho de ProviderBuildError."""
    cota = ProviderUsageLimitError("cota esgotada")
    with pytest.raises(ProviderUsageLimitError) as levantado, building("do modelo"):
        raise cota
    assert levantado.value is cota


def test_build_once_constroi_uma_vez_entre_threads():
    chamadas = []
    barreira = threading.Barrier(8)

    def construir():
        chamadas.append(1)
        # Construção lenta, como a de um cliente real: sem o lock, as threads
        # que chegam juntas construiriam cada uma o seu.
        time.sleep(0.05)
        return object()

    unico = _BuildOnce(construir)
    resultados = []

    def trabalhador():
        barreira.wait()
        resultados.append(unico())

    threads = [threading.Thread(target=trabalhador) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(chamadas) == 1
    assert len({id(r) for r in resultados}) == 1


@pytest.mark.usefixtures("sem_ambiente_do_azure")
@pytest.mark.parametrize("parallel_requests", [1, 3])
def test_azure_sem_endpoint_para_na_primeira_linha_e_diz_o_que_configurar(parallel_requests):
    """O caso medido: sem endpoint, o AzureChatOpenAI falha ao ser criado, sem rede."""
    pytest.importorskip("langchain_openai")
    with (
        patch(
            "dataframeit.llm._create_langchain_llm", wraps=llm_module._create_langchain_llm
        ) as criar,
        warnings.catch_warnings(record=True) as avisos,
    ):
        warnings.simplefilter("always")
        resultado = dataframeit(
            pd.DataFrame({"texto": ["a", "b", "c"]}),
            Resposta,
            "Responda {texto}",
            provider="azure_openai",
            model="gpt-4o",
            model_kwargs={
                "azure_deployment": "d",
                "api_version": "2025-03-01-preview",
                "api_key": "k",
            },
            parallel_requests=parallel_requests,
        )

    assert 1 <= criar.call_count <= parallel_requests
    assert resultado["_dataframeit_status"].isna().all()
    [aviso] = [str(a.message) for a in avisos]
    assert aviso.startswith(
        _parada(
            "do modelo",
            "ValidationError: 1 erro(s): AzureChatOpenAI: Value error, Must provide one of "
            "the `base_url` or `azure_endpoint` arguments",
        )
    )
    # O input_value do ValidationError repetiria o api_key passado ao modelo.
    assert "input_value" not in aviso
    assert "'k'" not in aviso
    assert "CONFIGURAÇÃO DO AZURE OPENAI INCOMPLETA" in aviso
    assert "'azure_endpoint': 'https://<recurso>.openai.azure.com/'" in aviso
    assert aviso.endswith(
        "╝\n3 linha(s) ficaram sem status. Para retomar, rode de novo com resume=True "
        "sobre esta saída."
    )


def test_import_nao_altera_loggers_de_outras_bibliotecas():
    codigo = (
        "import logging\n"
        "nomes = ('langchain_google_genai', 'langchain_core', 'httpx')\n"
        "for nome in nomes: logging.getLogger(nome).setLevel(logging.DEBUG)\n"
        "import dataframeit, dataframeit.core, dataframeit.llm, dataframeit.agent\n"
        "print([logging.getLogger(n).level for n in nomes])\n"
    )
    saida = subprocess.run(  # noqa: S603 (roda o próprio interpretador com código fixo do teste)
        [sys.executable, "-c", codigo],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert saida == "[10, 10, 10]"
