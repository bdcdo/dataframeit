"""Lote do Azure OpenAI: envio, reencontro do lote já enviado e recolhimento.

O Azure é um servidor falso atrás do cliente HTTP de ``model_kwargs``. Os
pedidos são os reais do SDK da OpenAI, e uma chamada ao modelo fora do lote
reprova o teste.
"""

import importlib
import json
import threading
import warnings
from collections.abc import Generator, Iterable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
from pydantic import BaseModel, Field

import dataframeit.batch as modulo
from dataframeit import BatchError, BatchNotReadyError, dataframeit, read_df, submit_batch
from dataframeit._exceptions import ProviderBuildError

openai = pytest.importorskip("openai")
pytest.importorskip("langchain_openai")

pytestmark = pytest.mark.usefixtures("sem_ambiente_do_azure")

# A biblioteca HTTP do SDK: httpx2 nas versões novas, httpx nas antigas.
_sdk = importlib.import_module("openai._base_client")
http = getattr(_sdk, "httpx2", None) or importlib.import_module("httpx")

RECURSO = "https://meu-recurso.openai.azure.com/"
V1 = RECURSO + "openai/v1/"
PROMPT = "Dê a nota.\n{texto}"
AZURE = {
    "azure_endpoint": RECURSO,
    "azure_deployment": "meu-lote",
    "api_version": "2025-04-01-preview",
}


class Nota(BaseModel):
    nota: int = Field(ge=0, le=10)


def _corpo_da_resposta(corpo, nota):
    """A resposta do modelo, no formato da API em que o pedido foi montado."""
    texto = json.dumps({"nota": nota})
    if "messages" in corpo:
        return {
            "id": "chat",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-5.4-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": texto},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }
    return {
        "id": "resp",
        "object": "response",
        "created_at": 1,
        "model": "gpt-5.4-mini",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "msg",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": texto, "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 5,
            "output_tokens": 2,
            "total_tokens": 7,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


class Azure:
    """Arquivos e lotes em memória. O lote termina quando o teste chama ``termina``."""

    def __init__(self) -> None:
        self.pedidos: list[tuple[str, str, dict[str, str]]] = []
        self.arquivos: dict[str, bytes] = {}
        self.lotes: list[dict[str, Any]] = []
        self.apagados: list[str] = []
        # Levantada ou respondida na criação do lote, antes ou depois de criá-lo.
        self.falha_antes: Any = None
        self.falha_depois: Any = None
        self.ao_subir: Any = None
        self.estados_do_arquivo = ["processed"]
        self.falhas_da_consulta: list[Any] = []

    def kwargs(self, **extras):
        return {**extras, "http_client": http.Client(transport=http.MockTransport(self._responde))}

    def criacoes(self):
        return [c for m, c, _ in self.pedidos if m == "POST" and c.endswith("/batches")]

    def linhas(self, lote=-1):
        conteudo = self.arquivos[self.lotes[lote]["input_file_id"]]
        return [json.loads(linha) for linha in conteudo.splitlines()]

    def _responde(self, request):
        caminho = request.url.path
        self.pedidos.append((request.method, caminho, dict(request.headers)))
        recurso = caminho.partition("/files")[2] if "/files" in caminho else None
        if recurso is not None:
            return self._arquivo(request, recurso.strip("/").split("/"))
        assert "/batches" in caminho, f"chamada fora do lote: {caminho}"
        identificador = caminho.partition("/batches")[2].strip("/")
        if request.method == "POST":
            return self._cria(json.loads(request.read()))
        if identificador:
            if self.falhas_da_consulta:
                return _devolve(self.falhas_da_consulta.pop(0), request)
            lote = next(lote for lote in self.lotes if lote["id"] == identificador)
            return http.Response(200, json=lote)
        dados = [*reversed(self.lotes)]
        return http.Response(200, json={"object": "list", "data": dados, "has_more": False})

    def _arquivo(self, request, partes):
        if request.method == "POST":
            identificador = f"file-{len(self.arquivos)}"
            linhas = [
                linha for linha in request.read().split(b"\n") if linha.startswith(b'{"custom_id"')
            ]
            self.arquivos[identificador] = b"\n".join(linhas)
            if self.ao_subir:
                self.ao_subir()
            return http.Response(200, json=self._descricao(identificador))
        if request.method == "DELETE":
            self.apagados.append(partes[0])
            corpo = {"id": partes[0], "object": "file", "deleted": True}
            return http.Response(200, json=corpo)
        if len(partes) == 1:
            self.estados_do_arquivo.pop(0)
            return http.Response(200, json=self._descricao(partes[0]))
        assert partes[1] == "content"
        if partes[0] not in self.arquivos:
            return http.Response(404, json={"error": {"message": "sumiu"}})
        return http.Response(200, content=self.arquivos[partes[0]])

    def _descricao(self, identificador):
        return {
            "id": identificador,
            "object": "file",
            "bytes": 1,
            "created_at": 1,
            "filename": "dataframeit.jsonl",
            "purpose": "batch",
            "status": self.estados_do_arquivo[0],
        }

    def _cria(self, corpo):
        if self.falha_antes is not None:
            return _devolve(self.falha_antes, None)
        lote = {
            "id": f"batch_{len(self.lotes)}",
            "object": "batch",
            "endpoint": corpo["endpoint"],
            "input_file_id": corpo["input_file_id"],
            "completion_window": corpo["completion_window"],
            "status": "validating",
            "created_at": 1,
            "output_file_id": None,
            "error_file_id": "",
            "metadata": None,
        }
        self.lotes.append(lote)
        if self.falha_depois is not None:
            return _devolve(self.falha_depois, None)
        return http.Response(200, json=lote)

    def termina(self, desfechos=None, *, status="completed", lote=-1):
        """Termina o lote. ``desfechos`` troca o de um ``custom_id``; o padrão é a nota no texto.

        O desfecho é uma nota, a linha crua do arquivo de saída, ou None na linha
        que não aparece em arquivo nenhum.
        """
        saida, erros = [], []
        for linha in self.linhas(lote):
            corpo = linha["body"]
            nota = int(json.dumps(corpo).partition("texto ")[2][0])
            desfecho = (desfechos or {}).get(linha["custom_id"], nota)
            if isinstance(desfecho, int):
                resposta = {"status_code": 200, "body": _corpo_da_resposta(corpo, desfecho)}
                saida.append({"response": resposta, "error": None, "custom_id": linha["custom_id"]})
            elif desfecho is not None:
                erros.append({"custom_id": linha["custom_id"], **desfecho})
        dados = self.lotes[lote]
        # O Azure não garante a ordem das linhas.
        for campo, linhas in (("output_file_id", saida[::-1]), ("error_file_id", erros)):
            dados[campo] = f"{campo}-{dados['id']}"
            self.arquivos[dados[campo]] = (
                b"\n".join(json.dumps(x).encode() for x in linhas) + b"\n\n"
            )
        dados["status"] = status
        dados["request_counts"] = {
            "total": len(saida) + len(erros),
            "completed": len(saida),
            "failed": len(erros),
        }


def _devolve(falha, request):
    if isinstance(falha, BaseException):
        raise falha
    status, corpo = falha
    return http.Response(status, json=corpo, request=request)


def _http(status, mensagem="m"):
    corpo = {"error": {"code": "c", "message": mensagem}}
    return {"response": {"status_code": status, "body": corpo}}


@pytest.fixture
def azure():
    return Azure()


@pytest.fixture
def base():
    return pd.DataFrame({"texto": [f"texto {i}" for i in range(4)]})


@pytest.fixture
def envia(azure, base, tmp_path):
    """Repete a célula do notebook: os mesmos argumentos, com objetos novos."""

    def _envia(data=None, prompt=PROMPT, **extras):
        kwargs = azure.kwargs(**extras.pop("model_kwargs", AZURE))
        argumentos: dict[str, Any] = {
            "model": "gpt-5.4-mini",
            "checkpoint_path": tmp_path / "saida.csv",
            "api_key": "chave",
            "model_kwargs": kwargs,
            **extras,
        }
        return submit_batch(base if data is None else data, Nota, prompt, **argumentos)

    return _envia


@pytest.fixture
def estado(tmp_path):
    return tmp_path / "saida.csv.batch.json"


@pytest.mark.parametrize(
    ("extras", "raiz", "cabecalho", "url"),
    [
        pytest.param({}, "/openai", ("api-key", "chave"), "/v1/chat/completions", id="azure-chave"),
        pytest.param(
            {"api_key": None, "model_kwargs": {**AZURE, "azure_ad_token_provider": lambda: "tok"}},
            "/openai",
            ("authorization", "Bearer tok"),
            "/v1/chat/completions",
            id="azure-entra",
        ),
        pytest.param(
            {"model_kwargs": {**AZURE, "use_responses_api": True}},
            "/openai",
            ("api-key", "chave"),
            "/v1/responses",
            id="azure-responses",
        ),
        pytest.param(
            {"provider": "openai", "model": "meu-lote", "model_kwargs": {"base_url": V1}},
            "/openai/v1",
            ("authorization", "Bearer chave"),
            "/v1/chat/completions",
            id="v1-chave",
        ),
        pytest.param(
            {
                "provider": "openai",
                "model": "meu-lote",
                "api_key": None,
                "model_kwargs": {
                    "base_url": V1,
                    "api_key": lambda: "tok",
                    "use_responses_api": True,
                },
            },
            "/openai/v1",
            ("authorization", "Bearer tok"),
            "/v1/responses",
            id="v1-entra-responses",
        ),
    ],
)
def test_envia_e_recolhe_nos_dois_enderecos(  # noqa: PLR0913, PLR0917 (o caso e as fixtures)
    azure, base, envia, extras, raiz, cabecalho, url
):
    job = envia(**extras)

    assert job.id == "batch_0"
    assert [c for _, c, _ in azure.pedidos] == [f"{raiz}/files", f"{raiz}/batches"]
    assert all(cabecalhos[cabecalho[0]] == cabecalho[1] for _, _, cabecalhos in azure.pedidos)
    linhas = azure.linhas()
    assert [linha["custom_id"] for linha in linhas] == [f"linha-{i}" for i in range(4)]
    assert {(linha["method"], linha["url"], linha["body"]["model"]) for linha in linhas} == {
        ("POST", url, "meu-lote")
    }
    assert "json_schema" in json.dumps(linhas[0]["body"])

    azure.termina()
    saida = job.collect()

    assert saida["nota"].tolist() == [0, 1, 2, 3]
    assert saida["_input_tokens"].tolist() == [5] * 4
    assert "_dataframeit_status" not in saida
    assert list(base.columns) == ["texto"]


def test_corpo_do_lote_e_o_da_chamada_comum(azure, base, envia):
    vistos = []

    def responde(request):
        vistos.append(json.loads(request.content))
        return http.Response(200, json=_corpo_da_resposta(vistos[-1], 1))

    cliente = http.Client(transport=http.MockTransport(responde))
    kwargs = {**AZURE, "http_client": cliente, "temperature": 0}
    dataframeit(
        base.copy(), Nota, PROMPT, provider="azure_openai", model="gpt-5.4-mini", api_key="c",
        model_kwargs=kwargs,
    )  # fmt: skip
    envia(model_kwargs={**AZURE, "temperature": 0})

    assert [linha["body"] for linha in azure.linhas()] == [
        {**corpo, "model": "meu-lote"} for corpo in vistos
    ]


def test_repetir_o_envio_devolve_o_mesmo_lote(azure, envia, estado):
    assert envia().id == envia().id == "batch_0"
    assert len(azure.criacoes()) == 1
    assert estado.exists()


def test_recolher_de_novo_le_o_checkpoint(azure, envia, estado):
    job = envia()
    azure.termina()
    primeira = job.collect()
    antes = len(azure.pedidos)

    pd.testing.assert_frame_equal(job.collect(), primeira, check_dtype=False)
    # Rodar o notebook inteiro de novo também não envia nada.
    refeito = envia()
    pd.testing.assert_frame_equal(refeito.collect(), primeira, check_dtype=False)
    assert refeito.id is None
    assert refeito.status().done
    assert len(azure.pedidos) == antes
    assert not estado.exists()


def test_recolher_antes_da_hora_diz_o_andamento(azure, envia):
    job = envia()
    assert job.status() == modulo.BatchStatus("validating", 0, 0, 0)
    assert not job.status().done
    azure.lotes[0].update(
        status="in_progress", request_counts={"total": None, "completed": None, "failed": None}
    )
    with pytest.raises(BatchNotReadyError, match=r"in_progress, 0 de 0 pedidos"):
        job.collect()
    azure.lotes[0]["request_counts"] = {"total": 4, "completed": 1, "failed": 1}
    with pytest.raises(BatchNotReadyError, match=r"in_progress, 2 de 4 pedidos"):
        job.collect()


def test_wait_espera_o_fim_e_atravessa_queda_de_rede(azure, envia, monkeypatch):
    job = envia()
    esperas = []

    def dorme(segundos):
        if segundos == modulo._POLL_SECONDS:
            esperas.append(segundos)
            if len(esperas) == 3:
                azure.termina()

    monkeypatch.setattr("time.sleep", dorme)
    # Três respostas 503 esgotam as tentativas do SDK numa consulta.
    azure.falhas_da_consulta = [(503, {})] * 3 + [http.ConnectError("queda")] * 3
    assert job.collect(wait=True)["nota"].tolist() == [0, 1, 2, 3]
    assert len(esperas) == 3


@pytest.mark.parametrize(
    ("falhas", "wait"),
    [
        pytest.param([(404, {})], True, id="definitiva"),
        pytest.param([(503, {})] * 3, False, id="sem-wait"),
        pytest.param([(503, {})] * 9, True, id="passa-do-teto"),
    ],
)
def test_falha_da_consulta_sai_e_o_lote_fica(  # noqa: PLR0913, PLR0917 (o caso e as fixtures)
    azure, envia, estado, monkeypatch, falhas, wait
):
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr(modulo, "_MAX_POLL_FAILURES", 2)
    job = envia()
    azure.falhas_da_consulta = [*falhas]
    with pytest.raises(openai.APIStatusError):
        job.collect(wait=wait)
    assert estado.exists()


def test_resposta_ruim_vira_erro_e_falta_de_resposta_fica_pendente(azure, envia, estado):
    data = pd.DataFrame({"texto": [f"texto {i}" for i in range(8)]})
    job = envia(data)
    azure.termina(
        {
            "linha-1": 99,
            "linha-2": _http(400, "recusado pelo filtro"),
            "linha-3": _http(429),
            "linha-4": {"response": None, "error": {"code": "batch_expired", "message": "m"}},
            "linha-5": {"response": None, "error": {"code": "invalido", "message": "motivo"}},
            "linha-6": None,
        },
        status="expired",
    )
    feitas = []
    with pytest.warns(UserWarning, match="linha|não-recuperável") as avisos:
        saida = job.collect(on_row_done=feitas.append)

    status = saida["_dataframeit_status"].tolist()
    assert status == ["processed", "error", "error", None, None, "error", None, "processed"]
    assert "3 linha(s) ficaram sem status" in str(avisos[-1].message)
    assert {aviso.filename for aviso in avisos} == {__file__}
    assert "ProviderRejectedOutputError" in saida["_error_details"][1]
    assert "recusado pelo filtro" in saida["_error_details"][2]
    assert "invalido: motivo" in saida["_error_details"][5]
    assert [linha.index for linha in feitas] == [0, 1, 2, 5, 7]
    assert not estado.exists()

    # Recolher de novo devolve o mesmo, e o envio seguinte leva só as pendentes.
    with pytest.warns(UserWarning, match="3 linha"):
        assert job.collect()["_dataframeit_status"].tolist() == status
    novo = envia(data)
    assert [linha["custom_id"] for linha in azure.linhas()] == ["linha-3", "linha-4", "linha-6"]
    azure.termina()
    final = novo.collect()
    assert final["_dataframeit_status"].eq("error").sum() == 3
    assert final["nota"].dropna().tolist() == [0, 3, 4, 6, 7]


@pytest.mark.parametrize("status", ["cancelled", "canceled"])
def test_lote_cancelado_sem_arquivo_deixa_tudo_pendente(azure, envia, status):
    job = envia()
    azure.lotes[0]["status"] = status
    with pytest.warns(UserWarning, match="4 linha"):
        saida = job.collect()
    assert saida["_dataframeit_status"].isna().all()
    assert envia().id == "batch_1"


@pytest.mark.parametrize(
    ("erros", "motivo", "arquivos"),
    [
        ({"data": [{"code": "token_limit_exceeded", "message": "m"}]}, "cota de tokens", False),
        ({"data": [{"code": "model_not_found", "message": "m"}]}, "model_not_found", True),
        (None, "sem motivo", False),
    ],
)
def test_lote_recusado_na_validacao_libera_novo_envio(  # noqa: PLR0913, PLR0917 (o caso e as fixtures)
    azure, envia, estado, erros, motivo, arquivos
):
    job = envia()
    if arquivos:
        azure.termina({f"linha-{i}": None for i in range(4)})
    azure.lotes[0].update(status="failed", errors=erros)
    with pytest.raises(BatchError, match=motivo):
        job.collect()
    assert not estado.exists()
    assert envia().id == "batch_1"


def test_cota_recusada_na_criacao_nao_deixa_estado(azure, envia, estado):
    azure.falha_antes = (400, {"error": {"code": "token_limit_exceeded", "message": "m"}})
    with pytest.raises(BatchError, match="cota de tokens"):
        envia()
    assert not estado.exists()
    assert azure.apagados == ["file-0"]
    azure.falha_antes = None
    assert envia().id == "batch_0"


@pytest.mark.parametrize(
    "falha",
    [
        pytest.param(http.ReadTimeout("t"), id="timeout"),
        pytest.param(http.ConnectError("c"), id="conexao"),
        pytest.param((500, {}), id="500"),
        pytest.param((408, {}), id="408"),
        pytest.param((409, {}), id="409"),
    ],
)
def test_criacao_sem_confirmacao_e_reencontrada_sem_reenviar(azure, envia, estado, falha):
    azure.falha_depois = falha
    with pytest.raises(BatchError, match="não confirmou"):
        envia()
    # Uma tentativa só: a do SDK criaria outro lote.
    assert len(azure.criacoes()) == 1
    assert json.loads(estado.read_text())["batch_id"] is None

    assert envia().id == envia().id == "batch_0"
    assert len(azure.criacoes()) == 1
    assert json.loads(estado.read_text())["batch_id"] == "batch_0"


def test_criacao_sem_confirmacao_e_sem_lote_para_sem_reenviar(azure, envia, estado):
    envia(checkpoint_path=estado.with_name("outro.csv"))
    azure.falha_antes = http.ReadTimeout("t")
    with pytest.raises(BatchError, match="não confirmou"):
        envia()
    azure.falha_antes = None
    for _ in range(2):
        with pytest.raises(BatchError, match=r"Nada foi reenviado.*apague"):
            envia()
    assert len(azure.lotes) == 1
    estado.unlink()
    assert envia().id == "batch_1"


def test_morte_do_processo_durante_a_criacao(azure, envia):
    azure.falha_depois = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        envia()
    assert envia().id == "batch_0"
    assert len(azure.criacoes()) == 1


def test_envios_simultaneos_criam_um_lote_so(azure, envia, monkeypatch):
    # O tqdm do piso não suporta duas barras criadas ao mesmo tempo em threads.
    monkeypatch.setattr("dataframeit.core.tqdm", MagicMock())
    barreira = threading.Barrier(2)
    azure.ao_subir = lambda: barreira.wait(timeout=30)
    resultados = []

    def tenta():
        try:
            resultados.append(envia().id)
        except BatchError as erro:
            resultados.append(str(erro))

    threads = [threading.Thread(target=tenta) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(azure.criacoes()) == 1
    assert "batch_0" in resultados
    assert any("Outro processo está enviando" in resultado for resultado in resultados)
    assert len(azure.apagados) == 1


def test_checkpoint_que_mudou_durante_o_envio_o_desfaz(azure, envia, estado):
    def outro_processo_recolhe():
        azure.ao_subir = None
        job = envia()
        azure.termina()
        job.collect()

    azure.ao_subir = outro_processo_recolhe
    with pytest.raises(BatchError, match="mudou durante o envio"):
        envia()
    assert len(azure.criacoes()) == 1
    assert not estado.exists()
    assert envia().collect()["nota"].tolist() == [0, 1, 2, 3]


def test_falha_ao_gravar_o_checkpoint_mantem_o_lote(azure, envia, estado, monkeypatch):
    job = envia()
    azure.termina()
    with monkeypatch.context() as troca:
        troca.setattr("dataframeit.core._save_checkpoint", _disco_cheio)
        with pytest.warns(UserWarning, match="disco cheio"):
            job.collect()
    assert estado.exists()
    assert envia().collect()["nota"].tolist() == [0, 1, 2, 3]
    assert len(azure.criacoes()) == 1


def _disco_cheio(*_args):
    msg = "disco cheio"
    raise OSError(msg)


def test_queda_entre_a_gravacao_e_o_fim_do_estado(azure, envia, estado, monkeypatch):
    job = envia()
    azure.termina()

    def cai(*_args):
        raise KeyboardInterrupt

    with monkeypatch.context() as troca:
        troca.setattr(modulo, "_remove_state", cai)
        with pytest.raises(KeyboardInterrupt):
            job.collect()
    assert estado.exists()
    assert envia().id is None
    assert not estado.exists()


def test_interrupcao_do_recolhimento_nao_perde_resposta(azure, envia, estado):
    job = envia()
    azure.termina()

    def interrompe(_linha):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        job.collect(on_row_done=interrompe)
    assert estado.exists()
    assert job.collect()["nota"].tolist() == [0, 1, 2, 3]


def test_lote_de_outra_configuracao_ou_outros_textos_e_recusado(azure, envia):
    envia()
    with pytest.raises(BatchError, match="outra configuração"):
        envia(prompt="Outro prompt.\n{texto}")
    with pytest.raises(BatchError, match="outros textos"):
        envia(pd.DataFrame({"texto": ["texto 9"]}))
    assert len(azure.criacoes()) == 1


def test_voltar_ao_prompt_ja_recolhido_nao_esquece_o_lote_do_novo(azure, envia, estado):
    envia()
    azure.termina()
    envia().collect()
    with pytest.warns(UserWarning, match="começa do zero"):
        novo = envia(prompt="Outro prompt.\n{texto}")
    assert envia().id is None
    assert json.loads(estado.read_text())["batch_id"] == novo.id


def test_job_antigo_nao_recolhe_o_lote_seguinte(azure, envia):
    antigo = envia()
    azure.termina({"linha-0": None})
    with pytest.warns(UserWarning, match="1 linha"):
        antigo.collect()
    novo = envia()
    azure.termina()
    with pytest.raises(BatchError, match=r"job é do lote batch_0.*lote batch_1"):
        antigo.collect()
    assert novo.collect()["nota"].tolist() == [0, 1, 2, 3]


def test_recolhimento_atrasado_nao_apaga_o_estado_de_outro_lote(envia, estado):
    envia()
    modulo._remove_state(estado, "outro")
    assert estado.exists()
    estado.unlink()
    modulo._remove_state(estado, "outro")


def test_job_antigo_nao_apaga_o_resultado_de_outra_execucao(azure, envia, tmp_path):
    antigo = envia()
    azure.termina()
    antigo.collect()
    with pytest.warns(UserWarning, match="começa do zero"):
        novo = envia(prompt="Outro prompt.\n{texto}")
    azure.termina()
    with pytest.warns(UserWarning, match="começa do zero"):
        novo.collect()
    antes = (tmp_path / "saida.csv").read_bytes()
    with (
        pytest.warns(UserWarning, match="começa do zero"),
        pytest.raises(BatchError, match="não foi alterado"),
    ):
        antigo.collect()
    assert (tmp_path / "saida.csv").read_bytes() == antes
    assert novo.collect()["nota"].tolist() == [0, 1, 2, 3]
    assert len(azure.criacoes()) == 2


def test_mudar_a_lista_de_entrada_nao_muda_o_job(azure, envia):
    textos = ["texto 1", "texto 2"]
    job = envia(textos)
    textos.append("texto 3")
    azure.termina()
    assert job.collect()["nota"].tolist() == [1, 2]


def test_credencial_renovada_recolhe_o_mesmo_lote(azure, envia):
    envia(api_key=None, model_kwargs={**AZURE, "azure_ad_token": "t1"})
    azure.termina({"linha-0": None})
    job = envia(api_key=None, model_kwargs={**AZURE, "azure_ad_token": "t2"})
    with pytest.warns(UserWarning, match="1 linha"):
        job.collect()
    assert azure.pedidos[-1][2]["authorization"] == "Bearer t2"
    envia(api_key=None, model_kwargs={**AZURE, "azure_ad_token_provider": lambda: "t3"})
    assert len(azure.linhas()) == 1


def test_arquivo_grande_espera_o_processamento(azure, envia, estado, monkeypatch):
    esperas = []
    monkeypatch.setattr("time.sleep", esperas.append)
    azure.estados_do_arquivo = ["pending", "running", "processed"]
    envia()
    assert esperas == [modulo._FILE_POLL_SECONDS] * 2
    monkeypatch.setattr(modulo, "_MAX_FILE_POLLS", 1)
    azure.estados_do_arquivo = ["pending"] * 3
    assert envia(checkpoint_path=estado.with_name("outro.csv")).id == "batch_1"


def test_resultado_apagado_no_azure(azure, envia, estado):
    job = envia()
    azure.termina()
    del azure.arquivos[azure.lotes[0]["output_file_id"]]
    with pytest.raises(BatchError, match="não está mais no Azure"):
        job.collect()
    assert estado.exists()


def test_cota_esgotada_numa_linha_nao_prende_as_outras(azure, envia):
    job = envia()
    corpo = {"error": {"code": "insufficient_quota", "message": "insufficient_quota"}}
    azure.termina({"linha-1": {"response": {"status_code": 403, "body": corpo}}})
    with pytest.warns(UserWarning, match="linha 1"):
        saida = job.collect()
    assert saida["_dataframeit_status"].tolist() == [
        "processed",
        "error",
        "processed",
        "processed",
    ]


def test_falha_de_montagem_no_recolhimento_mantem_o_lote(azure, envia, estado, monkeypatch):
    job = envia()
    azure.termina()
    with monkeypatch.context() as troca:
        troca.setattr("dataframeit.core.build_structured_llm", _disco_cheio)
        with pytest.warns(UserWarning, match="Execução interrompida"):
            job.collect()
    assert estado.exists()
    assert job.collect()["nota"].tolist() == [0, 1, 2, 3]


def test_recolher_nao_depende_da_credencial_por_linha(azure, envia):
    chamadas = []

    def token():
        chamadas.append(1)
        return "tok"

    job = envia(api_key=None, model_kwargs={**AZURE, "azure_ad_token_provider": token})
    azure.termina()
    antes = len(azure.pedidos)
    chamadas.clear()
    assert job.collect()["nota"].tolist() == [0, 1, 2, 3]
    # Só os pedidos que vão ao Azure pedem token.
    assert len(chamadas) == len(azure.pedidos) - antes


def test_checkpoint_alterado_depois_do_segundo_envio_nao_e_sobrescrito(azure, envia, tmp_path):
    job = envia()
    azure.termina({"linha-3": None})
    with pytest.warns(UserWarning, match="1 linha"):
        job.collect()
    job = envia()
    azure.termina()
    arquivo = tmp_path / "saida.csv"
    original = arquivo.read_bytes()
    alterado = original + b"\n"
    arquivo.write_bytes(alterado)
    with (
        pytest.warns(UserWarning, match="começa do zero"),
        pytest.raises(BatchError, match="mudou depois do envio"),
    ):
        job.collect()
    assert arquivo.read_bytes() == alterado
    arquivo.write_bytes(original)
    assert job.collect()["nota"].tolist() == [0, 1, 2, 3]


def test_falha_ao_gravar_a_assinatura_mantem_o_lote(azure, envia, estado, monkeypatch):
    job = envia()
    azure.termina()
    with monkeypatch.context() as troca:
        troca.setattr("dataframeit.core._write_checkpoint_signature", lambda *_: None)
        job.collect()
    assert estado.exists()
    with pytest.warns(UserWarning, match="começa do zero"):
        assert job.collect()["nota"].tolist() == [0, 1, 2, 3]
    assert not estado.exists()


def test_sem_lote_nem_checkpoint(envia, estado):
    job = envia()
    estado.unlink()
    with pytest.raises(BatchError, match="não guarda o resultado"):
        job.collect()


@pytest.mark.parametrize("conteudo", ["", "[]", "{}"])
def test_estado_ilegivel_para_sem_enviar(azure, envia, estado, conteudo):
    estado.write_text(conteudo)
    with pytest.raises(BatchError, match="ilegível"):
        envia()
    assert not azure.criacoes()


def test_dataframeit_recusa_checkpoint_com_lote_por_recolher(azure, base, envia, tmp_path):
    envia()
    with pytest.raises(ValueError, match="ainda não recolhido"):
        dataframeit(base, Nota, PROMPT, checkpoint_path=tmp_path / "saida.csv", batch_size=1)


def test_dataframeit_dentro_do_callback_e_uma_execucao_comum(azure, envia):
    job = envia()
    azure.termina()
    internas = []

    def chama(_linha):
        internas.append(dataframeit([], Nota, PROMPT))

    job.collect(on_row_done=chama)
    assert len(internas) == 4


def test_linha_sem_texto_nao_vai_no_lote(azure, envia):
    data = pd.DataFrame({"texto": ["texto 5", None, "texto 6"]})
    with pytest.warns(UserWarning, match="sem texto"):
        job = envia(data)
    assert [linha["custom_id"] for linha in azure.linhas()] == ["linha-0", "linha-2"]
    azure.termina()
    with pytest.warns(UserWarning, match="sem texto"):
        saida = job.collect()
    assert saida["_dataframeit_status"].tolist() == ["processed", "error", "processed"]


def test_so_linhas_sem_texto_nao_criam_lote(azure, envia):
    data = pd.DataFrame({"texto": [None, ""]})
    with pytest.warns(UserWarning, match="sem texto"):
        job = envia(data)
    assert job.id is None
    with pytest.warns(UserWarning, match="sem texto"):
        assert job.collect()["_dataframeit_status"].eq("error").all()
    assert not azure.pedidos


def test_textos_iguais_e_separadores_de_linha(azure, envia):
    textos = ["texto 1", "texto 1", "texto 2\u2028fim\x85\u2029ç"]
    job = envia(textos)
    linhas = azure.linhas()
    assert textos[2] in linhas[2]["body"]["messages"][0]["content"]
    bruto = azure.arquivos["file-0"].decode()
    assert len(bruto.splitlines()) == 3
    assert "ç" in bruto
    azure.termina()
    assert job.collect()["nota"].tolist() == [1, 1, 2]


class ComIterable(BaseModel):
    itens: Iterable[int]


class ComGenerator(BaseModel):
    itens: Generator[int, None, None]


class ComIterableAninhado(BaseModel):
    grupos: list[ComIterable] | None = None


@pytest.mark.parametrize("schema", [ComIterable, ComGenerator, ComIterableAninhado])
def test_campo_lido_como_iterador_e_recusado_antes_do_envio(azure, base, tmp_path, schema):
    with pytest.raises(ValueError, match="Iterable ou Generator"):
        submit_batch(
            base,
            schema,
            PROMPT,
            model="gpt-5.4-mini",
            checkpoint_path=tmp_path / "saida.csv",
            api_key="chave",
            model_kwargs=azure.kwargs(**AZURE),
        )
    assert azure.pedidos == []


def test_linha_com_erro_e_refeita_num_deployment_comum(azure, envia, tmp_path):
    job = envia()
    azure.termina({"linha-1": 99})
    with pytest.warns(UserWarning, match="linha 1"):
        saida = job.collect()
    com_erro = saida["_dataframeit_status"] == "error"
    saida.loc[com_erro, ["_dataframeit_status", "_error_details"]] = None
    pedidos = []

    def responde(request):
        pedidos.append(request.url.path)
        return http.Response(200, json=_corpo_da_resposta(json.loads(request.content), 1))

    cliente = http.Client(transport=http.MockTransport(responde))
    final = dataframeit(
        saida,
        Nota,
        PROMPT,
        provider="azure_openai",
        model="gpt-5.4-mini",
        api_key="chave",
        model_kwargs={**AZURE, "azure_deployment": "comum", "http_client": cliente},
        batch_size=100,
        checkpoint_path=tmp_path / "refeitas.csv",
    )
    assert final["nota"].tolist() == [0, 1, 2, 3]
    assert read_df(tmp_path / "refeitas.csv")["nota"].tolist() == [0, 1, 2, 3]
    assert pedidos == ["/openai/deployments/comum/chat/completions"]


def test_polars_volta_polars(azure, envia):
    pl = pytest.importorskip("polars")
    job = envia(pl.DataFrame({"texto": ["texto 1"]}))
    azure.termina()
    saida = job.collect(track_tokens=False)
    assert isinstance(saida, pl.DataFrame)
    assert saida.columns == ["texto", "nota"]


@pytest.mark.parametrize(
    ("extras", "mensagem"),
    [
        pytest.param({"provider": "anthropic"}, "só envia ao Azure OpenAI", id="provider"),
        pytest.param(
            {"provider": "openai", "model_kwargs": {}}, "aponta para api.openai.com", id="openai"
        ),
        pytest.param(
            {"model_kwargs": {**AZURE, "client": object()}}, "cliente pronto", id="client"
        ),
        pytest.param({"model_kwargs": {**AZURE, "streaming": True}}, "streaming", id="streaming"),
        pytest.param({"checkpoint_path": "nao/existe.csv"}, "pasta do checkpoint", id="pasta"),
        pytest.param({"status_column": "texto"}, "coluna de status", id="status"),
    ],
)
def test_argumento_invalido_nao_envia_nada(azure, envia, extras, mensagem):
    with pytest.raises(ValueError, match=mensagem):
        envia(**extras)
    assert not azure.pedidos


def test_modelo_que_nao_monta_levanta_no_envio(envia):
    with pytest.raises(ProviderBuildError, match="A montagem do modelo falhou"):
        envia(model_kwargs={})


@pytest.mark.parametrize(
    ("limite", "valor"),
    [
        pytest.param("_MAX_REQUESTS", 3, id="linhas"),
        pytest.param("_MAX_BYTES", 3, id="textos"),
        # Os textos cabem, e o arquivo com o prompt e o schema, não.
        pytest.param("_MAX_BYTES", 100, id="arquivo"),
    ],
)
def test_base_maior_que_o_lote(azure, envia, monkeypatch, limite, valor):
    monkeypatch.setattr(modulo, limite, valor)
    with pytest.raises(ValueError, match="passam do limite de um lote"):
        envia()
    assert not azure.pedidos


def test_proxy_e_cache_do_ambiente_nao_desviam_o_pedido(azure, envia, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    caches = pytest.importorskip("langchain_core.caches")
    globais = importlib.import_module("langchain_core.globals")
    globais.set_llm_cache(caches.InMemoryCache())
    try:
        job = envia(["texto 1", "texto 1"])
        assert len(azure.linhas()) == 2
        azure.termina()
        assert job.collect()["nota"].tolist() == [1, 1]
    finally:
        globais.set_llm_cache(None)


def test_chamada_que_termina_sem_pedido_nao_entra_no_lote():
    backend = modulo.ProviderBackend(label="x", invoke=lambda _texto: {})
    with pytest.raises(BatchError, match="sem pedido HTTP"):
        modulo._captured_request(backend, "t")


def test_envio_avisa_na_linha_de_quem_chamou(azure, envia, tmp_path):
    Path(tmp_path / "saida.csv").write_text("texto\nx\n")
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        envia()
    assert [aviso.filename for aviso in avisos] == [__file__]
