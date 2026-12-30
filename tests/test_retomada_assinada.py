"""Retomada automática pelo checkpoint: só o arquivo desta execução é retomado."""

import contextlib
import csv
import datetime as dt
import json
import warnings
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from enum import Enum
from pathlib import Path
from typing import (  # noqa: UP035 (o apelido do typing é caso testado)
    Any,
    Deque,
    Generic,
    Literal,
    NamedTuple,
    Optional,
    TypeVar,
)
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from auxiliares_de_execucao import CaminhoProprio, llm_que_esgota, roda_com_llm
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic.alias_generators import to_camel
from typing_extensions import TypedDict, override

from dataframeit import ProviderUsageLimitError, dataframeit, read_df
from dataframeit._checkpoint_signature import _run_signature
from dataframeit.core import (
    _dropped_by_model_serializer,
    _read_checkpoint_signature,
    _same_at,
    _same_json,
    _save_checkpoint,
    _signature_path,
    _validate_processed_rows,
)


class Modelo(BaseModel):
    campo1: str


class ModeloOpcional(BaseModel):
    campo1: str | None = None
    campo2: str | None = None


def _llm(limite, erro, prefixo="v"):
    return llm_que_esgota(limite, erro, prefixo=prefixo)


def _roda(df, llm, prompt="{texto}", modelo=Modelo, **kwargs):
    return roda_com_llm(df, llm, modelo, prompt=prompt, copiar=True, **kwargs)


@pytest.mark.parametrize("interrupcao", [KeyboardInterrupt(), ProviderUsageLimitError("limite")])
def test_execucao_recusada_e_interrompida_nao_adota_o_checkpoint_antigo(tmp_path, interrupcao):
    """A assinatura só é gravada junto do checkpoint que ela descreve."""
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b", "c"]})
    _roda(df, _llm(100, SystemExit())[1], prompt="P1 {texto}", batch_size=10, checkpoint_path=ckpt)

    # Os avisos se conferem pelo registro: um pytest.warns dentro do outro engole
    # os avisos do de fora no pytest 7, e o pytest 8 reemite o que não casa.
    with warnings.catch_warnings(record=True) as avisos, contextlib.suppress(KeyboardInterrupt):
        warnings.simplefilter("always")
        _roda(
            df,
            _llm(1, interrupcao, prefixo="B")[1],
            prompt="P2 {texto}",
            batch_size=10,
            checkpoint_path=ckpt,
        )
    mensagens = [str(aviso.message) for aviso in avisos]
    assert any("outra configuração" in mensagem for mensagem in mensagens)
    assert any("Execução interrompida" in mensagem for mensagem in mensagens) == isinstance(
        interrupcao, ProviderUsageLimitError
    )

    # Nas duas interrupções, B grava o próprio checkpoint, com a linha que pagou e
    # as pendentes, e C retoma dele, sem nenhuma resposta de A.
    chamadas, llm = _llm(100, SystemExit(), prefixo="C")
    saida = _roda(df, llm, prompt="P2 {texto}", batch_size=10, checkpoint_path=ckpt)

    assert len(chamadas) == 2
    assert saida["campo1"].tolist() == ["B1", "C1", "C2"]


def _assina(model_kwargs):
    return _run_signature(
        Modelo,
        "{texto}",
        provider="azure_openai",
        model="m",
        model_kwargs=model_kwargs,
        search_config=None,
        text_column="texto",
        status_col="status",
    )


@pytest.mark.parametrize(
    "credencial",
    [
        "api_key",
        "openai_api_key",
        "google_api_key",
        "huggingfacehub_api_token",
        "auth_token",
        "access_token",
        "credential",
        "credentials",
        "azure_ad_token",
        "azure_ad_token_provider",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
    ],
)
def test_credencial_fica_fora_da_assinatura(credencial):
    assert _assina({"temperature": 0, credencial: "x"}) == _assina({"temperature": 0})


@pytest.mark.parametrize("parametro", ["base_url", "azure_endpoint", "max_tokens", "temperature"])
def test_parametro_que_nao_e_credencial_continua_na_assinatura(parametro):
    assert _assina({parametro: "x"}) != _assina({parametro: "y"})


def test_token_renovado_retoma_a_execucao_interrompida(tmp_path):
    df = pd.DataFrame({"texto": ["a", "b", "c"]})
    opcoes = {"batch_size": 1, "checkpoint_path": tmp_path / "ckpt.csv"}
    with pytest.raises(KeyboardInterrupt):
        _roda(
            df,
            _llm(1, KeyboardInterrupt(), prefixo="A")[1],
            model_kwargs={"azure_ad_token": "t1"},
            **opcoes,
        )

    chamadas, llm = _llm(100, SystemExit(), prefixo="B")
    saida = _roda(df, llm, model_kwargs={"azure_ad_token": "t2"}, **opcoes)

    assert len(chamadas) == 2
    assert saida["campo1"].tolist() == ["A1", "B1", "B2"]


@pytest.mark.parametrize("outra", [["x", "y", "z"], ["x", "y"]])
def test_entrada_trocada_e_interrompida_nao_recebe_respostas_da_anterior(tmp_path, outra):
    ckpt = tmp_path / "ckpt.csv"
    _roda(
        pd.DataFrame({"texto": ["a", "b", "c"]}),
        _llm(100, SystemExit())[1],
        batch_size=10,
        checkpoint_path=ckpt,
    )
    df2 = pd.DataFrame({"texto": outra})

    with pytest.warns(UserWarning, match="outra entrada"), pytest.raises(KeyboardInterrupt):
        _roda(df2, _llm(0, KeyboardInterrupt())[1], batch_size=10, checkpoint_path=ckpt)

    chamadas, llm = _llm(100, SystemExit(), prefixo="novo")
    with pytest.warns(UserWarning, match="outra entrada"):
        saida = _roda(df2, llm, batch_size=10, checkpoint_path=ckpt)

    assert len(chamadas) == len(outra)
    assert saida["campo1"].str.startswith("novo").all()


def test_arquivo_que_nao_e_o_da_assinatura_nao_e_retomado(tmp_path):
    """Processo morto entre a gravação do checkpoint e a da assinatura."""
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b"]})
    _roda(df, _llm(100, SystemExit())[1], batch_size=10, checkpoint_path=ckpt)
    ckpt.write_text(ckpt.read_text(encoding="utf-8").replace("v1", "adulterado"), encoding="utf-8")

    chamadas, llm = _llm(100, SystemExit())
    with pytest.warns(UserWarning, match="não é o arquivo que a assinatura"):
        _roda(df, llm, batch_size=10, checkpoint_path=ckpt)

    assert len(chamadas) == 2


def test_status_column_trocado_avisa_e_recomeca(tmp_path):
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b", "c"]})
    with pytest.raises(SystemExit):
        _roda(df, _llm(1, SystemExit())[1], batch_size=1, checkpoint_path=ckpt, status_column="st")

    chamadas, llm = _llm(100, SystemExit())
    with pytest.warns(UserWarning, match="outra configuração"):
        _roda(df, llm, batch_size=1, checkpoint_path=ckpt)

    assert len(chamadas) == 3


def test_model_kwargs_com_chaves_int_e_str_nao_derruba_a_chamada(tmp_path):
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a"]})
    kwargs = {"logit_bias": {50256: -100, "7": 1}, "stop": ["fim", "."]}
    _roda(df, _llm(100, SystemExit())[1], batch_size=1, checkpoint_path=ckpt, model_kwargs=kwargs)

    chamadas, llm = _llm(100, SystemExit())
    _roda(df, llm, batch_size=1, checkpoint_path=ckpt, model_kwargs=kwargs)

    assert len(chamadas) == 0


@pytest.mark.parametrize("paralelo", [1, 2])
def test_marca_de_reprocessamento_interrompido_chega_ao_checkpoint(tmp_path, paralelo):
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": [f"t{i}" for i in range(4)]})
    saida = _roda(
        df, _llm(100, SystemExit(), prefixo="velho")[1], batch_size=1, checkpoint_path=ckpt
    )

    with pytest.warns(UserWarning, match="não foram reprocessadas"):
        _roda(
            saida,
            _llm(paralelo, ProviderUsageLimitError("limite"), prefixo="novo")[1],
            batch_size=1,
            checkpoint_path=ckpt,
            reprocess_columns=["campo1"],
            parallel_requests=paralelo,
        )

    gravado = read_df(str(ckpt), Modelo)
    velhas = gravado["campo1"].str.startswith("velho")
    assert velhas.any()
    assert (
        gravado.loc[velhas, "_error_details"].str.startswith("Reprocessamento interrompido").all()
    )

    chamadas, llm = _llm(100, SystemExit())
    final = _roda(df, llm, batch_size=1, checkpoint_path=ckpt)
    assert len(chamadas) == 0
    assert final.loc[final["campo1"].str.startswith("velho"), "_error_details"].notna().all()


def test_linha_concluida_vem_do_checkpoint_mesmo_com_valor_na_entrada(tmp_path):
    """Como na execução sem interrupção, que grava a resposta por cima da entrada."""
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b"], "campo1": [None, None], "campo2": [None, None]})
    saida = _roda(
        df, _llm(100, SystemExit())[1], modelo=ModeloOpcional, batch_size=1, checkpoint_path=ckpt
    )
    corrigida = saida.drop(columns=[c for c in saida.columns if c.startswith("_")], errors="ignore")
    corrigida.loc[0, "campo1"] = "corrigido à mão"

    chamadas, llm = _llm(100, SystemExit())
    final = _roda(corrigida, llm, modelo=ModeloOpcional, batch_size=1, checkpoint_path=ckpt)

    assert len(chamadas) == 0
    assert final["campo1"].tolist() == ["v1", "v2"]


class Dois(BaseModel):
    campo1: str | None = None
    campo2: str | None = None


def _llm_dois(limite, erro):
    chamadas = []

    def llm(*args, **kwargs):
        chamadas.append(1)
        if len(chamadas) > limite:
            raise erro
        n = len(chamadas)
        return {"data": {"campo1": f"llm{n}", "campo2": f"llm{n}"}, "usage": None}

    return chamadas, llm


def test_retomada_da_o_mesmo_resultado_que_a_execucao_sem_interrupcao(tmp_path):
    """Valor que a entrada já trazia antes da execução não vence a resposta paga."""
    reprocessar = ["campo1", "campo2"]
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b"], "campo1": ["humano", None]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _roda(
            df,
            _llm_dois(1, ProviderUsageLimitError("limite"))[1],
            modelo=Dois,
            batch_size=10,
            checkpoint_path=ckpt,
            reprocess_columns=reprocessar,
        )
        final = _roda(
            df,
            _llm_dois(100, SystemExit())[1],
            modelo=Dois,
            batch_size=10,
            checkpoint_path=ckpt,
            reprocess_columns=reprocessar,
        )

    assert final.loc[0, "campo1"] == "llm1"
    assert final.loc[0, "campo2"] == "llm1"


def test_celula_esvaziada_na_saida_volta_com_o_valor_do_checkpoint(tmp_path):
    """Sem coluna de status, a saída é entrada nova, e a linha concluída vem do checkpoint."""
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b"]})
    saida = _roda(
        df, _llm_dois(100, SystemExit())[1], modelo=Dois, batch_size=10, checkpoint_path=ckpt
    )
    saida.loc[0, "campo2"] = None

    chamadas, llm = _llm_dois(100, SystemExit())
    final = _roda(saida, llm, modelo=Dois, batch_size=10, checkpoint_path=ckpt)

    assert len(chamadas) == 0
    assert final["campo2"].tolist() == ["llm1", "llm2"]


def test_coluna_de_rotulo_nao_textual_nao_ganha_duplicata(tmp_path):
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b"], 0: [10, 20]})
    with pytest.warns(UserWarning, match="interrompida"):
        _roda(
            df, _llm(1, ProviderUsageLimitError("limite"))[1], batch_size=10, checkpoint_path=ckpt
        )

    final = _roda(df, _llm(100, SystemExit())[1], batch_size=10, checkpoint_path=ckpt)

    assert 0 in final.columns
    assert "0" not in final.columns


def test_objeto_com_endereco_de_memoria_em_model_kwargs_ainda_retoma(tmp_path):
    class Callback:
        pass

    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b"]})
    with pytest.warns(UserWarning, match="interrompida"):
        _roda(
            df,
            _llm(1, ProviderUsageLimitError("limite"))[1],
            batch_size=10,
            checkpoint_path=ckpt,
            model_kwargs={"callbacks": [Callback()]},
        )

    chamadas, llm = _llm(100, SystemExit())
    _roda(df, llm, batch_size=10, checkpoint_path=ckpt, model_kwargs={"callbacks": [Callback()]})

    assert len(chamadas) == 1


def test_checkpoint_que_nao_rele_com_as_linhas_da_entrada_recomeca(tmp_path, monkeypatch):
    """O CSV nem sempre relê o que gravou; a retomada não casa linhas deslocadas."""
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b", "c"]})
    with pytest.warns(UserWarning, match="interrompida"):
        _roda(
            df, _llm(1, ProviderUsageLimitError("limite"))[1], batch_size=10, checkpoint_path=ckpt
        )
    original = read_df
    monkeypatch.setattr(
        "dataframeit.core.read_df",
        lambda *a, **k: pd.concat([original(*a, **k)] * 2, ignore_index=True),
    )

    chamadas, llm = _llm(100, SystemExit())
    with pytest.warns(UserWarning, match="não relê com a coluna de status e as linhas"):
        _roda(df, llm, batch_size=10, checkpoint_path=ckpt)

    assert len(chamadas) == 3


def test_aviso_de_falha_da_assinatura_aponta_para_quem_chamou(tmp_path):
    ckpt = tmp_path / "ckpt.csv"
    original = Path.write_bytes

    def falha(self, *args, **kwargs):
        if self.name.endswith(".dataframeit.json.tmp"):
            msg = "disco cheio"
            raise OSError(msg)
        return original(self, *args, **kwargs)

    with patch.object(Path, "write_bytes", falha), warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        _roda(
            pd.DataFrame({"texto": ["a"]}),
            _llm(100, SystemExit())[1],
            batch_size=10,
            checkpoint_path=ckpt,
        )

    assinatura = [a for a in avisos if "assinatura do checkpoint" in str(a.message)]
    assert assinatura
    assert all(not a.filename.endswith("core.py") for a in assinatura)


class ComLista(BaseModel):
    tags: list[str] | None = None


def _llm_lista(limite, erro):
    chamadas = []

    def llm(*args, **kwargs):
        chamadas.append(1)
        if len(chamadas) > limite:
            raise erro
        return {"data": {"tags": [f"t{len(chamadas)}", "u"]}, "usage": None}

    return chamadas, llm


def test_campo_lista_em_array_do_numpy_nao_derruba_a_execucao(tmp_path):
    """O parquet relido e o polars entregam campo lista como array do numpy."""
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame(
        {
            "texto": ["a", "b"],
            "tags": [np.array(["x", "y"], dtype=object), np.array([np.int64(1)], dtype=object)],
        }
    )

    chamadas, llm = _llm_lista(100, SystemExit())
    final = _roda(
        df, llm, modelo=ComLista, batch_size=10, checkpoint_path=ckpt, reprocess_columns=["tags"]
    )

    assert len(chamadas) == 2
    assert list(final.loc[0, "tags"]) == ["t1", "u"]


def _retomada_manual_e_depois_a_entrada_original(tmp_path, modelo):
    """Execução interrompida, retomada à mão pela saída e morta, e a entrada original de novo."""
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b", "c"], "campo1": [None, None, None]})
    with pytest.warns(UserWarning, match="interrompida"):
        saida = _roda(
            df,
            _llm(1, ProviderUsageLimitError("limite"), prefixo="llm")[1],
            modelo=modelo,
            batch_size=1,
            checkpoint_path=ckpt,
        )
    _, segunda = _llm(1, SystemExit(), prefixo="llm")
    with pytest.raises(SystemExit):
        # A segunda execução começa a contar do zero: a linha 1 recebe "llm1".
        _roda(saida, segunda, modelo=modelo, batch_size=1, checkpoint_path=ckpt)

    chamadas, llm = _llm(100, SystemExit(), prefixo="nova")
    return chamadas, _roda(df, llm, modelo=modelo, batch_size=1, checkpoint_path=ckpt)


@pytest.mark.parametrize("modelo", [Modelo, ModeloOpcional])
def test_entrada_original_depois_de_retomada_manual_guarda_as_respostas_pagas(tmp_path, modelo):
    chamadas, final = _retomada_manual_e_depois_a_entrada_original(tmp_path, modelo)

    assert len(chamadas) == 1
    assert final["campo1"].tolist() == ["llm1", "llm1", "nova1"]


def test_conjunto_em_model_kwargs_assina_em_ordem_fixa():
    """A ordem de iteração de um set muda com a semente de hash do processo."""

    def assinatura(stop):
        return _run_signature(
            Modelo,
            "{texto}",
            provider="openai",
            model="m",
            model_kwargs={"stop": stop},
            search_config=None,
            text_column="texto",
            status_col="_dataframeit_status",
        )

    assert assinatura({"fim", "alfa", "zeta"}) == assinatura(["alfa", "fim", "zeta"])
    assert assinatura({1, "1", "a"}) == assinatura({"a", "1", 1})


def test_prazo_em_model_kwargs_nao_entra_na_assinatura():
    """Trocar o prazo do turno não muda a resposta, e não pode impedir a retomada."""

    def assinatura(model_kwargs):
        return _run_signature(
            Modelo,
            "{texto}",
            provider="codex",
            model="m",
            model_kwargs=model_kwargs,
            search_config=None,
            text_column="texto",
            status_col="_dataframeit_status",
        )

    base = assinatura({"effort": "low"})
    assert assinatura({"effort": "low", "timeout": 30}) == base
    assert assinatura({"effort": "low", "timeout": None}) == base
    assert assinatura({"effort": "high", "timeout": 30}) != base
    assert assinatura({"effort": "low", "max_retries": 2}) == base
    assert assinatura({"effort": "low", "retries": 3}) == base


def test_linha_com_erro_no_checkpoint_tambem_vem_dele(tmp_path):
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b", "c"], "campo1": ["m1", "m2", "m3"]})

    def falha_em_b(texto, *args, **kwargs):
        if texto.endswith("b"):
            msg = "resposta ruim"
            raise ValueError(msg)
        return {"data": {"campo1": f"llm-{texto[-1]}"}, "usage": None}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _roda(
            df,
            falha_em_b,
            batch_size=1,
            checkpoint_path=ckpt,
            max_retries=1,
            base_delay=0,
            reprocess_columns=["campo1"],
        )
    corrigida = df.copy()
    corrigida.loc[1, "campo1"] = "à mão"

    chamadas, llm = _llm(100, SystemExit())
    final = _roda(corrigida, llm, batch_size=1, checkpoint_path=ckpt)

    assert len(chamadas) == 0
    assert final["campo1"].tolist() == ["llm-a", "m2", "llm-c"]


@pytest.mark.parametrize("status_column", [None, "meu_status"])
def test_saida_com_a_coluna_de_status_devolvida_mantem_a_correcao(tmp_path, status_column):
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b", "c"]})
    saida = _roda(
        df,
        _llm(100, SystemExit())[1],
        batch_size=1,
        checkpoint_path=ckpt,
        status_column=status_column,
    )
    saida.loc[1, "campo1"] = "corrigido"
    saida[status_column or "_dataframeit_status"] = "processed"

    chamadas, llm = _llm(100, SystemExit())
    final = _roda(saida, llm, batch_size=1, checkpoint_path=ckpt, status_column=status_column)

    assert len(chamadas) == 0
    assert final["campo1"].tolist() == ["v1", "corrigido", "v3"]


class ComDict(BaseModel):
    extra: dict  # ty: ignore[missing-type-argument]


class ComListaDeDicts(BaseModel):
    extra: list[dict]  # ty: ignore[missing-type-argument]


_ESTRUTURAS = {
    ComDict: {"a": {"x": 1}, "b": {"y": 2}},
    ComListaDeDicts: {"a": [{"x": 1}], "b": [{"y": 2}, {"x": 3, "z": "t"}]},
}


@pytest.mark.parametrize("modelo", list(_ESTRUTURAS))
def test_estrutura_relida_do_checkpoint_parquet_e_a_gravada(tmp_path, modelo):
    """O parquet gravaria dicts como struct, com as chaves de todas as linhas."""
    pytest.importorskip("pyarrow")
    respostas = _ESTRUTURAS[modelo]
    ckpt = tmp_path / "ckpt.parquet"
    chamadas = []

    def llm(text, *args, **kwargs):
        chamadas.append(text)
        return {"data": {"extra": respostas[text]}, "usage": None}

    df = pd.DataFrame({"texto": ["a", "b"]})
    direta = _roda(df, llm, modelo=modelo, batch_size=1, checkpoint_path=ckpt)
    relido = read_df(str(ckpt), modelo)
    relido_sem_modelo = read_df(str(ckpt))
    retomada = _roda(df, llm, modelo=modelo, batch_size=1, checkpoint_path=ckpt)

    esperado = [respostas["a"], respostas["b"]]
    assert list(direta["extra"]) == esperado
    assert list(relido["extra"]) == esperado
    assert list(relido_sem_modelo["extra"]) == esperado
    assert list(retomada["extra"]) == esperado
    assert chamadas == ["a", "b"]


@pytest.mark.parametrize("formato", ["csv", "parquet"])
def test_campo_lista_da_saida_polars_volta_igual_do_checkpoint(tmp_path, formato):
    """A saída polars traz o campo lista como array do numpy, ao lado das listas novas."""
    pl = pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    ckpt = tmp_path / f"ckpt.{formato}"
    df = pl.DataFrame({"texto": ["a", "b", "c"]})
    with pytest.warns(UserWarning, match="interrompida"):
        saida = _roda(
            df,
            _llm_lista(1, ProviderUsageLimitError("limite"))[1],
            modelo=ComLista,
            batch_size=1,
            checkpoint_path=ckpt,
        )

    chamadas, llm = _llm_lista(100, SystemExit())
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Falha ao gravar o checkpoint")
        final = _roda(saida, llm, modelo=ComLista, batch_size=1, checkpoint_path=ckpt)

    assert len(chamadas) == 2
    esperado = [["t1", "u"], ["t1", "u"], ["t2", "u"]]
    assert final["tags"].to_list() == esperado
    assert list(read_df(str(ckpt), ComLista)["tags"]) == esperado


class Itens(BaseModel):
    itens: list[str]


class ComAninhado(BaseModel):
    interno: Itens


@pytest.mark.parametrize("formato", ["csv", "parquet"])
def test_array_dentro_de_modelo_aninhado_volta_igual_do_checkpoint(tmp_path, formato):
    """A saída polars traz a lista do modelo aninhado como array dentro do dict."""
    pl = pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    ckpt = tmp_path / f"ckpt.{formato}"
    chamadas = []
    limite = ProviderUsageLimitError("limite")

    def llm(text, *args, **kwargs):
        chamadas.append(text)
        if chamadas == ["a", "b"]:
            raise limite
        return {"data": {"interno": {"itens": [text, "z"]}}, "usage": None}

    df = pl.DataFrame({"texto": ["a", "b"]})
    with pytest.warns(UserWarning, match="interrompida"):
        saida = _roda(df, llm, modelo=ComAninhado, batch_size=1, checkpoint_path=ckpt)
    _roda(saida, llm, modelo=ComAninhado, batch_size=1, checkpoint_path=ckpt)

    relido = read_df(str(ckpt), ComAninhado)
    assert list(relido["interno"]) == [{"itens": ["a", "z"]}, {"itens": ["b", "z"]}]


class ComData(BaseModel):
    quando: dict[str, dt.date]


class ComTupla(BaseModel):
    par: tuple[int, str]


class ComChaveInt(BaseModel):
    mapa: dict[int, str]


_TIPADOS = {
    ComData: ("quando", lambda texto: {texto: dt.date(2024, 1, 2)}),
    ComTupla: ("par", lambda texto: (1, texto)),
    ComChaveInt: ("mapa", lambda texto: {1: texto, 10: texto, 2: texto}),
}


@pytest.mark.parametrize("formato", ["csv", "parquet"])
@pytest.mark.parametrize("modelo", list(_TIPADOS))
def test_valor_retomado_do_checkpoint_tem_o_tipo_do_campo(tmp_path, modelo, formato):
    """Data, tupla e chave int, que o JSON não guarda, voltam da retomada com o tipo declarado."""
    pytest.importorskip("pyarrow")
    campo, resposta = _TIPADOS[modelo]
    ckpt = tmp_path / f"ckpt.{formato}"

    def llm(text, *args, **kwargs):
        return {"data": modelo(**{campo: resposta(text)}).model_dump(), "usage": None}

    df = pd.DataFrame({"texto": ["a", "b"]})
    direta = _roda(df, llm, modelo=modelo, batch_size=1, checkpoint_path=ckpt)
    _, sem_llm = _llm(0, SystemExit())
    retomada = _roda(df, sem_llm, modelo=modelo, batch_size=1, checkpoint_path=ckpt)

    assert list(retomada[campo]) == list(direta[campo])
    assert [type(v) for v in retomada[campo]] == [type(v) for v in direta[campo]]


def test_coluna_do_usuario_volta_nativa_do_checkpoint_parquet(tmp_path):
    """Só os campos de estrutura do modelo viram JSON no parquet."""
    pytest.importorskip("pyarrow")
    ckpt = tmp_path / "ckpt.parquet"
    df = pd.DataFrame({"texto": ["a", "b"], "meta": [["m1", "m2"], ["m3"]]})
    _roda(df, _llm_lista(100, SystemExit())[1], modelo=ComLista, batch_size=1, checkpoint_path=ckpt)

    relido = read_df(str(ckpt), ComLista)
    assert [list(v) for v in relido["meta"]] == [["m1", "m2"], ["m3"]]
    assert list(relido["tags"]) == [["t1", "u"], ["t2", "u"]]


class Cor(Enum):
    AZUL = "azul"


class CoresComoTexto(BaseModel):
    model_config = ConfigDict(use_enum_values=True)
    cores: list[Cor]


class CoresComoEnum(BaseModel):
    cores: list[Cor]


class Exclamado(BaseModel):
    n: list[str]

    @field_validator("n")
    @classmethod
    def exclama(cls, valor):
        return [f"{item}!" for item in valor]


class ComValidador(BaseModel):
    interno: Exclamado


class ExclamaAteDuasVezes(BaseModel):
    """A segunda passada do validador sobre o valor já validado falha."""

    n: list[str]

    @field_validator("n")
    @classmethod
    def exclama(cls, valor):
        if any(item.count("!") > 1 for item in valor):
            msg = "exclamação demais"
            raise ValueError(msg)
        return [f"{item}!" for item in valor]


class FiltraPorOutroCampo(BaseModel):
    """O validador de `itens` lê `tem_itens`, que só a linha inteira traz."""

    tem_itens: bool
    itens: list[str]

    @field_validator("itens")
    @classmethod
    def so_com_itens(cls, valor, info):
        return valor if info.data.get("tem_itens") else []


class DatasDepoisDoInicio(BaseModel):
    inicio: dt.date
    datas: list[dt.date]

    @model_validator(mode="after")
    def depois_do_inicio(self):
        if any(data < self.inicio for data in self.datas):
            msg = "data antes do início"
            raise ValueError(msg)
        return self


class DatasEmTexto(BaseModel):
    datas: list[dt.date]

    @field_serializer("datas")
    def em_texto(self, valor):
        return [str(item) for item in valor]


class NomePorAlias(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True, validate_by_name=True)
    nome: str = Field(alias="Nome")


class SubmodeloPorAlias(BaseModel):
    """O submodelo com serialize_by_alias é gravado pelo nome dos campos, como o modelo."""

    subs: list[NomePorAlias]


class Convergente(BaseModel):
    """O validador muda "b" para "c" e deixa "c" como está: estável, mas não idempotente."""

    n: list[str]

    @field_validator("n")
    @classmethod
    def avanca(cls, valor):
        proximo = {"a": "b", "b": "c"}
        return [proximo.get(item, item) for item in valor]


_POR_EXECUCAO = {
    SubmodeloPorAlias: lambda texto: {"subs": [{"Nome": texto}]},
    Convergente: lambda texto: {"n": ["a"]},
    CoresComoTexto: lambda texto: {"cores": [Cor.AZUL]},
    CoresComoEnum: lambda texto: {"cores": [Cor.AZUL]},
    ComValidador: lambda texto: {"interno": {"n": [texto]}},
    ExclamaAteDuasVezes: lambda texto: {"n": [texto]},
    FiltraPorOutroCampo: lambda texto: {"tem_itens": True, "itens": [texto]},
    DatasDepoisDoInicio: lambda texto: {
        "inicio": dt.date(2024, 1, 1),
        "datas": [dt.date(2024, 1, 2)],
    },
    DatasEmTexto: lambda texto: {"datas": [dt.date(2024, 1, 2)]},
}


@pytest.mark.parametrize("formato", ["csv", "parquet"])
@pytest.mark.parametrize("modelo", list(_POR_EXECUCAO))
def test_retomadas_seguidas_devolvem_o_que_a_execucao_gravou(tmp_path, modelo, formato):
    """Cada execução processa uma linha e é interrompida; a próxima retoma do checkpoint."""
    pytest.importorskip("pyarrow")
    ckpt = tmp_path / f"ckpt.{formato}"
    df = pd.DataFrame({"texto": ["a", "b", "c"]})

    def resposta(text):
        return modelo(**_POR_EXECUCAO[modelo](text)).model_dump(by_alias=False)

    direta = _roda(df, lambda text, *a, **k: {"data": resposta(text), "usage": None}, modelo=modelo)
    for _ in range(2):
        with pytest.warns(UserWarning, match="interrompida"):
            _roda(
                df,
                _uma_linha_por_execucao(resposta),
                modelo=modelo,
                batch_size=1,
                checkpoint_path=ckpt,
            )
    final = _roda(
        df, _uma_linha_por_execucao(resposta), modelo=modelo, batch_size=1, checkpoint_path=ckpt
    )

    for campo in modelo.model_fields:
        assert list(final[campo]) == list(direta[campo])


def test_campo_excluido_do_dump_nao_derruba_a_retomada(tmp_path):
    """Campo com exclude=True não sai no model_dump da linha validada."""

    class ComOculto(BaseModel):
        tags: list[str]
        oculto: list[str] = Field(default_factory=list, exclude=True)

    df = pd.DataFrame(
        {
            "texto": ["a"],
            "tags": [["x"]],
            "oculto": [["y"]],
            "_dataframeit_status": ["processed"],
        }
    )
    saida = _roda(df, _llm(0, SystemExit())[1], modelo=ComOculto)

    assert list(saida["tags"]) == [["x"]]
    assert list(saida["oculto"]) == [["y"]]


def test_valor_que_o_json_nao_compara_fica_como_relido():
    """Chave Enum não vira JSON, e a volta ao tipo não tem com o que comparar."""

    class PorCor(BaseModel):
        contagem: dict[Cor, int]

    df = pd.DataFrame(
        {"texto": ["a"], "contagem": [{"azul": 1}], "_dataframeit_status": ["processed"]}
    )
    saida = _roda(df, _llm(0, SystemExit())[1], modelo=PorCor)

    assert list(saida["contagem"]) == [{"azul": 1}]


def test_campo_excluido_e_ausente_nao_derruba_a_retomada():
    """Sem a coluna, o campo excluído do dump não tem valor a completar."""

    class ComOculto(BaseModel):
        tags: list[str]
        oculto: list[str] = Field(default_factory=list, exclude=True)

    df = pd.DataFrame({"texto": ["a"], "tags": [["x"]], "_dataframeit_status": ["processed"]})
    saida = _roda(df, _llm(0, SystemExit())[1], modelo=ComOculto)

    assert list(saida["tags"]) == [["x"]]


class AlternaNumero(BaseModel):
    """O validador troca int por float e float por int a cada passada."""

    n: list[int | float]

    @field_validator("n")
    @classmethod
    def alterna(cls, valor):
        return [float(item) if isinstance(item, int) else int(item) for item in valor]


@pytest.mark.parametrize("formato", ["csv", "parquet"])
def test_volta_ao_tipo_distingue_int_de_float(tmp_path, formato):
    """1 e 1.0 são o mesmo valor em Python, mas não o mesmo JSON."""
    pytest.importorskip("pyarrow")
    ckpt = tmp_path / f"ckpt.{formato}"
    df = pd.DataFrame({"texto": ["a"]})

    def llm(text, *args, **kwargs):
        return {"data": AlternaNumero(n=[1]).model_dump(), "usage": None}

    direta = _roda(df, llm, modelo=AlternaNumero, batch_size=1, checkpoint_path=ckpt)
    retomada = _roda(
        df, _llm(0, SystemExit())[1], modelo=AlternaNumero, batch_size=1, checkpoint_path=ckpt
    )

    assert [type(item) for item in retomada["n"][0]] == [type(item) for item in direta["n"][0]]


def test_estrutura_funda_demais_para_o_json_fica_como_relida():
    profunda: list[Any] = []
    for _ in range(100_000):
        profunda = [profunda]

    assert _same_json(profunda, profunda) is False


def _llm_fixo(valor, limite):
    chamadas = []
    limite_de_uso = ProviderUsageLimitError("limite")

    def llm(text, *args, **kwargs):
        chamadas.append(text)
        if len(chamadas) > limite:
            raise limite_de_uso
        return {"data": {"campo1": valor}, "usage": None}

    return chamadas, llm


def test_texto_com_cara_de_numero_volta_como_texto_da_retomada_csv(tmp_path):
    """O checkpoint é relido com o modelo, que lê os campos de texto como texto."""
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b"]})
    with pytest.warns(UserWarning, match="interrompida"):
        _roda(df, _llm_fixo("001", 1)[1], batch_size=1, checkpoint_path=ckpt)

    chamadas, llm = _llm_fixo("002", 100)
    final = _roda(df, llm, batch_size=1, checkpoint_path=ckpt)

    assert list(final["campo1"]) == ["001", "002"]
    assert chamadas == ["b"]


def test_campo_do_modelo_vazio_em_float_recebe_o_texto_do_checkpoint(tmp_path):
    """Coluna do modelo só com NaN chega como float, e o texto relido cabe nela."""
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b"], "campo1": [np.nan, np.nan]})
    with pytest.warns(UserWarning, match="interrompida"):
        _roda(df, _llm_fixo("x", 1)[1], batch_size=1, checkpoint_path=ckpt)

    final = _roda(df, _llm_fixo("y", 100)[1], batch_size=1, checkpoint_path=ckpt)

    assert list(final["campo1"]) == ["x", "y"]


def test_assinatura_que_nao_e_objeto_json_recomeca(tmp_path):
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a"]})
    _roda(df, _llm_fixo("x", 100)[1], batch_size=1, checkpoint_path=ckpt)
    Path(f"{ckpt}.dataframeit.json").write_text("[1, 2]", encoding="utf-8")

    chamadas, llm = _llm_fixo("y", 100)
    with pytest.warns(UserWarning, match="não tem a assinatura"):
        final = _roda(df, llm, batch_size=1, checkpoint_path=ckpt)

    assert chamadas == ["a"]
    assert list(final["campo1"]) == ["y"]


def _uma_linha_por_execucao(resposta):
    """LLM que responde uma linha e interrompe a execução na seguinte."""
    chamadas = []
    limite = ProviderUsageLimitError("limite")

    def llm(text, *args, **kwargs):
        chamadas.append(text)
        if len(chamadas) > 1:
            raise limite
        return {"data": resposta(text), "usage": None}

    return llm


class Nivel(Enum):
    BAIXO = 1


class Nota(Enum):
    """Valor em texto que o CSV e o XLSX releriam como número."""

    A = "1"


class Estrito(BaseModel):
    model_config = ConfigDict(strict=True)
    datas: list[dt.date]
    par: tuple[int, str]
    cores: list[Cor]
    dia: dt.date
    quando: dt.datetime
    cor: Cor
    nivel: Nivel
    nota: Nota
    n: int
    ok: bool


class Escalares(BaseModel):
    dia: dt.date
    quando: dt.datetime
    cor: Cor
    nivel: Nivel
    nota: Nota
    n: int
    ok: bool


_RESPOSTA_TIPADA = {
    "datas": [dt.date(2024, 1, 2)],
    "par": (1, "a"),
    "cores": [Cor.AZUL],
    "dia": dt.date(2024, 1, 2),
    "quando": dt.datetime(2024, 1, 2, 3, 4, 5),  # noqa: DTZ001 (o XLSX não guarda fuso)
    "cor": Cor.AZUL,
    "nivel": Nivel.BAIXO,
    "nota": Nota.A,
    "n": 3,
    "ok": True,
}


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
@pytest.mark.parametrize("modelo", [Estrito, Escalares])
def test_retomada_devolve_o_tipo_declarado_em_todo_campo(tmp_path, modelo, formato):
    """Strict ou não, todo campo volta do checkpoint parcial como a execução direta o dá (#178).

    A coluna com linha pendente devolve o int como float, o XLSX devolve a
    data como datetime e o bool como float, e o CSV devolve data e Enum como
    texto, e o Enum de valor int como float.
    """
    pytest.importorskip("pyarrow")
    if formato == "xlsx":
        pytest.importorskip("openpyxl")
    ckpt = tmp_path / f"ckpt.{formato}"
    df = pd.DataFrame({"texto": ["a", "b", "c"]})

    def resposta(text):
        return modelo(
            **{campo: _RESPOSTA_TIPADA[campo] for campo in modelo.model_fields}
        ).model_dump()

    direta = _roda(df, lambda text, *a, **k: {"data": resposta(text), "usage": None}, modelo=modelo)
    for _ in range(2):
        with pytest.warns(UserWarning, match="interrompida"):
            _roda(
                df,
                _uma_linha_por_execucao(resposta),
                modelo=modelo,
                batch_size=1,
                checkpoint_path=ckpt,
            )
    final = _roda(
        df, _uma_linha_por_execucao(resposta), modelo=modelo, batch_size=1, checkpoint_path=ckpt
    )

    for campo in modelo.model_fields:
        assert list(final[campo]) == list(direta[campo])
        assert [type(v) for v in final[campo]] == [type(v) for v in direta[campo]]


class EstritoComNumero(BaseModel):
    model_config = ConfigDict(strict=True)
    datas: list[dt.date]
    n: int


def test_valor_que_o_strict_recusa_pelo_conteudo_continua_acusado():
    """Sem strict, "3" vira 3; o campo só é aceito quando o valor validado diz o mesmo."""
    df = pd.DataFrame(
        {"datas": ['["2024-01-02"]'], "n": ["3"], "_dataframeit_status": ["processed"]}
    )

    incompativeis, _ = _validate_processed_rows(
        df, "_dataframeit_status", EstritoComNumero, {"datas"}
    )

    assert incompativeis == ["n"]


def test_campo_recusado_tambem_sem_strict_e_o_unico_acusado():
    """A data em texto, que só o strict recusa, não entra no reprocess_columns pedido."""
    df = pd.DataFrame(
        {"datas": ['["2024-01-02"]'], "n": ["três"], "_dataframeit_status": ["processed"]}
    )

    incompativeis, _ = _validate_processed_rows(
        df, "_dataframeit_status", EstritoComNumero, {"datas"}
    )

    assert incompativeis == ["n"]


class SubComMarca(BaseModel):
    """Submodelo cujo validador muda o nome a cada passada."""

    model_config = ConfigDict(strict=True)
    dia: dt.date
    n: int = 0
    nome: str

    @field_validator("nome")
    @classmethod
    def marca(cls, valor):
        return valor + "!"


class EstritoComSubmodelo(BaseModel):
    model_config = ConfigDict(strict=True)
    sub: SubComMarca
    itens: list[SubComMarca] = []


def _valida_sub(sub, itens="[]"):
    df = pd.DataFrame({"sub": [sub], "itens": [itens], "_dataframeit_status": ["processed"]})
    return _validate_processed_rows(
        df, "_dataframeit_status", EstritoComSubmodelo, {"sub", "itens"}
    )


def test_strict_compara_so_o_caminho_do_erro_e_nao_o_que_o_validador_muda():
    """A data em texto do submodelo é aceita, e o nome, que o validador muda de novo, fica como relido."""
    sub = '{"dia": "2024-01-02", "n": 1, "nome": "x!"}'
    itens = '[{"dia": "2024-01-03", "n": 0, "nome": "y!"}]'

    incompativeis, valores = _valida_sub(sub, itens)

    assert incompativeis == []
    assert valores[(0, "sub")] == {"dia": dt.date(2024, 1, 2), "n": 1, "nome": "x!"}
    assert valores[(0, "itens")] == [{"dia": dt.date(2024, 1, 3), "n": 0, "nome": "y!"}]


def test_strict_continua_acusando_o_valor_recusado_pelo_conteudo_no_submodelo():
    incompativeis, _ = _valida_sub('{"dia": "2024-01-02", "n": "3", "nome": "x!"}')

    assert incompativeis == ["sub"]


@pytest.mark.parametrize(
    ("validado", "relido", "caminho", "igual"),
    [
        ({"a": dt.date(2024, 1, 2), "b": 2}, {"a": "2024-01-02", "b": 1}, ("a",), True),
        ({"a": 1}, {"a": 1.0}, ("a",), False),
        (dt.date(2024, 1, 2), "2024-01-02", (), True),
        ((dt.date(2024, 1, 2), 2), ["2024-01-02", 1], (0,), True),
        ([dt.date(2024, 1, 2), 2], ["2024-01-02", 1], (1,), False),
        # O passo que um lado não tem encerra a descida, e o nível inteiro se compara.
        ({"a": 1, "b": 2}, {"a": 1, "b": 3}, ("Sub", "a"), False),
        ({"a": 1}, {"a": 1}, ("Sub", "a"), True),
        # A chave que só um lado tem também encerra a descida.
        ({"a": 1}, {}, ("a",), False),
        ({}, {"a": 1}, ("a",), False),
        ([1, 2], [1, 3], ("list[int]", 0), False),
        ([1, 2], [1, 3], (2,), False),
        ([1, 2], [1, 2], (2,), True),
        (dt.date(2024, 1, 2), "2024-01-02", ("date",), True),
    ],
)
def test_comparacao_pelo_caminho_do_erro(validado, relido, caminho, igual):
    assert _same_at(validado, relido, caminho) is igual


class EstritoVariado(BaseModel):
    model_config = ConfigDict(strict=True)
    n: int | None = None
    ok: bool | None = None
    # O dump não traz o 3, e o campo fica sem valor validado para comparar.
    oculto: int | None = Field(default=None, exclude_if=lambda valor: valor == 3)


@pytest.mark.parametrize(
    ("campo", "valor"),
    [
        ("n", True),
        ("ok", 1),
        ("n", float(2**53)),
        ("oculto", "3"),
    ],
)
def test_igualdade_do_python_mais_larga_que_o_arquivo_continua_acusada(campo, valor):
    """True == 1, e o float de 2**53 em diante já pode ter perdido dígitos do inteiro.

    O campo excluído do dump não tem valor validado para comparar.
    """
    df = pd.DataFrame({campo: [valor], "_dataframeit_status": ["processed"]}, dtype=object)

    incompativeis, _ = _validate_processed_rows(df, "_dataframeit_status", EstritoVariado, set())

    assert incompativeis == [campo]


def test_bool_relido_como_float_do_xlsx_volta_como_bool():
    df = pd.DataFrame({"ok": [1.0], "_dataframeit_status": ["processed"]}, dtype=object)

    incompativeis, valores = _validate_processed_rows(
        df, "_dataframeit_status", EstritoVariado, set()
    )

    assert incompativeis == []
    assert valores[(0, "ok")] is True


def test_valor_que_o_dump_nao_traz_fica_como_relido():
    """Sem o valor validado, não há volta ao tipo, e a célula fica como foi relida."""
    df = pd.DataFrame({"oculto": [3], "_dataframeit_status": ["processed"]}, dtype=object)

    incompativeis, valores = _validate_processed_rows(
        df, "_dataframeit_status", EstritoVariado, set()
    )

    assert incompativeis == []
    assert (0, "oculto") not in valores


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
def test_checkpoint_grava_enum_escalar_pelo_valor(tmp_path, formato):
    """O CSV e o XLSX gravariam "Cor.AZUL", e o parquet recusaria a coluna."""
    pytest.importorskip("pyarrow")
    if formato == "xlsx":
        pytest.importorskip("openpyxl")
    ckpt = tmp_path / f"ckpt.{formato}"

    _save_checkpoint(pd.DataFrame({"cor": [Cor.AZUL, None]}), ckpt, structures=frozenset())

    assert read_df(str(ckpt))["cor"][0] == "azul"


# 2**53 + 1, o primeiro inteiro que o float64 arredonda.
_INTEIRO_GRANDE = 9007199254740993
# Acima do Int64, que o pyarrow infere de uma coluna de objeto com int.
_ACIMA_DO_INT64 = 2**63 + 5


def _celulas_gravadas(ckpt, coluna):
    """A coluna como está no arquivo, sem a inferência de tipo do leitor do pandas."""
    if ckpt.suffix == ".parquet":
        pq = pytest.importorskip("pyarrow.parquet")
        return pq.read_table(ckpt, columns=[coluna]).column(coluna).to_pylist()
    with ckpt.open(encoding="utf-8", newline="") as arquivo:
        return [linha[coluna] for linha in csv.DictReader(arquivo)]


@pytest.mark.parametrize("valor", [_INTEIRO_GRANDE, 2**63 - 1])
@pytest.mark.parametrize("formato", ["csv", "parquet"])
# NaN chega, por exemplo, da entrada que já trazia a coluna do campo em float64.
@pytest.mark.parametrize("ausente", [None, np.nan], ids=["None", "NaN"])
def test_checkpoint_grava_inteiro_grande_ao_lado_de_ausente(tmp_path, formato, valor, ausente):
    """A coluna com int e célula ausente não passa por float64 antes do arquivo (#223)."""
    pq = pytest.importorskip("pyarrow.parquet")
    ckpt = tmp_path / f"ckpt.{formato}"

    # O índice da entrada, que o checkpoint não grava, não precisa ser 0..n-1.
    _save_checkpoint(
        pd.DataFrame({"nota": [valor, ausente]}, index=[10, 20], dtype=object),
        ckpt,
        structures=frozenset(),
    )

    esperado = [str(valor), ""] if formato == "csv" else [valor, None]
    assert _celulas_gravadas(ckpt, "nota") == esperado
    if formato == "parquet":
        assert str(pq.read_schema(ckpt).field("nota").type) == "int64"


def test_checkpoint_parquet_grava_int_acima_do_int64_sem_celula_vazia(tmp_path):
    """Sem célula vazia, a coluna fica no uint64 que o pandas infere, como antes (#223)."""
    pq = pytest.importorskip("pyarrow.parquet")
    ckpt = tmp_path / "ckpt.parquet"

    _save_checkpoint(
        pd.DataFrame({"nota": [_ACIMA_DO_INT64, 7]}, dtype=object), ckpt, structures=frozenset()
    )

    assert _celulas_gravadas(ckpt, "nota") == [_ACIMA_DO_INT64, 7]
    assert str(pq.read_schema(ckpt).field("nota").type) == "uint64"


class NotaInteira(BaseModel):
    nota: int


class NotaOpcional(BaseModel):
    nota: int | None = None


class NotaEstrita(BaseModel):
    model_config = ConfigDict(strict=True)
    nota: int


def _interrompe_depois_de_gravar(df, ckpt, modelo, valor):
    with pytest.warns(UserWarning, match="interrompida"):
        _roda(
            df,
            _uma_linha_por_execucao(lambda text: {"nota": valor}),
            modelo=modelo,
            batch_size=1,
            checkpoint_path=ckpt,
        )


def _retoma(df, ckpt, modelo):
    return _roda(
        df,
        lambda text, *a, **k: {"data": {"nota": 7}, "usage": None},
        modelo=modelo,
        batch_size=1,
        checkpoint_path=ckpt,
    )


# O int acima do Int64 ao lado da célula vazia não vai ao parquet.
@pytest.mark.parametrize(
    ("formato", "valor"),
    [("csv", _INTEIRO_GRANDE), ("csv", _ACIMA_DO_INT64), ("parquet", _INTEIRO_GRANDE)],
)
@pytest.mark.parametrize("entrada", ["pandas", "polars"])
@pytest.mark.parametrize("modelo", [NotaInteira, NotaOpcional, NotaEstrita])
def test_inteiro_grande_com_linha_pendente_volta_exato_da_retomada(
    tmp_path, modelo, formato, entrada, valor
):
    """As linhas pendentes deixam célula vazia ao lado do int, na gravação e na releitura (#223)."""
    pytest.importorskip("pyarrow")
    if entrada == "polars":
        pl = pytest.importorskip("polars")
        df = pl.DataFrame({"texto": ["a", "b", "c"]})
    else:
        df = pd.DataFrame({"texto": ["a", "b", "c"]})
    ckpt = tmp_path / f"ckpt.{formato}"

    with warnings.catch_warnings():
        # Na saída polars, o int acima do Int64 sai numa coluna Object, com aviso.
        warnings.filterwarnings("ignore", message=".*tipo Object")
        _interrompe_depois_de_gravar(df, ckpt, modelo, valor)
        gravado = str(valor) if formato == "csv" else valor
        assert _celulas_gravadas(ckpt, "nota")[0] == gravado
        final = _retoma(df, ckpt, modelo)

    assert list(final["nota"]) == [valor, 7, 7]
    assert type(final["nota"][0]) is int


def test_int_acima_do_int64_com_linha_pendente_nao_vai_ao_checkpoint_parquet(tmp_path):
    """O pyarrow recusa a coluna object com esse int e célula vazia: a gravação falha com aviso.

    A execução segue e devolve o int exato; sem checkpoint gravado, a retomada recomeça.
    """
    pytest.importorskip("pyarrow")
    df = pd.DataFrame({"texto": ["a", "b", "c"]})
    ckpt = tmp_path / "ckpt.parquet"

    # Saem dois avisos, e o pytest.warns do piso (7.0) não devolve o que não casa.
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        parcial = _roda(
            df,
            _uma_linha_por_execucao(lambda text: {"nota": _ACIMA_DO_INT64}),
            modelo=NotaInteira,
            batch_size=1,
            checkpoint_path=ckpt,
        )

    mensagens = [str(aviso.message) for aviso in avisos]
    assert any("Falha ao gravar o checkpoint" in m and "OverflowError" in m for m in mensagens)
    assert any("Execução interrompida" in m for m in mensagens)
    assert parcial["nota"][0] == _ACIMA_DO_INT64
    assert not ckpt.exists()


def test_inteiro_grande_do_checkpoint_xlsx_volta_arredondado_e_strict_o_recusa(tmp_path):
    """O XLSX guarda o número como double: sem strict, o int volta arredondado; com strict, é recusado."""
    pytest.importorskip("openpyxl")
    df = pd.DataFrame({"texto": ["a", "b", "c"]})
    for modelo in (NotaInteira, NotaEstrita):
        with pytest.warns(UserWarning, match=r"arredonda o inteiro acima de 2\*\*53"):
            _interrompe_depois_de_gravar(
                df, tmp_path / f"{modelo.__name__}.xlsx", modelo, _INTEIRO_GRANDE
            )

    final = _retoma(df, tmp_path / "NotaInteira.xlsx", NotaInteira)

    assert final["nota"][0] == _INTEIRO_GRANDE - 1
    with pytest.raises(ValueError, match="campos incompatíveis"):
        _retoma(df, tmp_path / "NotaEstrita.xlsx", NotaEstrita)


# =============================================================================
# Texto vazio, Literal com None e coleções voltam do checkpoint como gravados
# =============================================================================


def _direta_e_retomada(tmp_path, formato, modelo, resposta, *, entrada="pandas"):
    """(saída sem interrupção, saída da retomada, linhas chamadas na retomada).

    A resposta passa pelo model_dump(by_alias=False), como a dos providers. A primeira
    execução com checkpoint responde a linha "a" e é interrompida na "b", e a
    retomada pelo mesmo checkpoint só tem a "b" por responder. Com `entrada`
    "polars", as três execuções recebem e devolvem DataFrame polars.
    """
    if formato == "xlsx":
        pytest.importorskip("openpyxl")
    if formato == "parquet":
        pytest.importorskip("pyarrow")
    ckpt = tmp_path / f"ckpt.{formato}"
    df = pd.DataFrame({"texto": ["a", "b"]})
    if entrada == "polars":
        df = pytest.importorskip("polars").from_pandas(df)

    def dump(text):
        return modelo.model_validate(resposta(text)).model_dump(by_alias=False)

    chamadas = []

    def responde(text, *args, **kwargs):
        chamadas.append(text)
        return {"data": dump(text), "usage": None}

    direta = _roda(df, responde, modelo=modelo)
    with pytest.warns(UserWarning, match="interrompida"):
        _roda(df, _uma_linha_por_execucao(dump), modelo=modelo, batch_size=1, checkpoint_path=ckpt)
    chamadas.clear()
    retomada = _roda(df, responde, modelo=modelo, batch_size=1, checkpoint_path=ckpt)
    return direta, retomada, chamadas


class ComPadrao(BaseModel):
    campo1: str = "padrão"


class ComPadraoNone(BaseModel):
    # O pydantic não valida o default, e o campo str guarda o None dele.
    campo1: str = None  # ty: ignore[invalid-assignment]


class ComOcultoNoDump(BaseModel):
    campo1: str = Field(default="padrão", exclude=True)


class ComFabricaNone(BaseModel):
    # A fábrica, como o default, não passa pela validação do tipo.
    campo1: str = Field(default_factory=lambda: None)  # ty: ignore[invalid-assignment]


class ComFabricaDosDados(BaseModel):
    # A fábrica que lê os outros campos só é chamada com eles, na validação.
    campo1: str = Field(default_factory=lambda dados: None)


class ComFabricaPadrao(BaseModel):
    campo1: str = Field(default_factory=lambda: "padrão")


class ComQualquer(BaseModel):
    # Aceita texto, e também None: a célula vazia é o None da resposta.
    campo1: Any


class Decisao(BaseModel):
    # A forma do caso relatado, que o lint recusa por estilo.
    campo1: Literal["NA", "deferido", None]  # noqa: PYI061


@pytest.mark.parametrize("formato", ["csv", "xlsx"])
@pytest.mark.parametrize(
    ("modelo", "resposta", "valor"),
    [
        (Modelo, {"campo1": ""}, ""),
        (Modelo, {"campo1": "=1+1"}, "=1+1"),
        (ComPadrao, {"campo1": ""}, ""),
        (ModeloOpcional, {"campo1": None}, None),
        (ComPadraoNone, {}, None),
        (ComFabricaNone, {}, None),
        (ComFabricaDosDados, {}, None),
        (ComFabricaPadrao, {"campo1": ""}, ""),
        (ComQualquer, {"campo1": None}, None),
        (ComOcultoNoDump, {"campo1": "x"}, None),
        (Decisao, {"campo1": "NA"}, "NA"),
        (Decisao, {"campo1": None}, None),
    ],
    ids=[
        "str-vazio",
        "str-com-igual",
        "str-com-padrao-vazio",
        "opcional-none",
        "str-com-padrao-none-none",
        "str-com-fabrica-none-none",
        "str-com-fabrica-dos-dados-none",
        "str-com-fabrica-vazio",
        "qualquer-none",
        "str-fora-do-dump-none",
        "literal-com-none-na",
        "literal-com-none-none",
    ],
)
def test_texto_do_checkpoint_textual_volta_como_a_execucao_o_gravou(
    tmp_path, formato, modelo, resposta, valor
):
    """O texto vazio do campo que não admite None volta vazio, e o None dos demais volta None.

    O CSV e o XLSX gravam "" e None na mesma célula vazia. O "NA" do Literal com
    None é texto, e o "=1+1" vai ao XLSX como texto, e não como fórmula. O campo
    com exclude=True não sai no model_dump, e a célula dele fica None.
    """
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path,
        formato,
        modelo,
        lambda text: resposta if text == "a" else {"campo1": "deferido"},
    )

    # A coluna do campo fora do dump volta NaN do checkpoint relido, e não None;
    # o que o teste separa é o texto vazio do ausente.
    def lidos(saida):
        return [None if pd.isna(v) else v for v in saida["campo1"]]

    assert chamadas == ["b"]
    assert lidos(retomada) == lidos(direta)
    assert lidos(direta)[0] == valor


class ComFabricaDoOutro(BaseModel):
    outro: str
    campo1: str = Field(default_factory=lambda dados: dados["outro"].upper())


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
@pytest.mark.parametrize("valor", ["", '""', "N/A"])
def test_texto_do_campo_com_fabrica_dos_dados_volta_como_foi_gravado(tmp_path, formato, valor):
    """O texto vazio e o texto com aspas voltam intactos, sem usar a fábrica."""
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path,
        formato,
        ComFabricaDoOutro,
        lambda text: (
            {"outro": "o", "campo1": valor} if text == "a" else {"outro": "x", "campo1": "y"}
        ),
    )

    assert chamadas == ["b"]
    assert list(retomada["campo1"]) == list(direta["campo1"]) == [valor, "y"]


@pytest.mark.parametrize("formato", ["csv", "xlsx"])
def test_texto_vazio_volta_sem_rodar_a_fabrica_dos_dados_que_levanta(tmp_path, formato):
    """Uma resposta vazia já gravada dispensa a fábrica que lê os outros campos."""

    def fabrica(dados):
        return dados["outro_inexistente"]

    class ComFabricaQueLevanta(BaseModel):
        outro: str
        campo1: str = Field(default_factory=fabrica)

    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path, formato, ComFabricaQueLevanta, lambda _: {"outro": "x", "campo1": ""}
    )

    assert chamadas == ["b"]
    assert list(retomada["campo1"]) == list(direta["campo1"]) == ["", ""]


@pytest.mark.parametrize("formato", ["csv", "xlsx"])
def test_checkpoint_sem_marca_de_aspas_mantem_o_texto_literal(tmp_path, formato):
    """Aspas gravadas sem escape são a resposta original, não o texto vazio."""
    valor = '""'
    _, saida, _ = _direta_e_retomada(
        tmp_path, formato, ComFabricaDoOutro, lambda _: {"outro": "x", "campo1": valor}
    )
    caminho = tmp_path / f"ckpt.{formato}"
    metadados = _read_checkpoint_signature(caminho)
    assert metadados is not None
    metadados.pop("quoted_factory_text")
    saida["_dataframeit_status"] = "processed"
    _save_checkpoint(saida, caminho, metadados)

    with patch("dataframeit.core.call_langchain") as llm:
        retomada = dataframeit(
            pd.DataFrame({"texto": ["a", "b"]}),
            questions=ComFabricaDoOutro,
            prompt="{texto}",
            batch_size=1,
            checkpoint_path=caminho,
        )

    llm.assert_not_called()
    assert list(retomada["campo1"]) == [valor, valor]


@pytest.mark.parametrize("formato", ["csv", "xlsx"])
@pytest.mark.parametrize("valor", ["", '""', "123", "N/A"])
def test_read_df_do_checkpoint_tira_as_aspas_do_campo_com_fabrica_dos_dados(
    tmp_path, formato, valor
):
    """O read_df do checkpoint, passado como entrada da retomada, devolve o texto gravado."""
    _, saida, _ = _direta_e_retomada(
        tmp_path, formato, ComFabricaDoOutro, lambda _: {"outro": "x", "campo1": valor}
    )
    caminho = tmp_path / f"ckpt.{formato}"

    lido = read_df(caminho, ComFabricaDoOutro)

    assert list(lido["campo1"]) == [valor, valor]
    with patch("dataframeit.core.call_langchain") as llm:
        retomada = dataframeit(
            lido,
            questions=ComFabricaDoOutro,
            prompt="{texto}",
            resume=True,
            batch_size=1,
            checkpoint_path=caminho,
        )

    llm.assert_not_called()
    assert list(retomada["campo1"]) == list(saida["campo1"]) == [valor, valor]


class CorDeTexto(str, Enum):  # noqa: UP042 (no StrEnum o f-string já dá o valor)
    NUM = "1"
    VAZIO = ""


class EnumComFabricaDoOutro(BaseModel):
    outro: str
    cor: CorDeTexto = Field(default_factory=lambda dados: CorDeTexto.NUM)


@pytest.mark.parametrize("formato", ["csv", "xlsx"])
@pytest.mark.parametrize("cor", list(CorDeTexto))
def test_enum_de_texto_com_fabrica_dos_dados_volta_pelo_valor(tmp_path, formato, cor):
    """O membro de um (str, Enum) vai ao checkpoint pelo valor, e não pelo nome."""
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path, formato, EnumComFabricaDoOutro, lambda _: {"outro": "x", "cor": cor}
    )

    assert chamadas == ["b"]
    assert list(retomada["cor"]) == list(direta["cor"]) == [cor, cor]
    assert list(read_df(tmp_path / f"ckpt.{formato}", EnumComFabricaDoOutro)["cor"]) == [
        cor.value,
        cor.value,
    ]


@pytest.mark.parametrize("formato", ["csv", "xlsx"])
def test_read_df_ignora_a_marca_de_assinatura_que_nao_descreve_o_arquivo(tmp_path, formato):
    """O arquivo regravado depois da assinatura guarda as aspas como parte do texto."""
    valor = '"N/A"'
    _direta_e_retomada(
        tmp_path, formato, ComFabricaDoOutro, lambda _: {"outro": "x", "campo1": valor}
    )
    caminho = tmp_path / f"ckpt.{formato}"
    lido = read_df(caminho, ComFabricaDoOutro)
    assert list(lido["campo1"]) == [valor, valor]

    if formato == "csv":
        lido.to_csv(caminho, index=False)
    else:
        lido.to_excel(caminho, index=False)

    assert list(read_df(caminho, ComFabricaDoOutro)["campo1"]) == [valor, valor]


@pytest.mark.parametrize("marca", [None, "campo1", 5])
def test_read_df_ignora_marca_de_assinatura_que_nao_e_lista(tmp_path, marca):
    """A marca corrompida não derruba o read_df, e as aspas ficam no texto."""
    _direta_e_retomada(tmp_path, "csv", ComFabricaDoOutro, lambda _: {"outro": "x", "campo1": ""})
    caminho = tmp_path / "ckpt.csv"
    metadados = _read_checkpoint_signature(caminho)
    assert metadados is not None
    metadados["quoted_factory_text"] = marca
    _signature_path(caminho).write_text(json.dumps(metadados))

    assert list(read_df(caminho, ComFabricaDoOutro)["campo1"]) == ['""', '""']


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
@pytest.mark.parametrize("erro", [KeyError, RuntimeError, ValueError])
def test_fabrica_que_levanta_nao_derruba_a_retomada(tmp_path, formato, erro):
    """A fábrica que falha fora da execução não impede a retomada do campo respondido.

    A fábrica que lê o ambiente, como os.environ["VARIAVEL"], levanta quando a
    variável falta, e a execução não a chama, porque o LLM respondeu o campo. A
    retomada do CSV e do XLSX consulta o default do campo para decidir se a
    célula vazia volta como texto vazio, e a falha da fábrica não pode sair dali.
    """

    def fabrica():
        raise erro

    class ComFabricaQueLevanta(BaseModel):
        campo1: str = Field(default_factory=fabrica)

    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path, formato, ComFabricaQueLevanta, lambda text: {"campo1": "abc"}
    )

    assert chamadas == ["b"]
    assert list(retomada["campo1"]) == list(direta["campo1"]) == ["abc", "abc"]


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
@pytest.mark.parametrize("erro", [KeyError, RuntimeError, ValueError])
def test_texto_vazio_do_campo_com_fabrica_que_levanta_volta_vazio(tmp_path, formato, erro):
    """O texto vazio do campo cuja fábrica levanta volta vazio, sem chamar a fábrica.

    A execução não chama a fábrica, porque o LLM respondeu o campo com "". No
    CSV e no XLSX, a célula vazia desse campo volta como texto vazio: se ela
    contasse como ausente, a validação da linha chamaria a fábrica, que
    levantaria na retomada.
    """

    def fabrica():
        raise erro

    class ComFabricaQueLevanta(BaseModel):
        campo1: str = Field(default_factory=fabrica)

    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path, formato, ComFabricaQueLevanta, lambda text: {"campo1": ""}
    )

    assert chamadas == ["b"]
    assert list(retomada["campo1"]) == list(direta["campo1"]) == ["", ""]


class VazioViraNone(BaseModel):
    campo1: str

    @field_validator("campo1")
    @classmethod
    def vazio_vira_none(cls, valor):
        return valor or None


def test_none_do_campo_textual_volta_none_do_checkpoint_parquet(tmp_path):
    """O parquet grava o texto vazio e o None à parte, e o None não volta como texto vazio."""
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path,
        "parquet",
        ComFabricaNone,
        lambda text: {} if text == "a" else {"campo1": "deferido"},
    )

    assert chamadas == ["b"]
    assert list(retomada["campo1"]) == list(direta["campo1"]) == [None, "deferido"]


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
def test_none_do_validador_em_campo_textual_continua_acusado(tmp_path, formato):
    """O None que o validador põe no campo str é um valor que o tipo do campo recusa.

    A retomada o acusa, como acusa qualquer valor que o modelo não valida, e
    não o troca pelo texto vazio. No CSV e no XLSX, a célula vazia não é o texto
    vazio, porque o validador não o devolve como ele é.
    """
    with pytest.raises(ValueError, match="campos incompatíveis"):
        _direta_e_retomada(
            tmp_path,
            formato,
            VazioViraNone,
            lambda text: {"campo1": "" if text == "a" else "deferido"},
        )


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
def test_fabrica_que_levanta_com_none_do_validador_acusa_o_campo(tmp_path, formato):
    """A retomada orienta a reprocessar o campo e a linha pode ser recuperada."""
    if formato == "xlsx":
        pytest.importorskip("openpyxl")
    if formato == "parquet":
        pytest.importorskip("pyarrow")

    def fabrica():
        raise KeyError

    class ComFabricaQueLevanta(VazioViraNone):
        campo1: str = Field(default_factory=fabrica)
        outro: str

    ckpt = tmp_path / f"ckpt.{formato}"
    df = pd.DataFrame({"texto": ["a", "b"]})

    def dump(text):
        return ComFabricaQueLevanta(
            campo1="" if text == "a" else text, outro="preservado"
        ).model_dump()

    with pytest.warns(UserWarning, match="interrompida"):
        _roda(
            df,
            _uma_linha_por_execucao(dump),
            modelo=ComFabricaQueLevanta,
            batch_size=1,
            checkpoint_path=ckpt,
        )

    def llm(text, *_args, **_kwargs):
        return {"data": {"campo1": text, "outro": "novo"}, "usage": None}

    with pytest.raises(ValueError, match=r"campos incompatíveis \['campo1'\]"):
        _roda(df, llm, modelo=ComFabricaQueLevanta, batch_size=1, checkpoint_path=ckpt)

    saida = _roda(
        df,
        llm,
        modelo=ComFabricaQueLevanta,
        batch_size=1,
        checkpoint_path=ckpt,
        reprocess_columns=["campo1"],
    )
    assert list(saida["campo1"]) == ["a", "b"]
    assert list(saida["outro"]) == ["preservado", "novo"]


def test_retomada_identifica_fabrica_dos_dados_que_falha_na_validacao_sem_strict():
    """A fábrica recebe o inteiro validado antes dela e sua exceção acusa o campo."""
    dados_recebidos = []

    def fabrica(dados):
        dados_recebidos.append(dados.copy())
        raise RuntimeError

    class ModeloEstrito(BaseModel):
        model_config = ConfigDict(strict=True)
        outro: int
        campo1: str = Field(default_factory=fabrica)

    df = pd.DataFrame({"outro": [1.0], "campo1": [None], "status": ["processed"]})
    incompativeis, _ = _validate_processed_rows(df, "status", ModeloEstrito, set())

    assert incompativeis == ["campo1"]
    assert dados_recebidos == [{"outro": 1}]
    assert type(dados_recebidos[0]["outro"]) is int


class NaViraNone(BaseModel):
    campo1: str

    @field_validator("campo1")
    @classmethod
    def na_vira_none(cls, valor):
        return None if valor == "N/A" else valor


def test_none_do_validador_de_outra_resposta_acusado_no_parquet(tmp_path):
    """O parquet guarda o None que o validador deu ao "N/A", e o tipo str o recusa.

    A célula nula do parquet é o None gravado, e a retomada não a troca pelo
    texto vazio, que o validador deixaria passar.
    """
    with pytest.raises(ValueError, match="campos incompatíveis"):
        _direta_e_retomada(
            tmp_path,
            "parquet",
            NaViraNone,
            lambda text: {"campo1": "N/A" if text == "a" else "deferido"},
        )


class VazioViraTexto(BaseModel):
    campo1: str

    @field_validator("campo1")
    @classmethod
    def troca(cls, valor):
        return None if valor == "N/A" else (valor or "vazio")


def test_texto_vazio_restaurado_que_o_validador_troca_por_texto_e_acusado(tmp_path):
    """O "" restaurado que a validação devolve como outro texto não é o que a execução gravou.

    A execução gravou o None do "N/A". O "" restaurado vira "vazio" no
    validador, e a célula vazia não pode ter sido esse "", que a execução
    teria gravado como "vazio".
    """
    with pytest.raises(ValueError, match="campos incompatíveis"):
        _direta_e_retomada(
            tmp_path,
            "csv",
            VazioViraTexto,
            lambda text: {"campo1": "N/A" if text == "a" else "deferido"},
        )


class Autoria(TypedDict):
    autor: str
    ano: int


class Ponto(NamedTuple):
    x: int
    rotulo: str


class ComSequencia(BaseModel):
    itens: Sequence[str]


class ComConjunto(BaseModel):
    itens: set[str]


class ComConjuntoAbstrato(BaseModel):
    itens: AbstractSet[str]


class ComTypedDict(BaseModel):
    itens: Autoria


class ComMapping(BaseModel):
    itens: Mapping[str, int]


class ComNamedTuple(BaseModel):
    itens: Ponto


class ComConjuntoNoDict(BaseModel):
    itens: dict[str, set[str]]


class ComDeque(BaseModel):
    itens: deque[str]


class ComDequeDoTyping(BaseModel):
    itens: Deque[str]  # noqa: UP006 (o apelido do typing é caso testado)


class ComDequeNoDict(BaseModel):
    itens: dict[str, deque[str]]


class ComCounter(BaseModel):
    itens: Counter[str]


class ComOrderedDict(BaseModel):
    itens: OrderedDict[str, int]


class ComDefaultdict(BaseModel):
    itens: defaultdict[str, int]


_COLECOES = {
    ComSequencia: lambda text: [text, "z"],
    ComConjunto: lambda text: {text, "z"},
    ComConjuntoAbstrato: lambda text: {text, "z"},
    ComTypedDict: lambda text: {"autor": text, "ano": 2024},
    ComMapping: lambda text: {text: 1},
    ComNamedTuple: lambda text: (1, text),
    ComConjuntoNoDict: lambda text: {"partes": {text, "z"}},
    ComDeque: lambda text: [text, "z"],
    ComDequeDoTyping: lambda text: [text, "z"],
    ComDequeNoDict: lambda text: {"partes": [text, "z"]},
    ComCounter: lambda text: {text: 2, "z": 1},
    ComOrderedDict: lambda text: {text: 2, "z": 1},
    ComDefaultdict: lambda text: {text: 2, "z": 1},
}


def _com_tipos(valor):
    """O valor com o tipo de cada parte, que a igualdade do Python não separa: 1 == 1.0."""
    if isinstance(valor, (set, frozenset)):
        return type(valor).__name__, sorted(map(_com_tipos, valor), key=repr)
    if isinstance(valor, dict):
        return type(valor).__name__, [(_com_tipos(k), _com_tipos(v)) for k, v in valor.items()]
    if isinstance(valor, (list, tuple, deque)):
        return type(valor).__name__, [_com_tipos(v) for v in valor]
    return type(valor).__name__, valor


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
@pytest.mark.parametrize("modelo", list(_COLECOES), ids=lambda modelo: modelo.__name__)
def test_colecao_volta_do_checkpoint_com_o_valor_e_o_tipo_gravados(tmp_path, formato, modelo):
    """Sequence, conjunto, deque, TypedDict, Mapping, NamedTuple e as subclasses de dict são estruturas do checkpoint.

    O checkpoint as grava em JSON, e a retomada as devolve ao tipo do campo,
    inclusive nas partes: o parquet gravaria o dict como struct e relê o int dele
    como float.
    """
    resposta = _COLECOES[modelo]
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path, formato, modelo, lambda text: {"itens": resposta(text)}
    )

    assert chamadas == ["b"]
    assert [_com_tipos(v) for v in retomada["itens"]] == [_com_tipos(v) for v in direta["itens"]]


class OpcionalComPadrao(BaseModel):
    obs: str | None = "x"


class OpcionalComFabrica(BaseModel):
    obs: str | None = Field(default_factory=lambda: "x")


class InteiroOpcionalComPadrao(BaseModel):
    obs: Optional[int] = 5


class QualquerComPadrao(BaseModel):
    obs: Any = "x"


def _fabrica_que_levanta():
    raise KeyError


class OpcionalComFabricaQueLevanta(BaseModel):
    obs: str | None = Field(default_factory=_fabrica_que_levanta)


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
@pytest.mark.parametrize(
    ("modelo", "valor"),
    [
        (OpcionalComPadrao, "y"),
        (OpcionalComFabrica, "y"),
        (InteiroOpcionalComPadrao, 7),
        (QualquerComPadrao, "y"),
        (OpcionalComFabricaQueLevanta, "y"),
    ],
    ids=["str-com-padrao", "str-com-fabrica", "optional-int", "any", "fabrica-que-levanta"],
)
def test_none_respondido_no_campo_que_admite_none_volta_none(tmp_path, formato, modelo, valor):
    """O None que a execução gravou volta None, e não o default do campo.

    A execução grava o model_dump da resposta, e nele o campo traz o None
    respondido, não o default. A retomada não chama a fábrica do campo, que
    a execução também não chamou.
    """
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path,
        formato,
        modelo,
        lambda text: {"obs": None} if text == "a" else {"obs": valor},
    )

    assert chamadas == ["b"]
    assert list(retomada["obs"]) == list(direta["obs"]) == [None, valor]


@pytest.mark.parametrize(("formato", "valor"), [("csv", None), ("xlsx", None), ("parquet", "")])
def test_texto_vazio_do_campo_opcional_com_padrao_nunca_volta_o_padrao(tmp_path, formato, valor):
    """O CSV e o XLSX gravam "" e None na mesma célula vazia, e o campo admite os dois.

    A célula vazia do campo que admite None volta None, e o parquet, que guarda
    o texto vazio à parte, o devolve como foi gravado. O default nunca é o que
    a célula vazia guarda: a execução o gravaria como texto.
    """
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path, formato, OpcionalComPadrao, lambda text: {"obs": ""}
    )

    assert chamadas == ["b"]
    assert list(direta["obs"]) == ["", ""]
    assert list(retomada["obs"]) == [valor, ""]


class InteiroEOpcionalComPadrao(BaseModel):
    n: int
    obs: str | None = "x"


def test_none_do_campo_opcional_fica_na_linha_recusada_por_outro_campo():
    """Com o campo recusado em reprocess_columns, a linha fica, e o None não vira o default."""
    df = pd.DataFrame(
        {"n": ["abc"], "obs": [None], "_dataframeit_status": ["processed"]}, dtype=object
    )

    incompativeis, valores = _validate_processed_rows(
        df, "_dataframeit_status", InteiroEOpcionalComPadrao, set()
    )

    assert incompativeis == ["n"]
    assert valores == {(0, "obs"): None}


class InteiroEPulado(BaseModel):
    n: int
    tipo: str
    detalhe: str = Field(
        default="x", json_schema_extra={"condition": {"field": "tipo", "equals": "pf"}}
    )


def test_campo_pulado_pela_condicao_fica_none_na_linha_recusada_por_outro_campo():
    """A condição falsa deixou o campo None, e a linha mantida não o troca pelo default."""
    df = pd.DataFrame(
        {"n": ["abc"], "tipo": ["pj"], "detalhe": [None], "_dataframeit_status": ["processed"]},
        dtype=object,
    )

    incompativeis, valores = _validate_processed_rows(
        df, "_dataframeit_status", InteiroEPulado, set()
    )

    assert incompativeis == ["n"]
    assert valores == {(0, "detalhe"): None}


@pytest.mark.parametrize("n", [1, "abc"], ids=["linha-valida", "linha-recusada"])
def test_campo_opcional_sem_coluna_recebe_o_padrao(n):
    """Sem a coluna, a linha não tem resposta do campo, e ele recebe o default."""
    df = pd.DataFrame({"n": [n], "_dataframeit_status": ["processed"]}, dtype=object)

    _, valores = _validate_processed_rows(
        df, "_dataframeit_status", InteiroEOpcionalComPadrao, set()
    )

    assert valores[(0, "obs")] == "x"


class ExcluidoComPadrao(BaseModel):
    outro: str
    obs: str = Field(default="padrão", exclude=True)


class ExcluidoObrigatorio(BaseModel):
    outro: str
    obs: str = Field(exclude=True)


@pytest.mark.parametrize("entrada", ["pandas", "polars"])
@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
@pytest.mark.parametrize(
    "modelo", [ExcluidoComPadrao, ExcluidoObrigatorio], ids=["padrao", "obrigatorio"]
)
def test_campo_excluido_do_dump_volta_none_como_na_execucao(tmp_path, entrada, formato, modelo):
    """A execução não grava o campo com exclude=True, e a coluna dele fica None.

    A retomada não confere esse campo: não há resposta paga a comparar, e o
    obrigatório não faz a linha ser recusada.
    """
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path,
        formato,
        modelo,
        lambda text: {"outro": text, "obs": "resposta"},
        entrada=entrada,
    )

    assert chamadas == ["b"]
    assert list(retomada["outro"]) == list(direta["outro"]) == ["a", "b"]
    assert list(retomada["obs"]) == list(direta["obs"]) == [None, None]
    assert retomada["obs"].dtype == direta["obs"].dtype


class ExcluidoComPadraoLidoNoValidador(BaseModel):
    outro: str
    obs: str = Field(default="padrão", exclude=True)

    @model_validator(mode="after")
    def le_o_excluido(self):
        if not self.obs.startswith("p"):
            msg = "obs sem o padrão"
            raise ValueError(msg)
        return self


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
def test_validador_do_modelo_ve_o_padrao_do_campo_excluido_na_retomada(tmp_path, formato):
    """O campo excluído com default chega ao validador do modelo com o default, como na execução."""
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path, formato, ExcluidoComPadraoLidoNoValidador, lambda text: {"outro": text}
    )

    assert chamadas == ["b"]
    assert list(retomada["outro"]) == list(direta["outro"]) == ["a", "b"]
    assert list(retomada["obs"]) == list(direta["obs"]) == [None, None]


class ExcluidoObrigatorioComValidadorESerializador(BaseModel):
    model_config = ConfigDict(validate_default=True)
    outro: str
    obs: str = Field(exclude=True)

    @field_validator("obs")
    @classmethod
    def nao_vazio(cls, valor):
        if not valor:
            msg = "obs vazio"
            raise ValueError(msg)
        return valor

    @field_serializer("obs")
    def maiusculo(self, valor):
        return valor.upper()


class ExcluidoObrigatorioSemValidarDefault(ExcluidoObrigatorioComValidadorESerializador):
    model_config = ConfigDict(validate_default=False)


@pytest.mark.parametrize(
    "modelo",
    [ExcluidoObrigatorioComValidadorESerializador, ExcluidoObrigatorioSemValidarDefault],
    ids=["valida-default", "sem-validar-default"],
)
def test_obrigatorio_excluido_nao_passa_pelo_validador_nem_pelo_serializador(modelo):
    """O None no lugar do obrigatório excluído não é validado nem serializado, como na execução."""
    df = pd.DataFrame(
        {"outro": ["a"], "obs": [None], "_dataframeit_status": ["processed"]}, dtype=object
    )

    incompativeis, _ = _validate_processed_rows(df, "_dataframeit_status", modelo, set())

    assert incompativeis == []


class OpcionalComValidadorDeTexto(BaseModel):
    obs: str | None = None

    @field_validator("obs")
    @classmethod
    def sem_espacos(cls, valor):
        return valor.strip()


class OpcionalQueRecusaNone(BaseModel):
    obs: str | None = None

    @field_validator("obs")
    @classmethod
    def recusa_none(cls, valor):
        if valor is None:
            msg = "None recusado"
            raise ValueError(msg)
        return valor


@pytest.mark.parametrize("formato", ["csv", "xlsx"])
@pytest.mark.parametrize(
    "modelo",
    [OpcionalComValidadorDeTexto, OpcionalQueRecusaNone],
    ids=["validador-de-texto", "recusa-none"],
)
def test_celula_vazia_do_campo_opcional_com_padrao_none_nao_passa_pelo_validador(
    tmp_path, formato, modelo
):
    """Com o default None, a célula vazia recebe o default sem passar pelos validadores do campo."""
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path, formato, modelo, lambda text: {"obs": ""}
    )

    assert chamadas == ["b"]
    assert list(direta["obs"]) == ["", ""]
    assert list(retomada["obs"]) == [None, ""]


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
def test_none_do_campo_opcional_com_padrao_volta_none_tambem_na_saida_polars(tmp_path, formato):
    """A saída polars sai da mesma coluna pandas, e o None também não vira o default nela."""
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path,
        formato,
        OpcionalComPadrao,
        lambda text: {"obs": None} if text == "a" else {"obs": "y"},
        entrada="polars",
    )

    assert chamadas == ["b"]
    assert list(retomada["obs"]) == list(direta["obs"]) == [None, "y"]
    assert retomada["obs"].dtype == direta["obs"].dtype


def test_campo_excluido_do_dump_nao_e_conferido_na_retomada():
    """O valor que a entrada trouxe no campo com exclude=True fica como veio.

    A execução não grava esse campo, e a célula dele não é resposta paga: o
    valor que o tipo do campo recusaria não faz a linha ser recusada.
    """

    class ExcluidoEstrito(BaseModel):
        model_config = ConfigDict(strict=True)
        n: int
        oculto: int = Field(exclude=True)

    df = pd.DataFrame(
        {"n": [1, 2], "oculto": ["3", None], "_dataframeit_status": ["processed"] * 2},
        dtype=object,
    )

    incompativeis, valores = _validate_processed_rows(
        df, "_dataframeit_status", ExcluidoEstrito, set()
    )

    assert incompativeis == []
    assert all(campo != "oculto" for _, campo in valores)


class OcultoPorCondicaoObrigatorio(BaseModel):
    outro: str
    obs: str = Field(exclude_if=lambda valor: valor == "segredo")


class OcultoPorCondicaoComPadrao(BaseModel):
    outro: str
    obs: str = Field(default="padrão", exclude_if=lambda valor: valor == "segredo")


class SerializadorQueTiraOCampo(BaseModel):
    outro: str
    obs: str

    @model_serializer(mode="wrap")
    def sem_obs(self, handler):
        dados = handler(self)
        del dados["obs"]
        return dados


class SerializadorQueMontaODump(BaseModel):
    outro: str
    obs: str = "padrão"

    @model_serializer
    def so_outro(self):
        return {"outro": self.outro}


@pytest.mark.parametrize("entrada", ["pandas", "polars"])
@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
@pytest.mark.parametrize(
    "modelo",
    [
        OcultoPorCondicaoObrigatorio,
        OcultoPorCondicaoComPadrao,
        SerializadorQueTiraOCampo,
        SerializadorQueMontaODump,
    ],
    ids=["exclude_if", "exclude_if-com-padrao", "serializador-wrap", "serializador-plain"],
)
def test_campo_que_o_dump_deixa_de_fora_volta_none_como_na_execucao(
    tmp_path, entrada, formato, modelo
):
    """A execução não grava o campo que o dump deixou de fora, e a célula dele fica None.

    A célula vazia desse campo não é recusada nem recebe o default ou o texto
    vazio na retomada, e a da linha pendente não volta NaN do CSV e do XLSX.
    """
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path,
        formato,
        modelo,
        lambda text: {"outro": text, "obs": "segredo"},
        entrada=entrada,
    )

    assert chamadas == ["b"]
    assert list(retomada["outro"]) == list(direta["outro"]) == ["a", "b"]
    assert list(retomada["obs"]) == list(direta["obs"]) == [None, None]
    assert retomada["obs"].dtype == direta["obs"].dtype


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
def test_campo_com_exclude_if_gravado_volta_como_foi_gravado(tmp_path, formato):
    """Na linha em que o dump traz o campo com exclude_if, o valor gravado volta e é conferido."""
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path,
        formato,
        OcultoPorCondicaoObrigatorio,
        lambda text: {"outro": text, "obs": "visível" if text == "a" else "segredo"},
    )

    assert chamadas == ["b"]
    assert list(retomada["obs"]) == list(direta["obs"]) == ["visível", None]


def test_valor_recusado_no_campo_com_exclude_if_continua_acusado():
    """Só a célula vazia sai da validação; o valor que o tipo do campo recusa é acusado."""

    class OcultoEstrito(BaseModel):
        model_config = ConfigDict(strict=True)
        n: int
        oculto: int = Field(exclude_if=lambda valor: valor == 3)

    df = pd.DataFrame(
        {"n": [1, 2], "oculto": [None, "x"], "_dataframeit_status": ["processed"] * 2},
        dtype=object,
    )

    incompativeis, valores = _validate_processed_rows(
        df, "_dataframeit_status", OcultoEstrito, set()
    )

    assert incompativeis == ["oculto"]
    assert valores[(0, "oculto")] is None


def test_coluna_ausente_do_campo_com_exclude_if_obrigatorio_continua_acusada():
    """Sem a coluna na entrada e no checkpoint, não há célula que a execução deixou None."""

    class NovoCampoOculto(BaseModel):
        n: int
        nova: int = Field(exclude_if=lambda valor: valor == 3)

    df = pd.DataFrame({"n": [1], "_dataframeit_status": ["processed"]}, dtype=object)

    incompativeis, valores = _validate_processed_rows(
        df, "_dataframeit_status", NovoCampoOculto, set()
    )

    assert incompativeis == ["nova"]
    assert valores == {}


class SerializadorQueCaiComNone(BaseModel):
    outro: str
    obs: str

    @model_serializer(mode="wrap")
    def sem_traco(self, handler):
        dados = handler(self)
        if self.obs == "-":
            del dados["obs"]
        else:
            dados["obs"] = self.obs.strip()
        return dados


class SerializadorQueSoAcrescenta(BaseModel):
    outro: str
    obs: str

    @model_serializer(mode="wrap")
    def com_extra(self, handler):
        return {**handler(self), "extra": 1}


class PosInitQueCaiComNone(BaseModel):
    outro: str
    obs: str

    @override
    def model_post_init(self, context):
        self.outro.strip()

    @model_serializer(mode="wrap")
    def sem_obs(self, handler):
        dados = handler(self)
        del dados["obs"]
        return dados


@pytest.mark.parametrize(
    "modelo",
    [SerializadorQueCaiComNone, SerializadorQueSoAcrescenta, PosInitQueCaiComNone],
    ids=["cai-com-none", "so-acrescenta", "post-init-cai-com-none"],
)
def test_serializador_que_nao_tira_o_campo_com_none_mantem_a_conferencia(modelo):
    """Só o campo que o @model_serializer tira com None em tudo fica fora da conferência.

    O serializador ou o model_post_init que cai com None não tira nenhum, e
    a célula vazia do campo obrigatório continua acusada.
    """
    df = pd.DataFrame(
        {"outro": ["a"], "obs": [None], "_dataframeit_status": ["processed"]}, dtype=object
    )

    incompativeis, _ = _validate_processed_rows(df, "_dataframeit_status", modelo, set())

    assert incompativeis == ["obs"]


@pytest.mark.parametrize("formato", ["csv", "xlsx"])
def test_texto_vazio_volta_no_modelo_com_serializador_que_nao_tira_campos(tmp_path, formato):
    """O @model_serializer que não tira o campo do dump não muda a volta do texto vazio."""
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path, formato, SerializadorQueSoAcrescenta, lambda text: {"outro": text, "obs": ""}
    )

    assert chamadas == ["b"]
    assert list(retomada["obs"]) == list(direta["obs"]) == ["", ""]


_T = TypeVar("_T")


class GenericoSemParametro(BaseModel, Generic[_T]):
    # Sem parâmetro, o pydantic valida o _T como Any, e o default em texto vale.
    obs: _T = "x"  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
def test_none_do_campo_typevar_com_padrao_volta_none(tmp_path, formato):
    """O TypeVar não ligado é validado como Any, que admite None, e o None gravado não vira o default."""
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path,
        formato,
        GenericoSemParametro,
        lambda text: {"obs": None} if text == "a" else {"obs": "y"},
    )

    assert chamadas == ["b"]
    assert list(retomada["obs"]) == list(direta["obs"]) == [None, "y"]


class ComAliasNoDump(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)
    outro: str
    obs: str = Field(alias="Observação")


class SubmodeloQueSerializaPeloAlias(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)
    valor: int = Field(alias="Valor")
    so_no_dump: int = Field(default=0, serialization_alias="SoNoDump")


class SubmodeloComAlias(BaseModel):
    nota: int = Field(alias="Nota")


class ComAliasDeSerializacao(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True, alias_generator=to_camel)
    outro_campo: str
    obs: Optional[str] = Field(default=None, serialization_alias="Obs")
    sub: SubmodeloQueSerializaPeloAlias
    itens: list[SubmodeloComAlias]


@pytest.mark.parametrize("entrada", ["pandas", "polars"])
@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
def test_campo_que_o_dump_traz_pelo_alias_e_gravado_e_retomado(tmp_path, entrada, formato):
    """Com serialize_by_alias, a coluna do campo recebe o valor que o dump traz pelo alias."""
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path,
        formato,
        ComAliasNoDump,
        lambda text: {"outro": text, "Observação": f"obs {text}"},
        entrada=entrada,
    )

    assert chamadas == ["b"]
    assert list(retomada["obs"]) == list(direta["obs"]) == ["obs a", "obs b"]
    assert "Observação" not in direta.columns


@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
def test_submodelo_com_alias_e_gravado_pelo_nome_e_retomado(tmp_path, formato):
    """O submodelo sai pelo nome dos campos, como o modelo, e a retomada o aceita."""
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path,
        formato,
        ComAliasDeSerializacao,
        lambda text: {
            "outroCampo": text,
            "obs": None,
            "sub": {"Valor": 1, "so_no_dump": 2},
            "itens": [{"Nota": 3}],
        },
    )

    assert chamadas == ["b"]
    assert list(retomada["outro_campo"]) == list(direta["outro_campo"]) == ["a", "b"]
    assert list(retomada["obs"]) == list(direta["obs"]) == [None, None]
    assert list(retomada["sub"]) == list(direta["sub"]) == [{"valor": 1, "so_no_dump": 2}] * 2
    assert list(retomada["itens"]) == list(direta["itens"]) == [[{"nota": 3}]] * 2


class AliasComONomeDeOutroCampo(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)
    a: str = Field(serialization_alias="b")
    b: str = Field(serialization_alias="c")


@pytest.mark.parametrize("formato", ["csv", "parquet"])
def test_alias_com_o_nome_de_outro_campo_nao_troca_as_colunas(tmp_path, formato):
    """Cada coluna recebe o valor do próprio campo, mesmo com o alias igual ao nome de outro."""
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path,
        formato,
        AliasComONomeDeOutroCampo,
        lambda text: {"a": f"a{text}", "b": f"b{text}"},
    )

    assert chamadas == ["b"]
    assert list(retomada["a"]) == list(direta["a"]) == ["aa", "ab"]
    assert list(retomada["b"]) == list(direta["b"]) == ["ba", "bb"]


class AliasDeValidacaoComONomeDeOutroCampo(BaseModel):
    a: int = Field(validation_alias="b")
    b: str = Field(validation_alias="c")


@pytest.mark.parametrize("formato", ["csv", "parquet"])
def test_alias_de_validacao_com_o_nome_de_outro_campo_nao_le_o_valor_dele(tmp_path, formato):
    """A linha relida se valida pelo nome: o `a` não lê o texto do campo `b`."""
    direta, retomada, chamadas = _direta_e_retomada(
        tmp_path,
        formato,
        AliasDeValidacaoComONomeDeOutroCampo,
        lambda text: {"b": 1, "c": f"b{text}"},
    )

    assert chamadas == ["b"]
    assert list(retomada["a"]) == list(direta["a"]) == [1, 1]
    assert list(retomada["b"]) == list(direta["b"]) == ["ba", "bb"]


def test_submodelo_gravado_pelo_alias_e_acusado_na_retomada():
    """O checkpoint traz o submodelo pelo nome dos campos; o dict pelo alias pede reprocessamento."""

    class ComSubmodelo(BaseModel):
        sub: SubmodeloComAlias

    df = pd.DataFrame(
        {"sub": [{"nota": 3}, {"Nota": 3}], "_dataframeit_status": ["processed"] * 2},
        dtype=object,
    )

    incompativeis, _ = _validate_processed_rows(df, "_dataframeit_status", ComSubmodelo, {"sub"})

    assert incompativeis == ["sub"]


class SerializadorQueTiraOCampoPeloAlias(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)
    outro: str = Field(alias="Outro")
    obs: str = Field(alias="Obs")

    @model_serializer(mode="wrap")
    def sem_obs(self, handler):
        dados = handler(self)
        del dados["obs"]
        return dados


def test_serializador_com_serialize_by_alias_recebe_o_dump_pelo_nome_dos_campos():
    """A sonda faz o dump pelo nome dos campos, como a execução, e acha o campo tirado."""
    assert _dropped_by_model_serializer(SerializadorQueTiraOCampoPeloAlias, frozenset()) == {"obs"}


class ComTextoOpcional(BaseModel):
    obs: Optional[str] = None


@pytest.mark.parametrize("na_entrada", [True, False], ids=["coluna-na-entrada", "sem-coluna"])
@pytest.mark.parametrize("formato", ["csv", "xlsx", "parquet"])
def test_linha_pendente_com_erro_volta_none_na_retomada(tmp_path, formato, na_entrada):
    """A linha que a retomada não conclui fica com o None da entrada ou da criação da coluna.

    Com o pandas 3, a coluna de texto montada do checkpoint seria inferida
    como `str`, que troca o None da linha com erro por NaN; o CSV e o XLSX
    devolvem a célula da linha pendente como NaN.
    """
    if formato == "xlsx":
        pytest.importorskip("openpyxl")
    if formato == "parquet":
        pytest.importorskip("pyarrow")
    ckpt = tmp_path / f"ckpt.{formato}"
    df = pd.DataFrame({"texto": ["a", "b", "c"]})
    if na_entrada:
        df["obs"] = pd.Series(["e1", "e2", None], dtype=object)

    def dump(text):
        return {"obs": f"r{text}"}

    def responde(text, *args, **kwargs):
        if text == "c":
            msg = "falha da linha c"
            raise ValueError(msg)
        return {"data": dump(text), "usage": None}

    opcoes = {"modelo": ComTextoOpcional, "reprocess_columns": ["obs"], "max_retries": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        direta = _roda(df, responde, **opcoes)
        _roda(df, _uma_linha_por_execucao(dump), batch_size=1, checkpoint_path=ckpt, **opcoes)
        retomada = _roda(df, responde, batch_size=1, checkpoint_path=ckpt, **opcoes)

    assert list(retomada["_dataframeit_status"]) == ["processed", "processed", "error"]
    assert list(retomada["obs"]) == list(direta["obs"]) == ["ra", "rb", None]


@pytest.mark.parametrize("como", [str, Path, CaminhoProprio])
def test_checkpoint_path_aceita_caminho_como_path(tmp_path, como):
    """A assinatura fica ao lado do checkpoint, e a retomada a encontra."""
    ckpt = tmp_path / "ckpt.csv"
    df = pd.DataFrame({"texto": ["a", "b", "c"]})
    with pytest.raises(SystemExit):
        _roda(df, _llm(1, SystemExit())[1], batch_size=1, checkpoint_path=como(ckpt))

    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt.csv", "ckpt.csv.dataframeit.json"]
    chamadas, llm = _llm(100, SystemExit(), prefixo="novo")
    saida = _roda(df, llm, batch_size=1, checkpoint_path=como(ckpt))

    assert len(chamadas) == 2
    assert saida["campo1"].tolist() == ["v1", "novo1", "novo2"]
