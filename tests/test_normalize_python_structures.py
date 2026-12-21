"""Testes para normalização de estruturas Python (listas, dicionários, tuplas).

Estes testes verificam que estruturas Python são preservadas corretamente
mesmo após serialização/deserialização (ex: salvar/carregar de Excel/CSV).
"""

import importlib.util
import json
import tempfile
import types
from collections import ChainMap, Counter, OrderedDict, UserDict, UserString, defaultdict, deque
from collections.abc import Mapping, MutableMapping, MutableSequence, MutableSet, Sequence
from collections.abc import Set as AbstractSet
from enum import StrEnum
from pathlib import Path
from typing import (  # noqa: UP035 (os apelidos do typing são casos testados)
    Annotated,
    DefaultDict,
    Deque,
    Literal,
    NamedTuple,
    Optional,
)

import pandas as pd
import pytest
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from dataframeit import utils as utils_module
from dataframeit.utils import (
    _json_default,
    _normalize_all_json_columns,
    get_complex_fields,
    is_complex_type,
    normalize_complex_columns,
    normalize_value,
    read_df,
)

# Verificar se openpyxl está instalado
HAS_OPENPYXL = importlib.util.find_spec("openpyxl") is not None


# =============================================================================
# MODELOS PYDANTIC PARA TESTES
# =============================================================================


class SimpleModel(BaseModel):
    """Modelo simples sem campos complexos."""

    nome: str
    idade: int


class ModelWithList(BaseModel):
    """Modelo com campo de lista."""

    itens: list[str]
    quantidade: int


class ModelWithDict(BaseModel):
    """Modelo com campo de dicionário."""

    dados: dict[str, int]
    nome: str


class ModelWithTuple(BaseModel):
    """Modelo com campo de tupla."""

    coordenadas: tuple[float, float]
    label: str


class ModelWithOptionalList(BaseModel):
    """Modelo com campo de lista opcional."""

    tags: list[str] | None = None
    nome: str


class ComplexModel(BaseModel):
    """Modelo complexo com múltiplos tipos."""

    condicoes_de_saude: list[str] | None = None
    tratamentos: list[dict] | None = None  # ty: ignore[missing-type-argument]
    danos_morais: tuple[Literal["sim", "nao"], float] | None = None
    nome: str
    status: Literal["ativo", "inativo"] = "ativo"


# =============================================================================
# TESTES PARA is_complex_type
# =============================================================================


def test_is_complex_type_annotated_dentro_de_optional():
    """O Pydantic tira o Annotated só do nível de cima da anotação."""
    assert is_complex_type(Annotated[list[str], Field(min_length=1)] | None) is True
    assert is_complex_type(Optional[Annotated[dict, Field(description="x")]]) is True  # ty: ignore[missing-type-argument]
    assert is_complex_type(Annotated[str, Field(min_length=1)] | None) is False


class Autoria(TypedDict):
    autor: str
    ano: int


class Ponto(NamedTuple):
    x: int
    y: int


@pytest.mark.parametrize(
    "anotacao",
    [
        pytest.param(list, id="list"),
        pytest.param(list[str], id="list_str"),
        pytest.param(list[int], id="list_int"),
        pytest.param(list[str] | None, id="list_ou_none"),
        pytest.param(dict, id="dict"),
        pytest.param(dict[str, int], id="dict_str_int"),
        pytest.param(dict[str, int] | None, id="dict_ou_none"),
        pytest.param(tuple, id="tuple"),
        pytest.param(tuple[int, str], id="tuple_int_str"),
        Sequence[str],
        MutableSequence[str],
        set[str],
        frozenset[str],
        AbstractSet[str],
        MutableSet[str],
        Mapping[str, int],
        MutableMapping[str, int],
        set,
        frozenset,
        Autoria,
        Ponto,
        Optional[set[str]],
        Annotated[Sequence[str], Field(min_length=1)] | None,
        deque[str],
        Deque[str],  # noqa: UP006 (o apelido do typing é caso testado)
        deque,
        Counter[str],
        OrderedDict[str, int],
        defaultdict[str, int],
        DefaultDict[str, int],  # noqa: UP006 (o apelido do typing é caso testado)
    ],
)
def test_is_complex_type_colecao_que_o_model_dump_devolve_como_estrutura(anotacao):
    """O model_dump devolve cada uma como lista, conjunto, dict ou tupla, que a célula guarda."""
    assert is_complex_type(anotacao) is True


class CorTexto(StrEnum):
    AZUL = "azul"


@pytest.mark.parametrize(
    "anotacao",
    [
        str,
        int,
        float,
        bool,
        pytest.param(str | None, id="str_ou_none"),
        bytes,
        bytearray,
        UserString,
        CorTexto,
        Literal["a", "b"],
        Optional[Literal["a"]],
    ],
)
def test_is_complex_type_escalar_texto_e_bytes_nao_sao_estrutura(anotacao):
    """Escalar não é estrutura, nem texto e bytes, que são Sequence para o collections.abc."""
    assert is_complex_type(anotacao) is False


# =============================================================================
# TESTES PARA get_complex_fields
# =============================================================================


def test_get_complex_fields_simple_model():
    """Testa modelo sem campos complexos."""
    fields = get_complex_fields(SimpleModel)
    assert len(fields) == 0


@pytest.mark.parametrize(
    ("modelo", "complexo", "simples"),
    [
        (ModelWithList, "itens", "quantidade"),
        (ModelWithDict, "dados", "nome"),
        (ModelWithTuple, "coordenadas", "label"),
        (ModelWithOptionalList, "tags", "nome"),
    ],
    ids=["lista", "dict", "tupla", "lista_opcional"],
)
def test_get_complex_fields_separa_o_campo_de_estrutura(modelo, complexo, simples):
    fields = get_complex_fields(modelo)
    assert complexo in fields
    assert simples not in fields


# =============================================================================
# TESTES PARA normalize_value
# =============================================================================


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [
        ("[1, 2, 3]", [1, 2, 3]),
        ('{"a": 1, "b": 2}', {"a": 1, "b": 2}),
        ('["item1", "item2", "item3"]', ["item1", "item2", "item3"]),
        (
            '[{"nome": "tratamento1"}, {"nome": "tratamento2"}]',
            [{"nome": "tratamento1"}, {"nome": "tratamento2"}],
        ),
    ],
    ids=["lista", "dict", "lista_de_textos", "aninhado"],
)
def test_normalize_value_json_vira_estrutura(texto, esperado):
    result = normalize_value(texto)
    assert result == esperado
    assert type(result) is type(esperado)


@pytest.mark.parametrize(
    "valor",
    [
        pytest.param([1, 2, 3], id="lista"),
        pytest.param({"a": 1}, id="dict"),
        pytest.param(None, id="none"),
        pytest.param("texto normal", id="texto"),
        pytest.param("   ", id="so_espacos"),
        pytest.param(42, id="int"),
        pytest.param(3.14, id="float"),
        pytest.param("[1, 2, 3", id="json_incompleto"),
        pytest.param("[Nota do editor] Este é um texto", id="colchete_sem_json"),
    ],
)
def test_normalize_value_volta_intacto(valor):
    """Estrutura, escalar e texto que não é JSON voltam como o próprio objeto recebido."""
    assert normalize_value(valor) is valor


# =============================================================================
# TESTES PARA normalize_complex_columns
# =============================================================================


def test_normalize_complex_columns_basic():
    """Testa normalização de colunas complexas em DataFrame."""
    df = pd.DataFrame({"itens": ['["a", "b", "c"]', '["d", "e"]'], "quantidade": [3, 2]})

    normalize_complex_columns(df, {"itens"})

    assert df["itens"].iloc[0] == ["a", "b", "c"]
    assert df["itens"].iloc[1] == ["d", "e"]
    assert df["quantidade"].iloc[0] == 3


def test_normalize_complex_columns_mixed():
    """Testa normalização com valores mistos (alguns já são listas)."""
    df = pd.DataFrame({"itens": [["a", "b"], '["c", "d"]', None], "nome": ["x", "y", "z"]})

    normalize_complex_columns(df, {"itens"})

    assert df["itens"].iloc[0] == ["a", "b"]
    assert df["itens"].iloc[1] == ["c", "d"]
    assert df["itens"].iloc[2] is None


def test_normalize_complex_columns_dict():
    """Testa normalização de colunas de dicionário."""
    df = pd.DataFrame({"dados": ['{"chave": "valor"}', '{"outro": 123}'], "nome": ["a", "b"]})

    normalize_complex_columns(df, {"dados"})

    assert df["dados"].iloc[0] == {"chave": "valor"}
    assert df["dados"].iloc[1] == {"outro": 123}


def test_normalize_complex_columns_numa_fatia_de_outro_dataframe():
    """A coluna da fatia é normalizada sem o aviso de escrita em fatia do pandas 2."""
    base = pd.DataFrame({"itens": ['["a"]', '["b", "c"]'], "id": [1, 2]})
    fatia = base[base["id"] > 1]

    normalize_complex_columns(fatia, {"itens"})

    assert fatia.loc[1, "itens"] == ["b", "c"]


@pytest.mark.skipif(
    not hasattr(pd.errors, "SettingWithCopyWarning"),
    reason="a opção mode.chained_assignment só tem efeito no pandas 2",
)
def test_normalize_complex_columns_nao_troca_a_opcao_global_do_aviso(monkeypatch):
    """A escrita na fatia não troca `mode.chained_assignment`, que vale para todas as threads."""
    original = utils_module.normalize_value
    durante = []

    def normaliza_e_le_a_opcao(value):
        durante.append(pd.get_option("mode.chained_assignment"))
        return original(value)

    monkeypatch.setattr(utils_module, "normalize_value", normaliza_e_le_a_opcao)
    base = pd.DataFrame({"itens": ['["a"]', '["b"]'], "id": [1, 2]})
    fatia = base[base["id"] > 1]

    with pd.option_context("mode.chained_assignment", "warn"):
        normalize_complex_columns(fatia, {"itens"})

    assert durante == ["warn"]
    assert fatia.loc[1, "itens"] == ["b"]


@pytest.mark.skipif(
    not hasattr(pd.errors, "SettingWithCopyWarning"),
    reason="o aviso de escrita em fatia só existe no pandas 2",
)
def test_normalize_complex_columns_mantem_o_aviso_da_escrita_seguinte_na_fatia():
    """Depois da normalização, a escrita do usuário na fatia ainda avisa que o original não muda."""
    base = pd.DataFrame({"itens": ['["a"]', '["b"]'], "id": [1, 2]})
    fatia = base[base["id"] > 1]
    normalize_complex_columns(fatia, {"itens"})

    with (
        pd.option_context("mode.chained_assignment", "warn"),
        pytest.warns(
            getattr(pd.errors, "SettingWithCopyWarning"),  # noqa: B009 (só existe no pandas 2; o ty usa o 3)
            match="copy of a slice",
        ),
    ):
        fatia["id"] = 0


def test_normalize_complex_columns_nonexistent():
    """Testa que colunas inexistentes são ignoradas."""
    df = pd.DataFrame({"a": [1, 2, 3]})

    # Não deve lançar erro
    normalize_complex_columns(df, {"coluna_inexistente"})

    assert list(df.columns) == ["a"]


# =============================================================================
# TESTES DE INTEGRAÇÃO
# =============================================================================


def test_integration_complex_model_fields():
    """Testa que ComplexModel tem todos os campos detectados corretamente."""
    fields = get_complex_fields(ComplexModel)

    # Deve ter 3 campos complexos
    assert len(fields) == 3
    assert "condicoes_de_saude" in fields
    assert "tratamentos" in fields
    assert "danos_morais" in fields

    # Campos simples não devem estar
    assert "nome" not in fields
    assert "status" not in fields


# =============================================================================
# TESTES PARA read_df
# =============================================================================


def test_read_df_csv_auto_normalize():
    """Testa leitura de CSV com normalização automática (padrão)."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("col1,col2,col3\n")
        f.write('"[1, 2]","texto normal",100\n')
        f.write('"[3, 4]","outro texto",200\n')
        temp_path = f.name

    try:
        df = read_df(temp_path)  # Sem argumentos - normaliza por padrão
        assert df["col1"].iloc[0] == [1, 2]
        assert df["col2"].iloc[0] == "texto normal"  # Não alterado
        assert df["col3"].iloc[0] == 100  # Não alterado
    finally:
        Path(temp_path).unlink()


@pytest.mark.skipif(not HAS_OPENPYXL, reason="openpyxl não instalado")
def test_read_df_excel_with_model():
    """Testa leitura de Excel com modelo Pydantic."""
    # Criar DataFrame e salvar como Excel
    df_original = pd.DataFrame(
        {
            "nome": ["a", "b"],
            "dados": ['{"x": 1}', '{"y": 2}'],
        }
    )

    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as f:
        temp_path = f.name

    try:
        df_original.to_excel(temp_path, index=False)
        df = read_df(temp_path, ModelWithDict)
        assert df["dados"].iloc[0] == {"x": 1}
        assert df["dados"].iloc[1] == {"y": 2}
    finally:
        Path(temp_path).unlink()


def test_read_df_file_not_found():
    """Testa erro quando arquivo não existe."""
    with pytest.raises(FileNotFoundError):
        read_df("/caminho/inexistente/arquivo.csv")


def test_read_df_unsupported_format():
    """Testa erro com formato não suportado."""
    with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
        f.write(b"conteudo qualquer")
        temp_path = f.name

    try:
        with pytest.raises(ValueError, match=r"\.xyz"):
            read_df(temp_path)
    finally:
        Path(temp_path).unlink()


def test_read_df_without_normalization():
    """Testa leitura sem normalização (normalize=False)."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("col1,col2\n")
        f.write('"[1, 2]","texto"\n')
        temp_path = f.name

    try:
        df = read_df(temp_path, normalize=False)
        # Deve manter como string
        assert df["col1"].iloc[0] == "[1, 2]"
    finally:
        Path(temp_path).unlink()


def test_read_df_complex_model():
    """Testa leitura com modelo complexo (múltiplos campos)."""
    df_original = pd.DataFrame(
        {
            "nome": ["paciente1"],
            "status": ["ativo"],
            "condicoes_de_saude": ['["diabetes", "hipertensão"]'],
            "tratamentos": ['[{"nome": "insulina"}]'],
            "danos_morais": ['["sim", 50000.0]'],
        }
    )

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
        temp_path = f.name

    try:
        df_original.to_csv(temp_path, index=False)
        df = read_df(temp_path, ComplexModel)

        assert df["condicoes_de_saude"].iloc[0] == ["diabetes", "hipertensão"]
        assert df["tratamentos"].iloc[0] == [{"nome": "insulina"}]
        assert df["danos_morais"].iloc[0] == ["sim", 50000.0]
        assert df["nome"].iloc[0] == "paciente1"  # Não alterado
        assert df["status"].iloc[0] == "ativo"  # Não alterado
    finally:
        Path(temp_path).unlink()


# =============================================================================
# EXECUTAR TESTES
# =============================================================================


def test_read_df_sem_modelo_normaliza_coluna_json_depois_de_coluna_numerica(tmp_path):
    caminho = tmp_path / "dados.csv"
    pd.DataFrame({"n": [1, 2], "itens": ['["a"]', '["b"]']}).to_csv(caminho, index=False)

    df = read_df(str(caminho))

    assert list(df["itens"]) == [["a"], ["b"]]


class _CaminhoProprio:
    """`os.PathLike` que não é `pathlib.Path`."""

    def __init__(self, caminho):
        self.caminho = str(caminho)

    def __fspath__(self):
        return self.caminho


@pytest.mark.parametrize("como", [Path, _CaminhoProprio])
@pytest.mark.parametrize("modelo", [None, SimpleModel])
def test_read_df_aceita_caminho_como_path(tmp_path, modelo, como):
    """O caminho `os.PathLike`, com sufixo maiúsculo, lê como o mesmo caminho em texto.

    O SimpleModel passa pela releitura do campo de texto e pela do campo int.
    """
    caminho = tmp_path / "dados.CSV"
    pd.DataFrame({"itens": ['["a"]', '["b"]'], "nome": ["2023", "N/A"], "idade": [3, 4]}).to_csv(
        caminho, index=False
    )

    df = read_df(como(caminho), modelo)

    pd.testing.assert_frame_equal(df, read_df(str(caminho), modelo))


def test_read_df_com_typ_series_devolve_a_serie_do_pandas(tmp_path):
    """O `typ="series"` do JSON sai como o pandas o devolve, inteiro ou em pedaços."""
    arquivo = tmp_path / "serie.json"
    linhas = tmp_path / "linhas.json"
    pd.Series({"a": 1, "b": 2}).to_json(arquivo)
    pd.DataFrame({"nome": ["a", "b"]}).to_json(linhas, orient="records", lines=True)

    serie = read_df(arquivo, typ="series")

    pd.testing.assert_series_equal(serie, pd.read_json(arquivo, typ="series"))
    with read_df(linhas, typ="series", lines=True, chunksize=1) as pedacos:
        assert [type(pedaco) for pedaco in pedacos] == [pd.Series, pd.Series]


def test_numero_em_coluna_de_objeto_nao_quebra_a_deteccao_de_json():
    """Só texto é testado como JSON: o número na amostra não tem `strip`."""
    sem_json = pd.DataFrame({"misto": pd.Series([1, "x"], dtype=object)})
    com_json = pd.DataFrame({"misto": pd.Series([1, '["a"]'], dtype=object)})

    _normalize_all_json_columns(sem_json)
    _normalize_all_json_columns(com_json)

    assert list(sem_json["misto"]) == [1, "x"]
    assert list(com_json["misto"]) == [1, ["a"]]


@pytest.mark.parametrize(
    ("valor", "esperado"),
    [
        # O tolist vem antes do ramo de estrutura: o list() não percorre buffer de mais de uma dimensão.
        (memoryview(bytearray(4)).cast("b", (2, 2)), "[[0, 0], [0, 0]]"),
        (UserString("ola"), '"ola"'),
        (deque(["a", "b"]), '["a", "b"]'),
        (UserDict({"q": 1}), '{"q": 1}'),
        (types.MappingProxyType({"q": 1}), '{"q": 1}'),
        (ChainMap({"x": 1}), '{"x": 1}'),
        ({"b": 1, "a": 2}.keys(), '["a", "b"]'),
    ],
    ids=[
        "memoryview-2d",
        "userstring",
        "deque",
        "userdict",
        "mappingproxy",
        "chainmap",
        "keysview",
    ],
)
def test_json_default_grava_a_colecao_como_json_e_nao_pelo_repr(valor, esperado):
    assert json.dumps(valor, default=_json_default) == esperado
