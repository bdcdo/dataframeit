"""Assinatura do checkpoint igual em qualquer processo, com condição callable e conjunto."""

import contextlib
import dataclasses
import functools
import json
import operator
import os
import subprocess
import sys
import textwrap
from collections import UserDict, UserList, deque
from enum import Enum
from typing import Any, Literal
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel, ConfigDict, Field, create_model
from pydantic_core import PydanticSerializationError
from typing_extensions import override

from dataframeit import _checkpoint_signature, dataframeit, field_condition
from dataframeit._checkpoint_signature import _run_signature


def _assinatura(modelo):
    return _run_signature(
        modelo,
        "{texto}",
        provider="openai",
        model="m",
        model_kwargs=None,
        search_config=None,
        text_column="texto",
        status_col="_dataframeit_status",
    )


_LOOP_DO_FILHO = textwrap.dedent(
    """
    import contextlib
    import io
    import json
    import sys
    import traceback

    saida_real = sys.stdout
    for linha in sys.stdin:
        codigo = json.loads(linha)
        out = io.StringIO()
        err = io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                exec(compile(codigo, "<teste>", "exec"), {"__name__": "__main__"})
            resposta = {"ok": True, "stdout": out.getvalue(), "stderr": err.getvalue()}
        except BaseException:
            resposta = {
                "ok": False,
                "stdout": out.getvalue(),
                "stderr": err.getvalue() + traceback.format_exc(),
            }
        saida_real.write(json.dumps(resposta) + "\\n")
        saida_real.flush()
    """
)


class _ProcessosPorSemente:
    """Mantém um processo Python por semente de hash durante o módulo.

    Cada teste roda o próprio `codigo` num namespace vazio em cada filho,
    pagando o custo de iniciar o interpretador e importar `dataframeit` uma vez
    por semente em vez de três vezes por teste. Os filhos herdam a pasta de
    trabalho do teste, onde o mutmut acha a própria configuração.
    """

    def __init__(self, sementes):
        self._processos = {semente: self._abrir(semente) for semente in sementes}

    @staticmethod
    def _abrir(semente):
        return subprocess.Popen(  # noqa: S603 (roda o próprio interpretador com código fixo do teste)
            [sys.executable, "-X", "faulthandler", "-c", _LOOP_DO_FILHO],
            env={**os.environ, "PYTHONHASHSEED": semente},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )

    @staticmethod
    def _fechar_processo(proc):
        if proc.stdin is not None:
            with contextlib.suppress(OSError):
                proc.stdin.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

    def rodar(self, codigo, sementes=("0", "1", "2")):
        pedido = json.dumps(codigo) + "\n"
        for semente in sementes:
            proc = self._processos[semente]
            assert proc.stdin is not None
            proc.stdin.write(pedido)
            proc.stdin.flush()

        # Drena uma resposta de cada semente antes de levantar qualquer falha,
        # para não deixar respostas não lidas no pipe para os testes seguintes.
        linhas = {}
        for semente in sementes:
            proc = self._processos[semente]
            assert proc.stdout is not None
            linhas[semente] = proc.stdout.readline()

        resultados = []
        falha = None
        for semente in sementes:
            proc = self._processos[semente]
            linha = linhas[semente]
            if not linha:
                assert proc.stderr is not None
                stderr_proc = proc.stderr.read()
                codigo_saida = proc.poll()
                sys.stderr.write(
                    f"--- stderr do processo filho (semente {semente}, código {codigo_saida}) ---\n"
                    f"{stderr_proc}\n"
                )
                self._fechar_processo(proc)
                self._processos[semente] = self._abrir(semente)
                if falha is None:
                    falha = (
                        f"processo filho (semente {semente}) encerrou sem responder: "
                        f"{stderr_proc[-1000:]}"
                    )
                continue
            resposta = json.loads(linha)
            sys.stderr.write(
                f"--- stderr do processo filho (semente {semente}, ok={resposta['ok']}) ---\n"
                f"{resposta['stderr']}\n"
            )
            if not resposta["ok"]:
                if falha is None:
                    falha = resposta["stderr"][-1000:]
                continue
            resultados.append(json.loads(resposta["stdout"]))

        if falha is not None:
            raise AssertionError(falha)
        return resultados

    def fechar(self):
        for proc in self._processos.values():
            if proc.stdin is not None:
                with contextlib.suppress(OSError):
                    proc.stdin.close()
        for proc in self._processos.values():
            self._fechar_processo(proc)


@pytest.fixture(scope="module")
def processos_por_semente():
    pool = _ProcessosPorSemente(("0", "1", "2"))
    try:
        yield pool
    finally:
        pool.fechar()


def _roda_python(codigo, *argumentos, semente):
    """Roda `codigo` num interpretador novo, com a semente de hash dada.

    O filho herda a pasta de trabalho do teste, onde o mutmut acha a própria
    configuração quando roda a suíte. A falha traz o fim do stderr, para que a
    exceção do processo filho apareça. O stderr inteiro do filho vai também ao
    stderr do teste, que o pytest mostra quando o teste falha, inclusive numa
    asserção posterior sobre a saída.
    """
    saida = subprocess.run(  # noqa: S603 (roda o próprio interpretador com código fixo do teste)
        [sys.executable, "-X", "faulthandler", "-c", codigo, *argumentos],
        env={**os.environ, "PYTHONHASHSEED": semente},
        capture_output=True,
        text=True,
        check=False,
    )
    sys.stderr.write(
        f"--- stderr do processo filho (semente {semente}, código {saida.returncode}) ---\n"
        f"{saida.stderr}\n"
    )
    assert saida.returncode == 0, saida.stderr[-1000:]
    return json.loads(saida.stdout)


# Um modelo por forma que o JSON Schema não serializa igual em todo processo: a
# função da condição, o conjunto de texto na condição, o conjunto de texto num
# campo aninhado, o conjunto dentro de lista e o conjunto nos argumentos do
# partial e no estado do objeto chamável. O Pedido traz também Literal, Enum e
# modelo aninhado, para que toda a forma canônica dele passe pelas sementes.
_MODELOS = textwrap.dedent(
    '''
    import functools
    from enum import Enum
    from typing import Literal

    from pydantic import BaseModel, Field

    from dataframeit import field_condition


    class Porte(Enum):
        pequeno = "p"
        grande = "g"


    class Endereco(BaseModel):
        """Endereço de entrega."""

        cidade: str


    class Pedido(BaseModel):
        tipo: Literal["vip", "ouro", "comum"]
        porte: Porte | None = None
        endereco: Endereco | None = None
        desconto: float | None = Field(
            default=None,
            json_schema_extra=field_condition(
                lambda d: d.get("tipo") in {"vip", "ouro", "prata", "bronze"},
                depends_on="tipo",
            ),
        )


    class Cadastro(BaseModel):
        tipo: str
        renda: float | None = Field(
            default=None,
            json_schema_extra={"condition": {"field": "tipo", "in": {"pf", "mei", "autonomo", "rural"}}},
        )


    class Bairro(BaseModel):
        nome: str = Field(json_schema_extra={"exemplos": {"centro", "mooca", "liberdade", "lapa"}})


    class Entrega(BaseModel):
        bairro: Bairro


    class Roteiro(BaseModel):
        parada: str = Field(json_schema_extra={"exemplos": [{"centro", "mooca", "liberdade", "lapa"}]})


    def _tipo_em(d, tipos):
        return d.get("tipo") in tipos


    class Oferta(BaseModel):
        tipo: str
        desconto: float | None = Field(
            default=None,
            json_schema_extra=field_condition(
                functools.partial(_tipo_em, tipos={"vip", "ouro", "prata", "bronze"}),
                depends_on="tipo",
            ),
        )


    class TipoEm:
        def __init__(self, tipos):
            self.tipos = tipos

        def __call__(self, d):
            return d.get("tipo") in self.tipos

        # O repr traz o conjunto na ordem de hash do processo, e a assinatura não
        # pode sair dele.
        def __repr__(self):
            return f"TipoEm({self.tipos!r})"


    class Promocao(BaseModel):
        tipo: str
        desconto: float | None = Field(
            default=None,
            json_schema_extra=field_condition(
                TipoEm({"vip", "ouro", "prata", "bronze"}), depends_on="tipo"
            ),
        )
    '''
)

_NOMES = ("Pedido", "Cadastro", "Entrega", "Roteiro", "Oferta", "Promocao")


def test_assinatura_igual_em_processos_com_sementes_diferentes(processos_por_semente):
    """A assinatura não depende do endereço da função nem da ordem de hash do conjunto."""
    codigo = _MODELOS + textwrap.dedent(
        """
        import json
        from dataframeit._checkpoint_signature import _run_signature

        print(json.dumps({
            modelo.__name__: _run_signature(
                modelo, "{texto}", provider="openai", model="m", model_kwargs=None,
                search_config=None, text_column="texto", status_col="_dataframeit_status",
            )
            for modelo in (Pedido, Cadastro, Entrega, Roteiro, Oferta, Promocao)
        }))
        """
    )

    por_semente = processos_por_semente.rodar(codigo)

    distintas = {nome: len({assinaturas[nome] for assinaturas in por_semente}) for nome in _NOMES}
    assert distintas == dict.fromkeys(_NOMES, 1)


_EXECUCAO = _MODELOS + textwrap.dedent(
    """
    import json
    import sys
    import warnings
    from unittest.mock import patch

    import pandas as pd

    from dataframeit import ProviderUsageLimitError, dataframeit


    class Remessa(BaseModel):
        tipo: str
        desconto: float | None = Field(
            default=None,
            json_schema_extra=field_condition(lambda d: d.get("tipo") == "vip", depends_on="tipo"),
        )
        frete: float | None = Field(
            default=None,
            json_schema_extra={"condition": {"field": "tipo", "in": {"vip", "ouro", "prata", "bronze"}}},
        )


    checkpoint, limite = sys.argv[1], int(sys.argv[2])
    chamadas = []


    def agente(text, model, prompt, config, save_trace=None):
        chamadas.append(text)
        if len(chamadas) > limite:
            raise ProviderUsageLimitError("cota")
        # Tipo comum em toda linha: as duas condições são falsas, e cada linha
        # custa uma chamada, a do tipo.
        return {"data": {campo: "comum" for campo in model.model_fields}, "usage": {}}


    with (
        warnings.catch_warnings(record=True) as avisos,
        patch("dataframeit.core.validate_provider_dependencies"),
        patch("dataframeit.core.validate_search_dependencies"),
        patch("dataframeit.agent.call_agent", side_effect=agente),
    ):
        warnings.simplefilter("always")
        resultado = dataframeit(
            pd.DataFrame({"texto": ["a", "b", "c", "d"]}),
            Remessa,
            "{texto}",
            use_search=True,
            search_per_field=True,
            batch_size=1,
            checkpoint_path=checkpoint,
        )
    print(json.dumps({
        "chamadas": chamadas,
        "avisos": [str(aviso.message) for aviso in avisos],
        "tipo": resultado["tipo"].tolist(),
    }))
    """
)


def test_execucao_interrompida_retoma_em_outro_processo_sem_refazer_linhas(tmp_path):
    """A cota acaba depois de 3 linhas; o outro processo, com outra semente, faz só a 4ª."""
    checkpoint = str(tmp_path / "ckpt.csv")
    primeira = _roda_python(_EXECUCAO, checkpoint, "3", semente="1")
    segunda = _roda_python(_EXECUCAO, checkpoint, "100", semente="3")

    assert primeira["chamadas"] == ["a", "b", "c", "d"]
    assert any("interrompida" in aviso for aviso in primeira["avisos"])
    assert segunda["chamadas"] == ["d"]
    assert not any("outra configuração" in aviso for aviso in segunda["avisos"])
    assert segunda["tipo"] == ["comum"] * 4


# Modelos em que o JSON Schema serve de assinatura. As assinaturas esperadas
# foram medidas com o código anterior a esta forma canônica: a delas não muda,
# e o checkpoint já gravado com esses modelos continua sendo retomado.


class Modelo(BaseModel):
    campo1: str


class Situacao(Enum):
    ativa = "ativa"
    baixada = "baixada"


class Socio(BaseModel):
    """Sócio da empresa."""

    nome: str


class Empresa(BaseModel):
    tipo: Literal["pf", "pj"]
    situacao: Situacao | None = None
    socios: list[Socio] = []
    cnpj: str | None = Field(
        default=None,
        description="CNPJ com pontuação",
        json_schema_extra={
            "prompt_append": "Use o cadastro da Receita.",
            "condition": {"field": "tipo", "in": ["pj", "mei"]},
        },
    )


# O Pydantic tipa json_schema_extra como JSON, e o conjunto não é JSON.
_CONDICAO_NIVEL: dict[str, Any] = {"condition": {"field": "nivel", "in": {3, 1, 2}}}


class ConjuntoDeInteiros(BaseModel):
    """O hash do inteiro é o próprio valor, e o conjunto itera na mesma ordem em todo processo."""

    nivel: int
    nota: float | None = Field(default=None, json_schema_extra=_CONDICAO_NIVEL)


def _acrescenta_exemplo(schema):
    schema["examples"] = ["x"]


class ExtraEmFuncao(BaseModel):
    """O Pydantic chama a função de json_schema_extra, e o resultado é JSON."""

    campo1: str = Field(json_schema_extra=_acrescenta_exemplo)


class SemSchema(BaseModel):
    campo1: str

    @classmethod
    @override
    def model_json_schema(cls, *args, **kwargs):
        msg = "sem schema"
        raise TypeError(msg)


@pytest.mark.parametrize(
    ("modelo", "esperada"),
    [
        (Modelo, "d6faf6f44236625edbf7ba798ce4b39b6f1b4d8cfdfc582b8f9f04c7d2d86647"),
        (Empresa, "199638f0467d90d7c55c6a7bd34bf8e33ca8e91cdfe87e1641c21c4ed27e91c5"),
        (ConjuntoDeInteiros, "c9b0940f4839c9cc73e8a358e15c7c886fc73b7f2f1e0ce47bf067056f90d400"),
        (ExtraEmFuncao, "7f8152ca65baaa0e5dd6f7b23803e8f8e23af2a8dbcb7d6eb871a04f9fd2816d"),
        (SemSchema, "b096221170f9c6f13e3abf5fe668455446cac1c0a70cbd3118e355e764739fcc"),
    ],
)
def test_modelo_sem_funcao_nem_conjunto_de_texto_mantem_a_assinatura(modelo, esperada):
    assert _assinatura(modelo) == esperada


# Variações de um modelo com condição callable, que vai pela forma canônica. Cada
# uma muda o que o LLM responde ou o que a biblioteca pergunta, e precisa mudar a
# assinatura.


def _funcao(fonte, nome="condicao"):
    """Função compilada de `fonte`, com o nome qualificado de quem a define.

    Duas fontes com o mesmo nome dão o mesmo `__qualname__`, como a lambda
    editada entre uma execução e outra.
    """
    espaco = {}
    exec(fonte, espaco)  # noqa: S102 (fonte fixa do teste)
    return espaco[nome]


_VIP = "condicao = lambda d: d.get('tipo') == 'vip'"


def _porte(*membros, nome="Porte"):
    """Enum com os membros dados; o mesmo nome, como o Enum editado."""
    return Enum(nome, {membro: membro[0] for membro in membros})


def _pedido(  # noqa: PLR0913 (uma parte do modelo por variação do teste)
    condicao=None,
    *,
    depends_on="tipo",
    tipos=frozenset({"pf", "mei"}),
    enum_porte=None,
    anotacao_etiquetas=list[str],
    nome_endereco="Endereco",
    doc_endereco="Endereço de entrega.",
    titulo_endereco=None,
    descricao_cidade="Cidade da entrega.",
    doc_pedido=None,
    titulo_pedido=None,
):
    condicao = condicao or _funcao(_VIP)
    enum_porte = enum_porte or _porte("pequeno", "grande")
    condicao_frete: dict[str, Any] = {"condition": {"field": "tipo", "in": set(tipos)}}
    # Pelo create_model, o nome da classe muda como na classe renomeada no código.
    # Any porque o ty não aceita a variável de tipo na anotação do campo.
    endereco_modelo: Any = create_model(
        nome_endereco,
        __config__=ConfigDict(title=titulo_endereco),
        __doc__=doc_endereco,
        cidade=(str, Field(description=descricao_cidade)),
    )

    class Pedido(BaseModel):
        model_config = ConfigDict(title=titulo_pedido)

        tipo: str
        porte: enum_porte | None = None
        etiquetas: anotacao_etiquetas = []
        endereco: endereco_modelo | None = None
        desconto: float | None = Field(
            default=None, json_schema_extra=field_condition(condicao, depends_on=depends_on)
        )
        frete: float | None = Field(default=None, json_schema_extra=condicao_frete)

    Pedido.__doc__ = doc_pedido
    return Pedido


def test_mesmo_modelo_criado_duas_vezes_tem_a_mesma_assinatura():
    """A função nova, em outra linha e em outro endereço, com o mesmo código, assina igual."""
    assert _assinatura(_pedido()) == _assinatura(_pedido(_funcao("\n\n\n" + _VIP)))


@pytest.mark.parametrize(
    "variacao",
    [
        pytest.param({"condicao": _funcao(_VIP.replace("vip", "ouro"))}, id="corpo-da-lambda"),
        pytest.param({"condicao": _funcao(_VIP.replace("==", "!="))}, id="operador-da-lambda"),
        pytest.param({"condicao": _funcao(_VIP.replace(".get(", ".pop("))}, id="metodo-da-lambda"),
        pytest.param(
            {
                "condicao": _funcao(
                    _VIP.replace("condicao = lambda d:", "def outra(d): return"), "outra"
                )
            },
            id="nome-da-funcao",
        ),
        pytest.param({"depends_on": ["tipo", "porte"]}, id="depends-on"),
        pytest.param({"tipos": {"pf", "mei", "me"}}, id="conjunto-da-condicao"),
        pytest.param({"enum_porte": _porte("pequeno", "medio", "grande")}, id="membro-do-enum"),
        pytest.param(
            {"enum_porte": _porte("pequeno", "grande", nome="Tamanho")}, id="nome-do-enum"
        ),
        pytest.param({"anotacao_etiquetas": list[int]}, id="argumento-da-anotacao"),
        pytest.param({"doc_endereco": "Endereço de cobrança."}, id="docstring-do-aninhado"),
        pytest.param({"titulo_endereco": "Destino"}, id="model-config-do-aninhado"),
        pytest.param({"descricao_cidade": "Cidade de cobrança."}, id="campo-do-aninhado"),
        pytest.param({"nome_endereco": "Destino"}, id="nome-do-aninhado"),
        pytest.param({"doc_pedido": "Pedido de venda."}, id="docstring-do-raiz"),
        pytest.param({"titulo_pedido": "Venda"}, id="model-config-do-raiz"),
    ],
)
def test_mudanca_no_modelo_com_condicao_callable_muda_a_assinatura(variacao):
    assert _assinatura(_pedido(**variacao)) != _assinatura(_pedido())


_REGRA = "def regra(d, alvo): return d.get('tipo') == alvo"

_REGRA_CHAMAVEL = textwrap.dedent(
    """
    class Regra:
        def __init__(self, alvo):
            self.alvo = alvo

        def __call__(self, d):
            return d.get("tipo") == self.alvo
    """
)


def _parcial(fonte=_REGRA, *args, **keywords):
    """`partial` da `regra` compilada de `fonte`, com os argumentos dados."""
    return functools.partial(_funcao(fonte, "regra"), *args, **keywords)


def _chamavel(alvo="vip", fonte=_REGRA_CHAMAVEL):
    """Instância da `Regra` compilada de `fonte`, a classe editada com o mesmo nome."""
    return _funcao(fonte, "Regra")(alvo)


@pytest.mark.parametrize(
    "condicao",
    [
        pytest.param(lambda: _parcial(alvo="vip"), id="partial"),
        pytest.param(lambda: _chamavel("vip"), id="objeto-chamavel"),
        pytest.param(lambda: operator.methodcaller("get", "tipo"), id="chamavel-embutido"),
    ],
)
def test_condicao_partial_ou_objeto_criada_duas_vezes_tem_a_mesma_assinatura(condicao):
    """A classe e a função compiladas de novo, em outro endereço, assinam igual.

    O chamável embutido, sem código Python no `__call__`, entra pelo repr.
    """
    assert _assinatura(_pedido(condicao())) == _assinatura(_pedido(condicao()))


@pytest.mark.parametrize(
    ("antes", "depois"),
    [
        pytest.param(
            lambda: _parcial(alvo="vip"),
            lambda: _parcial(_REGRA.replace("==", "!="), alvo="vip"),
            id="corpo-da-funcao-do-partial",
        ),
        pytest.param(
            lambda: _parcial(alvo="vip"), lambda: _parcial(alvo="ouro"), id="keyword-do-partial"
        ),
        pytest.param(
            lambda: _parcial(_REGRA, "vip"),
            lambda: _parcial(_REGRA, "ouro"),
            id="argumento-do-partial",
        ),
        pytest.param(
            lambda: _chamavel("vip"),
            lambda: _chamavel("vip", _REGRA_CHAMAVEL.replace("==", "!=")),
            id="corpo-do-call",
        ),
        pytest.param(lambda: _chamavel("vip"), lambda: _chamavel("ouro"), id="estado-do-objeto"),
    ],
)
def test_mudanca_no_partial_ou_no_objeto_chamavel_muda_a_assinatura(antes, depois):
    """O partial e o objeto entram pelo código e pelo que fixam, e não pelo repr."""
    assert _assinatura(_pedido(antes())) != _assinatura(_pedido(depois()))


def test_mudanca_dentro_de_funcao_aninhada_na_condicao_muda_a_assinatura():
    """O gerador da condição tem código próprio, guardado entre as constantes dela."""
    fonte = "condicao = lambda d: any(t == d.get('tipo') for t in ('vip', 'ouro'))"

    assert _assinatura(_pedido(_funcao(fonte))) != _assinatura(
        _pedido(_funcao(fonte.replace("t ==", "t !=")))
    )


@pytest.mark.parametrize(
    "atributo",
    [
        "annotation",
        "default",
        "default_factory",
        "alias",
        "validation_alias",
        "title",
        "description",
        "examples",
        "deprecated",
        "discriminator",
        "json_schema_extra",
        "metadata",
    ],
)
def test_atributo_do_campo_que_o_json_schema_levaria_muda_a_assinatura(atributo):
    """Na forma canônica, o campo entra pelo que o JSON Schema dele diria ao LLM."""
    modelo = _pedido()
    antes = _assinatura(modelo)

    setattr(modelo.model_fields["frete"], atributo, "outro")

    assert _assinatura(modelo) != antes


# Cabeçalho do processo filho que assina condições chamáveis: o Pedido com a
# condição dada e a assinatura dele, pelo mesmo `_run_signature` do teste. O
# modelo já montado, em vez da condição, é assinado como veio.
_ASSINA_CONDICOES = textwrap.dedent(
    """
    import functools
    import json

    from pydantic import BaseModel, Field

    from dataframeit import field_condition
    from dataframeit._checkpoint_signature import _run_signature


    def assinatura(condicao):
        class Pedido(BaseModel):
            tipo: str
            desconto: float | None = Field(
                default=None, json_schema_extra=field_condition(condicao, depends_on="tipo")
            )

        modelo = condicao if isinstance(condicao, type) else Pedido
        return _run_signature(
            modelo, "{texto}", provider="openai", model="m", model_kwargs=None,
            search_config=None, text_column="texto", status_col="_dataframeit_status",
        )
    """
)


def _assinaturas_em_tres_sementes(processos_por_semente, definicoes, condicoes):
    """Assinatura de cada condição em três processos; exige que elas não mudem entre eles.

    `definicoes` é o código que monta as condições, e `condicoes`, a expressão
    do dict de nome para condição, avaliada depois dele.
    """
    codigo = (
        _ASSINA_CONDICOES
        + textwrap.dedent(definicoes)
        + "\nprint(json.dumps({nome: assinatura(condicao)"
        + f" for nome, condicao in ({condicoes}).items()}}))\n"
    )

    por_semente = processos_por_semente.rodar(codigo)

    assert por_semente[0] == por_semente[1] == por_semente[2]
    return por_semente[0]


# Objeto chamável cujo estado volta a ele: o atributo que aponta para o próprio
# objeto e o ciclo entre dois objetos. A descida no estado não pode recursar sem
# fim, e o que marca o ciclo não pode levar o endereço do objeto.
_CICLOS = """
class Regra:
    def __init__(self, alvo):
        self.alvo = alvo

    def __call__(self, d):
        return d.get("tipo") == self.alvo


def auto_referente(alvo):
    regra = Regra(alvo)
    regra.eu = regra
    return regra


def ciclo(alvo):
    primeira, segunda = Regra(alvo), Regra("ouro")
    primeira.outra, segunda.outra = segunda, primeira
    return primeira
"""


def test_objeto_chamavel_com_ciclo_no_estado_assina_sem_recursao_e_igual_entre_sementes(
    processos_por_semente,
):
    """O ciclo entra por um marcador sem o endereço do objeto."""
    _assinaturas_em_tres_sementes(
        processos_por_semente,
        _CICLOS,
        "{'auto': auto_referente('vip'), 'ciclo': ciclo('vip')}",
    )


@pytest.mark.parametrize("construtor", ["auto_referente", "ciclo"])
def test_mudanca_no_estado_do_objeto_com_ciclo_muda_a_assinatura(construtor):
    """O marcador fica no lugar do objeto reencontrado, e o resto do estado continua contando."""
    montar = _funcao(_CICLOS, construtor)

    assert _assinatura(_pedido(montar("vip"))) != _assinatura(_pedido(montar("comum")))


def test_mesmo_objeto_em_dois_atributos_assina_como_dois_objetos_iguais():
    """Só o objeto que já está no caminho vira marcador; o repetido em outro ramo entra inteiro."""
    regra = _funcao(_REGRA_CHAMAVEL, "Regra")
    repetido, outro, igual = regra("vip"), regra("vip"), regra("vip")
    repetido.a = repetido.b = outro
    igual.a, igual.b = outro, regra("vip")

    assert _assinatura(_pedido(repetido)) == _assinatura(_pedido(igual))


def test_par_em_ciclo_em_dois_atributos_assina_como_dois_pares_separados():
    """O objeto do ciclo entra pelo caminho por onde se chegou a ele, mesmo já visto por outro ramo.

    Pelo atributo `a`, o par entra a partir de `x`, e o marcador fica em `x`;
    pelo `b`, a partir de `z`, e o marcador fica em `z`. Os dois pares separados
    entram do mesmo jeito.
    """
    regra = _funcao(_REGRA_CHAMAVEL, "Regra")

    def par():
        x, z = regra("x"), regra("z")
        x.outra, z.outra = z, x
        return x, z

    compartilhado, separado = regra("vip"), regra("vip")
    compartilhado.a, compartilhado.b = par()
    separado.a, separado.b = par()[0], par()[1]

    assert _assinatura(_pedido(compartilhado)) == _assinatura(_pedido(separado))


def test_objeto_alcancado_por_varios_ramos_e_lido_uma_vez(monkeypatch):
    """Fora de ciclo, a forma do objeto não depende do caminho, e a descida não a refaz.

    Cada nível aponta duas vezes para o nível de baixo: descer de novo em cada
    ramo leria o estado 2**13 - 1 vezes, e o tempo dobraria a cada nível.
    """
    regra = _funcao(_REGRA_CHAMAVEL, "Regra")
    lidos = []
    ler = _checkpoint_signature._slot_values
    monkeypatch.setattr(
        _checkpoint_signature, "_slot_values", lambda valor: lidos.append(valor) or ler(valor)
    )
    nivel = regra("vip")
    for _ in range(12):
        acima = regra("z")
        acima.a = acima.b = nivel
        nivel = acima

    _assinatura(_pedido(nivel))

    assert len(lidos) == len({id(valor) for valor in lidos}) == 13


# Objeto chamável sem __dict__, com o estado em __slots__: o slot da classe, o
# herdado, o privado (que o Python guarda com o nome da classe na frente, sem os
# sublinhados do começo dele) e o __dict__ declarado como slot, ao lado dos
# outros. O slot com conjunto de texto passa pelas sementes.
_SLOTS = """
class Regra:
    __slots__ = ("alvo",)

    def __init__(self, alvo):
        self.alvo = alvo

    def __call__(self, d):
        return d.get("tipo") in self.alvo


class RegraPesada(Regra):
    __slots__ = "__peso"

    def __init__(self, alvo, peso):
        super().__init__(alvo)
        self.__peso = peso


class _Regra(Regra):
    __slots__ = ("__peso",)

    def __init__(self, alvo, peso):
        super().__init__(alvo)
        self.__peso = peso


class RegraAberta(Regra):
    __slots__ = ("__dict__", "__weakref__", "nota")


def aberta(alvo, **atributos):
    regra = RegraAberta(alvo)
    for nome, valor in atributos.items():
        setattr(regra, nome, valor)
    return regra


TIPOS = {"vip", "ouro", "prata", "bronze"}
VARIACOES = {
    "slot": lambda: Regra(TIPOS),
    "slot-mudado": lambda: Regra(TIPOS | {"lata"}),
    "herdado": lambda: RegraPesada(TIPOS, 1),
    "herdado-mudado": lambda: RegraPesada({"vip"}, 1),
    "privado-mudado": lambda: RegraPesada(TIPOS, 2),
    "privado-de-classe-interna": lambda: _Regra(TIPOS, 1),
    "privado-de-classe-interna-mudado": lambda: _Regra(TIPOS, 2),
    "aberta": lambda: aberta(TIPOS),
    "aberta-com-nota": lambda: aberta(TIPOS, nota=1),
    "aberta-com-dict": lambda: aberta(TIPOS, extra=1),
}
"""

# A referência fraca ao objeto não conta. O Pydantic guarda referência fraca às
# variáveis locais da função que define o modelo, e a condição do Pedido
# montado em `assinatura` tem um `__weakref__` que a deste Pedido, definido no
# módulo, não tem.
_PEDIDO_NO_MODULO = """
class Pedido(BaseModel):
    tipo: str
    desconto: float | None = Field(
        default=None, json_schema_extra=field_condition(aberta(TIPOS), depends_on="tipo")
    )
"""


def test_objeto_chamavel_com_slots_assina_igual_entre_sementes(processos_por_semente):
    """O slot entra igual em qualquer processo, e a referência fraca ao objeto não conta."""
    assinaturas = _assinaturas_em_tres_sementes(
        processos_por_semente,
        _SLOTS + _PEDIDO_NO_MODULO,
        "{nome: montar() for nome, montar in VARIACOES.items()} | {'aberta-no-modulo': Pedido}",
    )

    assert assinaturas["aberta"] == assinaturas["aberta-no-modulo"]


@pytest.mark.parametrize(
    ("antes", "depois"),
    [
        ("slot", "slot-mudado"),
        ("herdado", "herdado-mudado"),
        ("herdado", "privado-mudado"),
        ("privado-de-classe-interna", "privado-de-classe-interna-mudado"),
        ("aberta", "aberta-com-nota"),
        ("aberta", "aberta-com-dict"),
    ],
)
def test_mudanca_no_slot_do_objeto_chamavel_muda_a_assinatura(antes, depois):
    """O atributo em __slots__, sem __dict__, conta como o atributo da instância."""
    variacoes = _funcao(_SLOTS, "VARIACOES")

    assert _assinatura(_pedido(variacoes[antes]())) != _assinatura(_pedido(variacoes[depois]()))


# Objeto chamável com busca de atributo própria: o __getattr__ que devolve None
# para qualquer nome, o que devolve texto vazio, o que levanta KeyError (o objeto que guarda os atributos
# num dict) e o slot sombreado, na subclasse, por property que levanta. A
# assinatura lê o estado sem passar por eles, e o slot não atribuído fica de fora
# em vez de entrar com o valor que o __getattr__ inventa.
_BUSCA_PROPRIA = """
class Nula:
    __slots__ = ("alvo", "extra")

    def __init__(self, alvo):
        self.alvo = alvo

    def __getattr__(self, nome):
        return None

    def __call__(self, d):
        return d.get("tipo") == self.alvo


class Vazia(Nula):
    __slots__ = ()

    def __getattr__(self, nome):
        return ""


class Dicionario:
    __slots__ = ("alvo", "_dados", "extra")

    def __init__(self, alvo):
        self.alvo = alvo
        self._dados = {}

    def __getattr__(self, nome):
        return self._dados[nome]

    def __call__(self, d):
        return d.get("tipo") == self.alvo


class Base:
    __slots__ = ("alvo",)

    def __call__(self, d):
        return d.get("tipo") == "vip"


class Sombreada(Base):
    @property
    def alvo(self):
        raise ValueError("lendo alvo")


def sombreada(alvo):
    regra = Sombreada()
    Base.alvo.__set__(regra, alvo)
    return regra


CONSTRUTORES = {"nula": Nula, "vazia": Vazia, "dicionario": Dicionario, "sombreada": sombreada}
"""


def test_objeto_com_busca_de_atributo_propria_assina_igual_entre_sementes(processos_por_semente):
    """Nem o __getattr__ nem a property que levantam derrubam a assinatura."""
    _assinaturas_em_tres_sementes(
        processos_por_semente,
        _BUSCA_PROPRIA,
        "{nome: montar('vip') for nome, montar in CONSTRUTORES.items()}",
    )


@pytest.mark.parametrize("construtor", ["nula", "vazia", "dicionario", "sombreada"])
def test_mudanca_no_slot_de_objeto_com_busca_propria_muda_a_assinatura(construtor):
    """O slot entra pelo descritor da classe que o declara, sem a busca de atributo."""
    montar = _funcao(_BUSCA_PROPRIA, "CONSTRUTORES")[construtor]

    assert _assinatura(_pedido(montar("vip"))) != _assinatura(_pedido(montar("ouro")))


# Método como condição: o ligado à instância, o partial dele, o objeto
# staticmethod (o que se tem ao citar o método estático no corpo do próprio
# modelo) e o classmethod ligado à classe. A classe é compilada de novo a cada
# alvo, com o mesmo nome, como a classe editada entre uma execução e outra.
_METODOS = '''
import functools

FONTE = """
class Regra:
    def __init__(self, alvo):
        self.alvo = alvo

    def verifica(self, d):
        return d.get("tipo") == self.alvo

    @staticmethod
    def vip(d):
        return d.get("tipo") == "ALVO"

    @classmethod
    def da_classe(cls, d):
        return d.get("tipo") == "ALVO"
"""


def regra(alvo="vip", modulo="regras"):
    espaco = {"__name__": modulo}
    exec(FONTE.replace("ALVO", alvo), espaco)
    return espaco["Regra"]


def com_atalho(alvo):
    instancia = regra()(alvo)
    instancia.atalho = instancia.verifica
    return instancia.verifica


VARIACOES = {
    "ligado": lambda: regra()("vip").verifica,
    "ligado-mudado": lambda: regra()("comum").verifica,
    "partial-ligado": lambda: functools.partial(regra()("vip").verifica),
    "partial-ligado-mudado": lambda: functools.partial(regra()("comum").verifica),
    "estatico": lambda: vars(regra("vip"))["vip"],
    "estatico-mudado": lambda: vars(regra("comum"))["vip"],
    "da-classe": lambda: regra("vip").da_classe,
    "da-classe-mudado": lambda: regra("comum").da_classe,
    "da-classe-em-outro-modulo": lambda: regra("vip", "outro").da_classe,
    "atalho": lambda: com_atalho("vip"),
    "atalho-mudado": lambda: com_atalho("comum"),
}
'''


def test_metodo_como_condicao_assina_igual_entre_sementes(processos_por_semente):
    """O método, o partial dele e o dono entram igual em qualquer processo."""
    _assinaturas_em_tres_sementes(
        processos_por_semente,
        _METODOS,
        "{nome: montar() for nome, montar in VARIACOES.items()}",
    )


@pytest.mark.parametrize(
    ("antes", "depois"),
    [
        ("ligado", "ligado-mudado"),
        ("partial-ligado", "partial-ligado-mudado"),
        ("estatico", "estatico-mudado"),
        ("da-classe", "da-classe-mudado"),
        ("atalho", "atalho-mudado"),
    ],
)
def test_mudanca_no_metodo_ou_no_dono_muda_a_assinatura(antes, depois):
    """O método ligado entra pelo código e pelo estado do objeto; o staticmethod, pelo código."""
    variacoes = _funcao(_METODOS, "VARIACOES")

    assert _assinatura(_pedido(variacoes[antes]())) != _assinatura(_pedido(variacoes[depois]()))


def test_classe_dona_do_metodo_entra_pelo_nome_e_nao_pelo_modulo():
    """Como a função, que entra pelo nome qualificado: mover a classe de módulo não muda nada."""
    variacoes = _funcao(_METODOS, "VARIACOES")

    assert _assinatura(_pedido(variacoes["da-classe"]())) == _assinatura(
        _pedido(variacoes["da-classe-em-outro-modulo"]())
    )


def _com_extra(valor):
    """Modelo com `valor` numa chave livre do json_schema_extra, na forma canônica."""
    # O Pydantic tipa json_schema_extra como JSON; o conjunto leva o modelo à
    # forma canônica, e o classmethod não é JSON.
    extra: dict[str, Any] = {"regra": valor, "tipos": {"pf", "mei"}}

    class Pedido(BaseModel):
        tipo: str = Field(json_schema_extra=extra)

    return Pedido


def test_objeto_classmethod_em_chave_livre_assina_pelo_codigo():
    """O field_condition recusa o classmethod, mas a chave livre do extra o aceita."""
    antes = classmethod(_funcao(_REGRA, "regra"))
    depois = classmethod(_funcao(_REGRA.replace("==", "!="), "regra"))

    assert _assinatura(_com_extra(antes)) != _assinatura(_com_extra(depois))


# Forma canônica de modelos que não caem nos casos da guarda de ciclo dos
# contêineres, do valor da subclasse de tipo embutido, da folha do DataFrame nem
# do model_config: as assinaturas foram medidas antes dessas mudanças, e o
# checkpoint já gravado com esses modelos continua sendo retomado. O código da
# função entra pelo `_code_form`, cujo bytecode muda de uma versão menor do
# Python para outra; no teste ele vira um marcador fixo, e o que se fixa é o
# resto da forma canônica, igual em toda versão. Nenhum campo é união, cujo nome
# do tipo também muda com a versão.
_FORMAS_FIXADAS = """
import functools
from typing import NamedTuple

from pydantic import BaseModel, Field

from dataframeit import field_condition


class Regra:
    def __init__(self, alvo):
        self.alvo = alvo

    def __call__(self, d):
        return d.get("tipo") == self.alvo


class Par(NamedTuple):
    nome: str
    peso: int


def regra(d, alvo="vip"):
    return d.get("tipo") == alvo


def com(alvo="vip", **atributos):
    instancia = Regra(alvo)
    for nome, valor in atributos.items():
        setattr(instancia, nome, valor)
    return instancia


def auto_referente():
    instancia = com()
    instancia.eu = instancia
    return instancia


def registro(n):
    todas = []
    for i in range(n):
        todas.append(com(f"r{i}", todas=todas))
    return todas[0]


def dag(profundidade):
    no = com("folha")
    for _ in range(profundidade):
        no = com("z", a=no, b=no)
    return no


def pedido(condicao):
    class Pedido(BaseModel):
        tipo: str
        desconto: float = Field(
            default=0.0, json_schema_extra=field_condition(condicao, depends_on="tipo")
        )

    return Pedido


CONDICOES = {
    "lambda": lambda d: d.get("tipo") == "vip",
    "funcao": regra,
    "partial": functools.partial(regra, alvo="vip"),
    "objeto": com(),
    "estado-com-contêineres": com(
        par=Par("vip", 1), tipos=frozenset({"vip", "ouro"}), mapa={"a": [1, (2, 3)]}
    ),
    "metodo": com().__call__,
    "auto-referente": auto_referente(),
    "registro": registro(3),
    "dag": dag(3),
}
MODELOS = {nome: pedido(condicao) for nome, condicao in CONDICOES.items()}
"""


@pytest.mark.parametrize(
    ("nome", "esperada"),
    [
        ("lambda", "186aebcd5c34ef47ed45d9276961ddc3be0f17f218239fb3de92425dbe10a03a"),
        ("funcao", "ca7579a2d88491b4d18eaf55b137ba0f863bac6a98e513df0d4a134aeeeb83ce"),
        ("partial", "928be25f8ae5d0f02f04908a9758ea493f8187c4d711baa9cc67c318377b6cc2"),
        ("objeto", "dacf623d408ebec62e8083da0143068569e1d275b7ff730f026ccc998d04f805"),
        (
            "estado-com-contêineres",
            "e40160f9f02442b84a932bb155c31b3489487834038c77861974a3d07e173add",
        ),
        ("metodo", "226eb8f15c1c2ee16ae1b0f9816d11dc59a02041dbdaed057061a52486a5d9cf"),
        ("auto-referente", "513f026cd38d6ff2fe5c19deb787ee5373479204bca0777e1ae6ed70a2fff90b"),
        ("registro", "ba7fd7407d7949ea895b233b30e149676f56a7d85168d06de451403826375f82"),
        ("dag", "e858f56986938f8f25a97f171ff9f314821028b2cf8a17df0efe144f37b65e62"),
    ],
)
def test_forma_canonica_sem_os_casos_novos_mantem_a_assinatura(monkeypatch, nome, esperada):
    monkeypatch.setattr(_checkpoint_signature, "_code_form", lambda _codigo: "codigo")

    assert _assinatura(_funcao(_FORMAS_FIXADAS, "MODELOS")[nome]) == esperada


# Contêiner que volta a si mesmo sem objeto no caminho que a guarda do objeto
# pegaria: a lista e o dict que contêm a si mesmos, a tupla que volta a si pela
# lista de dentro, a lista que volta a si pelos argumentos de um partial e a
# subclasse chamável de lista que contém a si mesma. A condição lê o contêiner,
# e o que está ao lado do ciclo continua contando.
_CONTEINERES_COM_CICLO = """
import functools


class Regra:
    def __init__(self, estado):
        self.estado = estado

    def __call__(self, d):
        return d.get("tipo") in self.estado


class Fila(list):
    def __call__(self, d):
        return d.get("tipo") in self


def lista(alvo):
    itens = [alvo]
    itens.append(itens)
    return Regra(itens)


def mapa(alvo):
    itens = {alvo: True}
    itens["eu"] = itens
    return Regra(itens)


def tupla(alvo):
    dentro = [alvo]
    itens = (alvo, dentro)
    dentro.append(itens)
    return Regra(itens)


def parcial(alvo):
    itens = [alvo]
    itens.append(functools.partial(max, itens))
    return Regra(itens)


def fila(alvo):
    itens = Fila([alvo])
    itens.append(itens)
    return itens


CONSTRUTORES = {"lista": lista, "mapa": mapa, "tupla": tupla, "parcial": parcial, "fila": fila}
"""


def test_conteiner_que_contem_a_si_no_estado_assina_sem_recursao_e_igual_entre_sementes(
    processos_por_semente,
):
    """O contêiner reencontrado no caminho entra por um marcador, sem o endereço."""
    _assinaturas_em_tres_sementes(
        processos_por_semente,
        _CONTEINERES_COM_CICLO,
        "{nome: montar('vip') for nome, montar in CONSTRUTORES.items()}",
    )


@pytest.mark.parametrize("construtor", ["lista", "mapa", "tupla", "parcial", "fila"])
def test_mudanca_ao_lado_do_conteiner_com_ciclo_muda_a_assinatura(construtor):
    montar = _funcao(_CONTEINERES_COM_CICLO, "CONSTRUTORES")[construtor]

    assert _assinatura(_pedido(montar("vip"))) != _assinatura(_pedido(montar("ouro")))


def _contem_a_si(alvo):
    valor: dict[str, Any] = {"alvo": alvo}
    valor["eu"] = valor
    return valor


def test_json_schema_extra_e_model_kwargs_que_contem_a_si_assinam_sem_recursao():
    """O ciclo não cabe no JSON Schema: o modelo vai à forma canônica, que o marca."""

    def modelo(alvo):
        class Pedido(BaseModel):
            tipo: str = Field(json_schema_extra=_contem_a_si(alvo))

        return Pedido

    def com_model_kwargs(alvo):
        return _run_signature(
            Modelo,
            "{texto}",
            provider="openai",
            model="m",
            model_kwargs=_contem_a_si(alvo),
            search_config=None,
            text_column="texto",
            status_col="_dataframeit_status",
        )

    assert _assinatura(modelo("vip")) == _assinatura(modelo("vip")) != _assinatura(modelo("ouro"))
    assert com_model_kwargs("vip") == com_model_kwargs("vip") != com_model_kwargs("ouro")


# Subclasse chamável de tipo embutido: o valor dela (o inteiro, o texto, o
# conjunto, o dict, a tupla do NamedTuple) fica fora do __dict__ e dos
# __slots__, e o NamedTuple seria lido como tupla, sem o __call__. A classe do
# NamedTuple é compilada de novo a cada variação, com o mesmo nome qualificado.
_EMBUTIDOS = '''
from collections import deque
from typing import NamedTuple

FONTE = """
class Corte(NamedTuple):
    limite: int

    def __call__(self, d):
        return d.get("valor", 0) > self.limite

    def acima(self, d):
        return d.get("valor", 0) > self.limite
"""


def corte(limite, operador=">"):
    espaco = {"NamedTuple": NamedTuple}
    exec(FONTE.replace(">", operador), espaco)
    return espaco["Corte"](limite)


class Limite(int):
    def __call__(self, d):
        return d.get("valor", 0) > self


class Rotulo(str):
    def __call__(self, d):
        return d.get("tipo") == self


class Tipos(frozenset):
    def __call__(self, d):
        return d.get("tipo") in self


class Tabela(dict):
    def __call__(self, d):
        return self.get(d.get("tipo"), False)


class Fila(deque):
    def __call__(self, d):
        return d.get("tipo") in self


TIPOS = {"vip", "ouro", "prata", "bronze"}
VARIACOES = {
    "int": lambda: Limite(5),
    "int-mudado": lambda: Limite(10),
    "str": lambda: Rotulo("vip"),
    "str-mudado": lambda: Rotulo("ouro"),
    "frozenset": lambda: Tipos(TIPOS),
    "frozenset-mudado": lambda: Tipos(TIPOS | {"lata"}),
    "dict": lambda: Tabela(vip=True),
    "dict-mudado": lambda: Tabela(ouro=True),
    "deque": lambda: Fila(["vip", "ouro"]),
    "deque-mudado": lambda: Fila(["vip", "lata"]),
    "namedtuple": lambda: corte(5),
    "namedtuple-valor-mudado": lambda: corte(10),
    "namedtuple-call-mudado": lambda: corte(5, "<"),
    "metodo-de-namedtuple": lambda: corte(5).acima,
    "metodo-de-namedtuple-mudado": lambda: corte(10).acima,
}
'''


def _so_a_condicao(condicao):
    """Modelo só com a condição, como o do caso relatado: nada mais o leva à forma canônica."""

    class Pedido(BaseModel):
        valor: int
        desconto: float | None = Field(
            default=None, json_schema_extra=field_condition(condicao, depends_on="valor")
        )

    return Pedido


def test_subclasse_chamavel_de_tipo_embutido_assina_igual_entre_sementes(processos_por_semente):
    _assinaturas_em_tres_sementes(
        processos_por_semente,
        _EMBUTIDOS,
        "{nome: montar() for nome, montar in VARIACOES.items()}",
    )


@pytest.mark.parametrize(
    ("antes", "depois"),
    [
        ("int", "int-mudado"),
        ("str", "str-mudado"),
        ("frozenset", "frozenset-mudado"),
        ("dict", "dict-mudado"),
        ("deque", "deque-mudado"),
        ("namedtuple", "namedtuple-valor-mudado"),
        ("namedtuple", "namedtuple-call-mudado"),
        ("metodo-de-namedtuple", "metodo-de-namedtuple-mudado"),
    ],
)
def test_mudanca_no_valor_ou_no_call_da_subclasse_de_tipo_embutido_muda_a_assinatura(antes, depois):
    """O chamável entra pelo código do __call__ e pelo valor embutido, ao lado do estado."""
    variacoes = _funcao(_EMBUTIDOS, "VARIACOES")

    assert _assinatura(_so_a_condicao(variacoes[antes]())) != _assinatura(
        _so_a_condicao(variacoes[depois]())
    )


def test_valor_embutido_que_levanta_ao_ser_lido_fica_de_fora():
    """A assinatura não pode levantar: o valor que não se lê fica de fora, como o atributo."""

    class Quebrada(tuple[object, ...]):
        __slots__ = ()

        @override
        def __iter__(self):
            msg = "sem iteração"
            raise RuntimeError(msg)

        def __call__(self, d):
            return d.get("valor", 0) > 1

    assert _assinatura(_so_a_condicao(Quebrada((1,)))) == _assinatura(
        _so_a_condicao(Quebrada((2,)))
    )


# DataFrame e Series do pandas no estado do objeto chamável. O repr do pandas
# mostra só as primeiras e as últimas linhas, e a célula do meio tem de contar.
_TABELAS = """
import pandas as pd


class Regra:
    def __init__(self, tabela):
        self.tabela = tabela

    def __call__(self, d):
        return d.get("tipo") in set(self.tabela["tipo"])


def tabela(linha=None, valor="ouro", **opcoes):
    df = pd.DataFrame({"tipo": ["vip"] * 100_000}, **opcoes)
    if linha is not None:
        df.loc[linha, "tipo"] = valor
    return df


def listas(meio=("vip",)):
    celulas = [["vip"]] * 1_000
    celulas[500] = list(meio)
    return pd.DataFrame({"tipo": celulas})


TIPOS = {"vip", "ouro", "prata", "bronze"}
PARES = {
    "linha-do-meio": (lambda: tabela(), lambda: tabela(50_000)),
    "linha-do-meio-em-coluna-de-objeto": (
        lambda: tabela(dtype=object), lambda: tabela(50_000, dtype=object)
    ),
    "linha-do-meio-da-series": (lambda: tabela()["tipo"], lambda: tabela(50_000)["tipo"]),
    "nome-da-series": (lambda: tabela()["tipo"], lambda: tabela()["tipo"].rename("classe")),
    "nome-da-coluna": (lambda: tabela(), lambda: tabela().rename(columns={"tipo": "classe"})),
    "tipo-da-coluna": (
        lambda: pd.DataFrame({"tipo": [1, 2]}), lambda: pd.DataFrame({"tipo": [1.0, 2.0]})
    ),
    "indice": (lambda: tabela(), lambda: tabela().set_axis(pd.RangeIndex(1, 100_001))),
    "ordem-das-linhas": (
        lambda: pd.DataFrame({"tipo": ["vip", "ouro"]}, index=[0, 0]),
        lambda: pd.DataFrame({"tipo": ["ouro", "vip"]}, index=[0, 0]),
    ),
    "lista-na-celula-do-meio": (lambda: listas(), lambda: listas(("ouro",))),
    "none-ou-nan-no-texto": (
        lambda: pd.DataFrame({"tipo": ["vip", None]}, dtype=object),
        lambda: pd.DataFrame({"tipo": ["vip", float("nan")]}, dtype=object),
    ),
}
ESTAVEIS = {
    "texto": tabela(),
    "objeto": tabela(dtype=object),
    "series": tabela()["tipo"],
    "conjunto-na-celula": pd.DataFrame({"tipo": [TIPOS] * 3, "nota": [1.5, None, 2.0]}),
    "indice-de-pares": tabela().iloc[:4].set_axis(pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1), ("b", 2)])),
}
"""


def test_tabela_no_estado_assina_igual_entre_sementes(processos_por_semente):
    """O hash do pandas tem chave fixa, e o conjunto na célula entra em ordem."""
    _assinaturas_em_tres_sementes(
        processos_por_semente,
        _TABELAS,
        "{nome: Regra(tabela) for nome, tabela in ESTAVEIS.items()}",
    )


@pytest.mark.parametrize(
    "par",
    [
        "linha-do-meio",
        "linha-do-meio-em-coluna-de-objeto",
        "linha-do-meio-da-series",
        "nome-da-series",
        "nome-da-coluna",
        "tipo-da-coluna",
        "indice",
        "ordem-das-linhas",
        "lista-na-celula-do-meio",
        "none-ou-nan-no-texto",
    ],
)
def test_mudanca_em_qualquer_celula_ou_rotulo_da_tabela_muda_a_assinatura(par):
    """A tabela entra por todas as células, pelo índice e pelos nomes e tipos das colunas."""
    regra = _funcao(_TABELAS, "Regra")
    antes, depois = _funcao(_TABELAS, "PARES")[par]

    assert _assinatura(_pedido(regra(antes()))) != _assinatura(_pedido(regra(depois())))


@pytest.mark.parametrize("tipo", ["longdouble", "clongdouble"])
def test_coluna_que_o_hash_do_pandas_recusa_entra_pelas_celulas(tipo):
    """O `hash_pandas_object` levanta com float e complex estendidos, e a assinatura não."""
    regra = _funcao(_TABELAS, "Regra")
    dtype = getattr(np, tipo)

    antes = pd.Series(np.array([1.0, 2.0], dtype=dtype))
    depois = pd.Series(np.array([1.0, 3.0], dtype=dtype))

    assert _assinatura(_pedido(regra(antes))) != _assinatura(_pedido(regra(depois)))


# Conjunto de texto no json_schema_extra do model_config, na raiz, num modelo
# aninhado e no item de uma lista de modelo. O Pydantic deixa o conjunto cru no
# JSON Schema, e o modelo vai à forma canônica, que o ordena.
_CONFIG_COM_CONJUNTO = """
from pydantic import ConfigDict

EXEMPLOS = {"centro", "mooca", "liberdade", "lapa", "se", "bras"}


def raiz(exemplos=EXEMPLOS):
    class Bairro(BaseModel):
        model_config = ConfigDict(json_schema_extra={"exemplos": exemplos})

        nome: str

    return Bairro


def aninhado(exemplos=EXEMPLOS):
    class Cadastro(BaseModel):
        bairro: raiz(exemplos) | None = None

    return Cadastro


def lista(exemplos=EXEMPLOS):
    class Roteiro(BaseModel):
        paradas: list[raiz(exemplos)] = []

    return Roteiro


CONSTRUTORES = {"raiz": raiz, "aninhado": aninhado, "lista": lista}
"""


def test_conjunto_no_model_config_assina_igual_entre_sementes(processos_por_semente):
    _assinaturas_em_tres_sementes(
        processos_por_semente,
        _CONFIG_COM_CONJUNTO,
        "{nome: montar() for nome, montar in CONSTRUTORES.items()}",
    )


class _Endereco(BaseModel):
    bairro: "_BairroAdiantado"


class _Trecho(BaseModel):
    bairro: "_BairroAdiantado"


class _Rota(BaseModel):
    trecho: _Trecho


class _BairroAdiantado(BaseModel):
    model_config = ConfigDict(json_schema_extra={"exemplos": {"centro", "mooca"}})  # ty: ignore[invalid-argument-type]

    nome: str


@pytest.mark.parametrize(
    ("modelo", "aninhado"), [(_Endereco, _Endereco), (_Rota, _Trecho)], ids=["raiz", "aninhado"]
)
def test_conjunto_no_model_config_de_modelo_por_referencia_adiantada_muda_a_assinatura(
    modelo, aninhado
):
    """O campo guarda a referência adiantada até o `model_rebuild`, e a assinatura
    lê o modelo que ela nomeia, antes e depois dele."""
    extra = _BairroAdiantado.model_config["json_schema_extra"]
    antes = _assinatura(modelo)
    try:
        extra["exemplos"] = {"centro", "lapa"}  # ty: ignore[invalid-assignment]
        depois = _assinatura(modelo)
        aninhado.model_rebuild(force=True)
        reconstruido = _assinatura(modelo)
    finally:
        extra["exemplos"] = {"centro", "mooca"}  # ty: ignore[invalid-assignment]

    assert antes != depois
    assert depois == reconstruido


class _Regiao(BaseModel):
    model_config = ConfigDict(json_schema_extra={"exemplos": {"centro", "mooca"}})  # ty: ignore[invalid-argument-type]

    subregioes: list["_Regiao"] = []


def test_conjunto_no_model_config_de_modelo_recursivo_sai_do_json_schema():
    """O modelo que aponta para si é lido uma vez, e a busca termina."""
    assert _checkpoint_signature._has_unstable_extra(_Regiao)


@pytest.mark.parametrize("construtor", ["raiz", "aninhado", "lista"])
def test_mudanca_no_conjunto_do_model_config_muda_a_assinatura(construtor):
    montar = _funcao("from pydantic import BaseModel\n" + _CONFIG_COM_CONJUNTO, "CONSTRUTORES")[
        construtor
    ]

    assert _assinatura(montar({"centro", "mooca"})) != _assinatura(montar({"centro", "lapa"}))


# Coleção que não é dict, lista, tupla nem conjunto, reconhecida pela ABC: o
# deque, a UserList e o UserDict, com a função e o conjunto de texto que o JSON
# Schema não serializa igual em todo processo, no json_schema_extra e nos
# model_kwargs.
_COLECOES_ABC = """
from collections import UserDict, UserList, deque

from pydantic import BaseModel, Field

from dataframeit._checkpoint_signature import _run_signature

TIPOS = {"vip", "ouro", "prata", "bronze"}


class Chave:
    pass


def modelo(extra):
    class Pedido(BaseModel):
        tipo: str = Field(json_schema_extra={"regras": extra})

    return Pedido


def assinatura(extra, model_kwargs=None):
    return _run_signature(
        modelo(extra), "{texto}", provider="openai", model="m", model_kwargs=model_kwargs,
        search_config=None, text_column="texto", status_col="_dataframeit_status",
    )


VARIACOES = {
    "deque-funcao": lambda: assinatura(deque([lambda d: d.get("tipo") == "vip"])),
    "deque-funcao-mudado": lambda: assinatura(deque([lambda d: d.get("tipo") == "ouro"])),
    "deque-conjunto": lambda: assinatura(deque([TIPOS])),
    "deque-conjunto-mudado": lambda: assinatura(deque([TIPOS | {"lata"}])),
    "userlist-conjunto": lambda: assinatura(UserList([TIPOS])),
    "userlist-conjunto-mudado": lambda: assinatura(UserList([TIPOS | {"lata"}])),
    "userdict-conjunto": lambda: assinatura(UserDict(tipos=TIPOS)),
    "userdict-conjunto-mudado": lambda: assinatura(UserDict(tipos=TIPOS | {"lata"})),
    "model_kwargs": lambda: assinatura(1, {"extra": deque([TIPOS])}),
    "model_kwargs-mudado": lambda: assinatura(1, {"extra": deque([TIPOS | {"lata"}])}),
    "chave-objeto": lambda: assinatura(1, {"extra": UserDict({Chave(): 1})}),
}
"""


def test_colecao_reconhecida_pela_abc_assina_igual_entre_sementes(processos_por_semente):
    codigo = _COLECOES_ABC + textwrap.dedent(
        """
        import json

        print(json.dumps({nome: assinar() for nome, assinar in VARIACOES.items()}))
        """
    )

    por_semente = processos_por_semente.rodar(codigo)

    assert por_semente[0] == por_semente[1] == por_semente[2]


@pytest.mark.parametrize(
    "nome",
    ["deque-funcao", "deque-conjunto", "userlist-conjunto", "userdict-conjunto", "model_kwargs"],
)
def test_mudanca_dentro_da_colecao_reconhecida_pela_abc_muda_a_assinatura(nome):
    variacoes = _funcao(_COLECOES_ABC, "VARIACOES")

    assert variacoes[nome]() != variacoes[f"{nome}-mudado"]()


def test_deque_que_contem_a_si_no_json_schema_extra_assina_sem_recursao():
    def modelo(alvo):
        fila: deque[object] = deque([alvo])
        fila.append(fila)

        class Pedido(BaseModel):
            tipo: str = Field(json_schema_extra={"fila": fila})  # ty: ignore[invalid-argument-type]

        return Pedido

    assert _checkpoint_signature._has_unstable_extra(modelo("vip"))
    assert _assinatura(modelo("vip")) == _assinatura(modelo("vip")) != _assinatura(modelo("ouro"))


def test_deque_so_com_json_mantem_o_json_schema():
    class Pedido(BaseModel):
        tipo: str = Field(json_schema_extra={"fila": deque(["vip", 1, {"ouro": [2]}])})  # ty: ignore[invalid-argument-type]

    assert not _checkpoint_signature._has_unstable_extra(Pedido)


# Array e tabela que o repr mostra só pelas pontas, subclasse chamável de
# Decimal e de data, e o que o DataFrame guarda fora das células: a ordem das
# categorias, o nome do eixo das colunas e os `attrs`. No estado de um objeto
# chamável e direto no json_schema_extra, com ou sem chamável ao lado.
_ARRAYS_E_VALORES = """
import datetime as dt
import warnings
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class Grupo:
    bairros: object


class Faixa(BaseModel):
    bairros: frozenset[str]


class Regra:
    def __init__(self, valores):
        self.valores = valores

    def __call__(self, d):
        return d.get("tipo") in set(self.valores)


class Vetor(np.ndarray):
    def __call__(self, d):
        return d.get("tipo") in self


class Quadro(pd.DataFrame):
    def __call__(self, d):
        return d.get("tipo") in set(self["tipo"])


class Coluna(pd.Series):
    def __call__(self, d):
        return d.get("tipo") in set(self)


class Piso(Decimal):
    def __call__(self, d):
        return d.get("valor", 0) > self


class Dia(dt.date):
    def __call__(self, d):
        return d.get("dia") == self


class Momento(dt.datetime):
    def __call__(self, d):
        return d.get("momento") == self


class Hora(dt.time):
    def __call__(self, d):
        return d.get("hora") == self


class Prazo(dt.timedelta):
    def __call__(self, d):
        return d.get("prazo") == self


BAIRROS = {"centro", "mooca", "liberdade", "lapa", "se"}


def textos(meio="vip", n=10_000):
    valores = ["vip"] * n
    valores[n // 2] = meio
    return valores


def matriz(meio=0.0):
    valores = np.zeros((100, 100))
    valores[50, 50] = meio
    return valores


def matriz_do_numpy(valor):
    # np.matrix, cujo `ravel` continua com duas dimensões.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PendingDeprecationWarning)
        return np.matrix([[1, valor]])


def datetime64_sem_unidade(tamanho):
    # O numpy 2.5 depreca a unidade genérica, que o array ainda aceita.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "The 'generic' unit", DeprecationWarning)
        return np.array(["NaT"] * tamanho, dtype="datetime64")


def categorias(ordem=("vip", "ouro"), ordenada=True):
    return pd.Categorical(["vip", "ouro"], categories=list(ordem), ordered=ordenada)


def eixo(nome=None, **attrs):
    tabela = pd.DataFrame({"tipo": ["vip"]})
    tabela.columns.name = nome
    tabela.attrs.update(attrs)
    return tabela


def com_extra(valor):
    class Pedido(BaseModel):
        tipo: str = Field(json_schema_extra={"exemplos": valor})

    return Pedido


def com_chave_no_campo(chave):
    class Pedido(BaseModel):
        tipo: str = Field(json_schema_extra={"mapa": {chave: "vip"}})

    return Pedido


def com_config(chave, **outras):
    class Pedido(BaseModel):
        model_config = ConfigDict(json_schema_extra={"mapa": {chave: "vip", **outras}})

        tipo: str

    return Pedido


PARES = {
    "ndarray-celula-do-meio": (lambda: Regra(np.array(textos())), lambda: Regra(np.array(textos("pro")))),
    "ndarray-de-objetos": (
        lambda: Regra(np.array(textos(), dtype=object)),
        lambda: Regra(np.array(textos("pro"), dtype=object)),
    ),
    "ndarray-formato": (lambda: Regra(matriz()), lambda: Regra(matriz().reshape(10, 1000))),
    "ndarray-longdouble": (
        lambda: Regra(np.array([1, 2, 3], dtype=np.longdouble)),
        lambda: Regra(np.array([1, 2, 4], dtype=np.longdouble)),
    ),
    "ndarray-celula-da-matriz": (lambda: Regra(matriz()), lambda: Regra(matriz(1.0))),
    "ndarray-composto": (
        lambda: Regra(np.array([(1, "vip")] * 3, dtype=[("n", "i4"), ("t", "U3")])),
        lambda: Regra(np.array([(1, "vip"), (2, "vip"), (1, "vip")], dtype=[("n", "i4"), ("t", "U3")])),
    ),
    "index-celula-do-meio": (lambda: Regra(pd.Index(textos())), lambda: Regra(pd.Index(textos("pro")))),
    "index-nome": (lambda: Regra(pd.Index(textos())), lambda: Regra(pd.Index(textos(), name="tipo"))),
    "array-do-pandas": (
        lambda: Regra(pd.array(list(range(5_000)))),
        lambda: Regra(pd.array([*range(2_500), None, *range(2_501, 5_000)])),
    ),
    "categorical-ordem": (lambda: Regra(categorias()), lambda: Regra(categorias(("ouro", "vip")))),
    "categorical-ordenada": (lambda: Regra(categorias()), lambda: Regra(categorias(ordenada=False))),
    "coluna-categorica-ordem": (
        lambda: Regra(pd.Series(categorias())),
        lambda: Regra(pd.Series(categorias(("ouro", "vip")))),
    ),
    "indice-categorico-ordem": (
        lambda: Regra(pd.Series([1, 2], index=pd.CategoricalIndex(categorias()))),
        lambda: Regra(pd.Series([1, 2], index=pd.CategoricalIndex(categorias(("ouro", "vip"))))),
    ),
    "nome-do-eixo-das-colunas": (lambda: Regra(eixo()), lambda: Regra(eixo("campo"))),
    "attrs-do-dataframe": (lambda: Regra(eixo()), lambda: Regra(eixo(fonte="cadastro"))),
    "attrs-da-series": (
        lambda: Regra(eixo()["tipo"]),
        lambda: Regra(eixo(fonte="cadastro")["tipo"]),
    ),
    "decimal": (lambda: Piso("1.5"), lambda: Piso("2.5")),
    "date": (lambda: Dia(2020, 1, 1), lambda: Dia(2021, 1, 1)),
    "datetime": (lambda: Momento(2020, 1, 1, 8), lambda: Momento(2020, 1, 1, 9)),
    "datetime-fuso": (
        lambda: Momento(2020, 1, 1, tzinfo=dt.timezone.utc),
        lambda: Momento(2020, 1, 1, tzinfo=dt.timezone(dt.timedelta(hours=-3))),
    ),
    "time": (lambda: Hora(8), lambda: Hora(9)),
    "timedelta": (lambda: Prazo(days=1), lambda: Prazo(days=2)),
    "dataframe-no-extra": (
        lambda: com_extra(pd.DataFrame({"tipo": textos()})),
        lambda: com_extra(pd.DataFrame({"tipo": textos("pro")})),
    ),
    "ndarray-no-extra": (lambda: com_extra(np.array(textos())), lambda: com_extra(np.array(textos("pro")))),
    "chave-tupla-no-model-config": (lambda: com_config((1, 2)), lambda: com_config((1, 3))),
    "chave-conjunto-no-model-config": (
        lambda: com_config(frozenset(BAIRROS)),
        lambda: com_config(frozenset(BAIRROS | {"bras"})),
    ),
    "matriz-do-numpy": (lambda: Regra(matriz_do_numpy(2)), lambda: Regra(matriz_do_numpy(3))),
    "datetime64-sem-unidade": (
        lambda: Regra(datetime64_sem_unidade(1)),
        lambda: Regra(datetime64_sem_unidade(2)),
    ),
    "datetime-fold": (
        lambda: Momento(2021, 10, 31, 1, 30),
        lambda: Momento(2021, 10, 31, 1, 30, fold=1),
    ),
    "ndarray-chamavel": (
        lambda: np.array(textos()).view(Vetor),
        lambda: np.array(textos("pro")).view(Vetor),
    ),
    "dataframe-chamavel": (lambda: Quadro({"tipo": textos()}), lambda: Quadro({"tipo": textos("pro")})),
    "series-chamavel": (lambda: Coluna(textos()), lambda: Coluna(textos("pro"))),
    "conjunto-em-chave-tupla-no-estado": (
        lambda: Regra({(frozenset(BAIRROS), 1): "vip"}),
        lambda: Regra({(frozenset(BAIRROS | {"bras"}), 1): "vip"}),
    ),
    "conjunto-em-chave-tupla-no-campo": (
        lambda: com_chave_no_campo((frozenset(BAIRROS), 1)),
        lambda: com_chave_no_campo((frozenset(BAIRROS | {"bras"}), 1)),
    ),
    "conjunto-em-chave-tupla-no-model-config": (
        lambda: com_config((frozenset(BAIRROS), 1)),
        lambda: com_config((frozenset(BAIRROS | {"bras"}), 1)),
    ),
    "conjunto-em-chave-dataclass-no-estado": (
        lambda: Regra({Grupo(frozenset(BAIRROS)): "vip"}),
        lambda: Regra({Grupo(frozenset(BAIRROS | {"bras"})): "vip"}),
    ),
    "conjunto-em-dataclass-no-estado": (
        lambda: Regra([Grupo(frozenset(BAIRROS))]),
        lambda: Regra([Grupo(frozenset(BAIRROS | {"bras"}))]),
    ),
    "conjunto-em-chave-dataclass-no-campo": (
        lambda: com_chave_no_campo(Grupo(frozenset(BAIRROS))),
        lambda: com_chave_no_campo(Grupo(frozenset(BAIRROS | {"bras"}))),
    ),
    "conjunto-em-dataclass-no-campo": (
        lambda: com_extra(Grupo(frozenset(BAIRROS))),
        lambda: com_extra(Grupo(frozenset(BAIRROS | {"bras"}))),
    ),
    "conjunto-em-lista-de-dataclass-no-campo": (
        lambda: com_extra(Grupo([frozenset(BAIRROS)])),
        lambda: com_extra(Grupo([frozenset(BAIRROS | {"bras"})])),
    ),
    "conjunto-em-modelo-no-campo": (
        lambda: com_extra(Faixa(bairros=frozenset(BAIRROS))),
        lambda: com_extra(Faixa(bairros=frozenset(BAIRROS | {"bras"}))),
    ),
    "conjunto-em-chave-dataclass-no-model-config": (
        lambda: com_config(Grupo(frozenset(BAIRROS))),
        lambda: com_config(Grupo(frozenset(BAIRROS | {"bras"}))),
    ),
    # O model_json_schema() levanta ao ordenar as chaves str e int.
    "chaves-str-e-int-no-model-config": (
        lambda: com_config(1, rotulo="vip"),
        lambda: com_config(1, rotulo="ouro"),
    ),
}
ESTAVEIS = {nome: antes() for nome, (antes, _) in PARES.items()}
"""


def test_array_e_valor_de_subclasse_assinam_igual_entre_sementes(processos_por_semente):
    _assinaturas_em_tres_sementes(processos_por_semente, _ARRAYS_E_VALORES, "ESTAVEIS")


_PARES_DE_ARRAYS_E_VALORES = _funcao(_ARRAYS_E_VALORES, "PARES")


@pytest.mark.parametrize("par", list(_PARES_DE_ARRAYS_E_VALORES))
def test_mudanca_no_array_no_valor_ou_no_que_a_tabela_guarda_muda_a_assinatura(par):
    """O array entra por todas as células e pelo tipo; a subclasse, pelo valor."""
    antes, depois = _PARES_DE_ARRAYS_E_VALORES[par]
    condicao_ou_modelo = antes()

    def assinatura(valor):
        return _assinatura(valor if isinstance(valor, type) else _so_a_condicao(valor))

    assert assinatura(condicao_ou_modelo) != assinatura(depois())
    assert assinatura(condicao_ou_modelo) == assinatura(antes())


@pytest.mark.parametrize(
    "chave",
    [(1, 2), frozenset({1}), None, 1, 1.5],
    ids=["tupla", "frozenset", "none", "int", "float"],
)
def test_chave_que_o_json_nao_aceita_leva_o_model_config_a_forma_canonica(chave):
    """A tupla e o conjunto, que o Pydantic deixa crus no JSON Schema do model_config,
    derrubariam o json.dumps; a chave que o JSON aceita fica no JSON Schema."""
    modelo = _funcao(_ARRAYS_E_VALORES, "com_config")(chave)

    forma = _checkpoint_signature._schema_signature(modelo)

    assert isinstance(forma, dict)
    assert ("properties" not in forma) == isinstance(chave, (tuple, frozenset))
    _assinatura(modelo)


def test_chave_tupla_no_campo_fica_no_json_schema():
    """No campo, o Pydantic converte a chave em texto, e o JSON Schema serve de assinatura."""
    modelo = _funcao(_ARRAYS_E_VALORES, "com_chave_no_campo")((1, 2))

    forma = _checkpoint_signature._schema_signature(modelo)

    assert isinstance(forma, dict)
    assert "properties" in forma


class _Chave:
    pass


def test_chave_entra_pelo_str_sem_endereco_e_conjunto_em_ordem():
    """A chave tupla entra pelo `str`, como no checkpoint já gravado com ela."""
    chave = _Chave()

    assert _checkpoint_signature._stable({("a", 1): 1, 2: 2, chave: 3}) == {
        "('a', 1)": 1,
        "2": 2,
        str(chave).split(" at 0x")[0] + ">": 3,
    }
    assert _checkpoint_signature._stable(
        {frozenset({"b", "a"}): 1}, _checkpoint_signature._Descent()
    ) == {"['a', 'b']": 1}
    assert _checkpoint_signature._stable({(("c", frozenset({"b", "a"})), 1): 1}) == {
        "[['c', ['a', 'b']], 1]": 1
    }


@dataclasses.dataclass(eq=False)
class _Grupo:
    bairros: object
    outro: object = None


class _Faixa(BaseModel):
    model_config = ConfigDict(frozen=True)
    bairros: frozenset[str]


@pytest.mark.parametrize(
    ("registro", "forma"),
    [
        (_Grupo(("a", frozenset({"c", "b"}))), {"bairros": ["a", ["b", "c"]], "outro": None}),
        (_Grupo([frozenset({"c", "b"})]), {"bairros": [["b", "c"]], "outro": None}),
        (_Grupo({"k": frozenset({"c", "b"})}), {"bairros": {"k": ["b", "c"]}, "outro": None}),
        (_Faixa(bairros=frozenset({"c", "b"})), {"bairros": ["b", "c"]}),
        (_Grupo(deque([frozenset({"c", "b"})])), {"bairros": [["b", "c"]], "outro": None}),
        (_Grupo(UserDict(k=frozenset({"c", "b"}))), {"bairros": {"k": ["b", "c"]}, "outro": None}),
    ],
    ids=["tupla", "lista", "dict", "modelo", "deque", "userdict"],
)
def test_registro_que_guarda_conjunto_de_texto_entra_pelos_atributos(registro, forma):
    """Em qualquer nível dos campos, como chave e como valor, com e sem descida."""
    nome = type(registro).__name__
    estado: Any = _checkpoint_signature._stable({"x": registro}, _checkpoint_signature._Descent())
    estado = estado["x"]["state"]

    assert {k: v for k, v in estado.items() if not k.startswith("__pydantic")} == forma
    chave: Any = _checkpoint_signature._stable({registro: 1}, _checkpoint_signature._Descent())
    assert list(chave) == [str({"record": nome, "state": estado})]
    # Sem descida, como nos model_kwargs.
    assert _checkpoint_signature._stable({registro: 1}) == chave


@pytest.mark.parametrize(
    "registro",
    [_Grupo(("a", 1)), _Grupo(frozenset({2, 1})), _Faixa(bairros=frozenset())],
    ids=["sem-conjunto", "conjunto-de-inteiros", "modelo-sem-texto"],
)
def test_registro_que_o_repr_escreve_igual_em_todo_processo_fica_pelo_repr(registro):
    """Como no checkpoint já gravado com ele; o conjunto de inteiros itera na mesma ordem."""
    assert _checkpoint_signature._stable({"x": registro}, _checkpoint_signature._Descent()) == {
        "x": registro
    }
    assert _checkpoint_signature._stable({registro: 1}, _checkpoint_signature._Descent()) == {
        str(registro): 1
    }
    # Também dentro da chave tupla, que entra pelo `str` dela.
    assert _checkpoint_signature._stable({(registro, 2): 1}, _checkpoint_signature._Descent()) == {
        str((registro, 2)): 1
    }
    assert _checkpoint_signature._stable({"x": _Grupo}, _checkpoint_signature._Descent()) == {
        "x": "_Grupo"
    }


def test_chave_com_conjunto_de_inteiros_mantem_o_json_schema():
    """O conjunto só de inteiros, que itera na mesma ordem em todo processo, não leva à forma canônica."""
    assert not _checkpoint_signature._outside_json(
        {frozenset({2, 1}): "x", _Grupo(frozenset({1})): "y"}
    )
    assert _checkpoint_signature._outside_json({_Grupo(frozenset({"a"})): "y"})
    assert _checkpoint_signature._outside_json({(frozenset({"a"}), 1): "y"})


def test_registro_que_volta_a_si_mesmo_nao_recursa_sem_fim():
    sem_conjunto = _Grupo(None)
    sem_conjunto.outro = sem_conjunto
    ciclo = _Grupo(frozenset({"b", "a"}))
    ciclo.outro = ciclo

    assert not _checkpoint_signature._holds_unordered_set(sem_conjunto)
    assert _checkpoint_signature._outside_json(ciclo)
    assert _checkpoint_signature._stable({"x": ciclo}, _checkpoint_signature._Descent()) == {
        "x": {
            "record": "_Grupo",
            "state": {
                "bairros": ["a", "b"],
                "outro": {"record": "_Grupo", "state": {"cycle": "_Grupo"}},
            },
        }
    }


def test_default_de_dataclass_somente_na_classe_muda_assinatura_e_recusa_retomada(
    tmp_path, monkeypatch
):
    @dataclasses.dataclass(eq=False)
    class Regra:
        tipos: frozenset[str] = dataclasses.field(init=False, default=frozenset({"vip", "ouro"}))

        def __call__(self, dados):
            return dados.get("tipo") in self.tipos

    regra = Regra()

    class Pedido(BaseModel):
        tipo: str
        desconto: float | None = Field(
            None, json_schema_extra=field_condition(regra, depends_on="tipo")
        )

    assinatura = _assinatura(Pedido)
    assert _checkpoint_signature._stable(
        regra, _checkpoint_signature._Descent()
    ) == _checkpoint_signature._stable(Regra(), _checkpoint_signature._Descent())
    equivalente = Regra()
    equivalente.tipos = frozenset({"ouro", "vip"})
    assert _checkpoint_signature._stable(
        regra, _checkpoint_signature._Descent()
    ) == _checkpoint_signature._stable(equivalente, _checkpoint_signature._Descent())

    chamadas = []

    def agente(text, model, prompt, config, save_trace=None):
        campo = next(iter(model.model_fields))
        chamadas.append(campo)
        return {"data": {campo: "vip" if campo == "tipo" else 1.0}, "usage": {}}

    checkpoint = tmp_path / "ckpt.csv"

    def roda():
        return dataframeit(
            pd.DataFrame({"texto": ["a"]}),
            Pedido,
            "{texto}",
            use_search=True,
            search_per_field=True,
            checkpoint_path=checkpoint,
            batch_size=1,
        )

    with patch("dataframeit.agent.call_agent", side_effect=agente):
        primeira = roda()
        assert chamadas == ["tipo", "desconto"]
        assert primeira["desconto"].tolist() == [1.0]

        chamadas.clear()
        igual = roda()
        assert chamadas == []
        assert igual["desconto"].tolist() == [1.0]

        monkeypatch.setattr(Regra, "tipos", frozenset({"outro"}))
        assert _assinatura(Pedido) != assinatura
        chamadas.clear()
        with pytest.warns(UserWarning, match="outra configuração"):
            alterada = roda()

    assert chamadas == ["tipo"]
    assert alterada["desconto"].isna().all()


# Modelo cujo JSON Schema falha sem função nem conjunto de texto no
# json_schema_extra: a coleção só com JSON que o Pydantic não serializa, como a
# UserList, o UserDict e o range. A assinatura sai da forma canônica, que desce
# nos modelos aninhados. O código roda aqui e no processo filho do teste de
# sementes.
_SEM_JSON_SCHEMA = """
from collections import UserDict, UserList

from pydantic import BaseModel, Field

EXTRAS = {"userlist": UserList([1, 2]), "userdict": UserDict(a=1), "range": range(3)}


def cliente(extra, descricao="cidade do cliente"):
    class Endereco(BaseModel):
        cidade: str = Field(description=descricao)

    class Cliente(BaseModel):
        endereco: Endereco = Field(json_schema_extra={"regras": extra})

    return Cliente
"""
_SEM_JSON_SCHEMA_ESPACO: dict[str, Any] = {}
exec(_SEM_JSON_SCHEMA, _SEM_JSON_SCHEMA_ESPACO)  # noqa: S102 (fonte fixa do teste)


@pytest.mark.parametrize("extra", ["userlist", "userdict", "range"])
def test_modelo_sem_json_schema_assina_o_modelo_aninhado(extra):
    cliente = _SEM_JSON_SCHEMA_ESPACO["cliente"]
    valor = _SEM_JSON_SCHEMA_ESPACO["EXTRAS"][extra]
    cidade, municipio = cliente(valor), cliente(valor, "município do cliente")

    with pytest.raises(PydanticSerializationError):
        cidade.model_json_schema()
    assert not _checkpoint_signature._has_unstable_extra(cidade)
    assert _assinatura(cidade) == _assinatura(cliente(valor)) != _assinatura(municipio)


def test_modelo_com_model_json_schema_que_levanta_assina_o_modelo_aninhado():
    def modelo(descricao):
        class Endereco(BaseModel):
            cidade: str = Field(description=descricao)

        class Cliente(SemSchema):
            endereco: Endereco

        return Cliente

    assert _assinatura(modelo("cidade")) != _assinatura(modelo("município"))


def test_modelo_sem_json_schema_assina_igual_entre_sementes(processos_por_semente):
    _assinaturas_em_tres_sementes(
        processos_por_semente,
        _SEM_JSON_SCHEMA,
        "{nome: cliente(extra) for nome, extra in EXTRAS.items()}",
    )


@pytest.mark.parametrize(
    "extra",
    [UserList([1, 2]), {"condicao": lambda d: d.get("cidade") == "SP"}],
    ids=["sem-json-schema", "com-funcao"],
)
def test_campo_de_mesmo_nome_em_dois_ramos_da_uniao_entra_na_assinatura(extra):
    def modelo(descricao):
        class Urbano(BaseModel):
            cidade: str = Field(description=descricao)

        class Rural(BaseModel):
            cidade: str

        class Imovel(BaseModel):
            endereco: Urbano | Rural = Field(json_schema_extra={"regras": extra})

        return Imovel

    assert _assinatura(modelo("cidade")) != _assinatura(modelo("município"))


class _Quadro(pd.DataFrame):
    _metadata = ["limite"]  # noqa: RUF012 (atributo de classe do pandas)

    def __call__(self, d):
        return d.get("n") in set(self["n"])


def test_subclasse_chamavel_do_pandas_assina_pelos_dados_e_nao_pelo_cache_nem_pelos_blocos():
    """O estado leva os atributos do usuário, e não os que o pandas guarda na instância."""

    def assinatura(condicao):
        return _assinatura(_so_a_condicao(condicao))

    usado = _Quadro({"n": [1], "m": [2]})
    antes = assinatura(usado)
    usado({"n": 1})
    usado.sum()
    em_partes = _Quadro({"n": [1]})
    em_partes["m"] = [2]
    com_limite = _Quadro({"n": [1], "m": [2]})
    com_limite.limite = 5

    assert assinatura(usado) == antes == assinatura(em_partes) != assinatura(com_limite)


def test_atributo_do_usuario_com_nome_de_interno_do_index_conta_no_dataframe():
    """O DataFrame só perde os atributos do DataFrame vazio, e não os do Index, como o `_id`."""

    def com_id(valor):
        quadro = _Quadro({"n": [1]})
        quadro._id = valor
        return _assinatura(_so_a_condicao(quadro))

    assert com_id("regra-1") != com_id("regra-2")


def test_internos_do_pandas_saem_tambem_das_classes_do_modulo_raiz():
    """No pandas 3, o Index e o RangeIndex se declaram no módulo `pandas`, sem submódulo."""
    assert "_range" in _checkpoint_signature._pandas_internals(pd.RangeIndex)
    assert "_cache" in _checkpoint_signature._pandas_internals(pd.Index)


class _Indice(pd.Index):
    def __call__(self, d):
        return d.get("n") in self


def _usa_o_indice(indice):
    _ = indice.is_unique, indice.inferred_type
    indice.get_loc(2)


def _indice(*valores):
    return _Indice._simple_new(pd.Index(list(valores))._values)


@pytest.mark.parametrize(
    "condicao",
    [_indice, lambda *valores: pd.Index(list(valores)).get_loc],
    ids=["subclasse-chamavel", "metodo-ligado"],
)
def test_index_assina_pelos_dados_e_nao_pelo_cache(condicao):
    def assinatura(valor):
        return _assinatura(_so_a_condicao(valor))

    usado = condicao(1, 2, 3)
    antes = assinatura(usado)
    _usa_o_indice(getattr(usado, "__self__", usado))

    assert assinatura(usado) == antes != assinatura(condicao(1, 9, 3))


def test_array_arrow_chamavel_assina_pelos_dados_e_nao_pelos_blocos_nem_pelo_cache():
    pa = pytest.importorskip("pyarrow")

    class ArrayArrow(pd.arrays.ArrowExtensionArray):
        limite: int | None = None

        def __call__(self, d):
            return d.get("n") in set(self)

    def assinatura(array):
        return _assinatura(_so_a_condicao(array))

    def em_blocos(*blocos):
        return ArrayArrow(pa.chunked_array(blocos))

    usado = em_blocos(["a", "b", "c"])
    antes = assinatura(usado)
    usado.unique()
    usado.isna()
    com_limite = em_blocos(["a", "b", "c"])
    com_limite.limite = 5
    meio = ["a"] * 50

    assert assinatura(usado) == antes == assinatura(em_blocos(["a", "b"], ["c"]))
    assert antes != assinatura(com_limite)
    assert assinatura(em_blocos([*meio, "x", *meio])) != assinatura(em_blocos([*meio, "y", *meio]))


# O provedor de token do Entra ID, na forma do get_bearer_token_provider do
# azure-identity: uma função que fecha sobre a credencial e o escopo. A
# credencial guarda um lock e o cache dos tokens, que mudam a cada processo.
_TOKEN_DO_ENTRA = textwrap.dedent(
    """
    import json
    import threading

    from pydantic import BaseModel

    from dataframeit._checkpoint_signature import _run_signature


    class Credencial:
        def __init__(self):
            self._lock = threading.Lock()
            self._cache = {}

        def get_token(self, *scopes):
            return "token"


    def get_bearer_token_provider(credencial, *scopes):
        def wrapper():
            return credencial.get_token(*scopes)

        return wrapper


    class Resposta(BaseModel):
        campo: str


    token = get_bearer_token_provider(Credencial(), "https://ai.azure.com/.default")
    caminhos = {
        "azure_openai": {
            "azure_endpoint": "https://recurso.openai.azure.com/",
            "azure_deployment": "deployment",
            "api_version": "2025-03-01-preview",
            "azure_ad_token_provider": token,
        },
        "openai": {"base_url": "https://recurso.openai.azure.com/openai/v1/", "api_key": token},
    }
    print(json.dumps({
        provider: _run_signature(
            Resposta, "{texto}", provider=provider, model="gpt-6-luna",
            model_kwargs=model_kwargs, search_config=None, text_column="texto",
            status_col="_dataframeit_status",
        )
        for provider, model_kwargs in caminhos.items()
    }))
    """
)


def test_token_do_entra_id_em_model_kwargs_assina_igual_entre_processos(processos_por_semente):
    """A execução do Azure com o token do Entra ID retoma em outro processo."""
    por_semente = processos_por_semente.rodar(_TOKEN_DO_ENTRA, sementes=("0", "1"))

    assert por_semente[0] == por_semente[1]
    assert len(set(por_semente[0].values())) == 2
