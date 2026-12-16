"""Testes para funcionalidade de execução condicional de campos."""

import collections
import collections.abc
import datetime as dt
import logging
import os
import re
import subprocess
import sys
import typing
import warnings
from decimal import Decimal
from enum import Enum
from typing import Annotated, Any, Literal, Optional, Union
from unittest.mock import patch

import pandas as pd
import pytest
from pydantic import AfterValidator, BaseModel, BeforeValidator, Field, create_model
from pydantic.json_schema import JsonDict

from dataframeit import ProviderUsageLimitError, dataframeit, field_condition
from dataframeit.agent import field_extractor
from dataframeit.conditional import (
    FieldConfig,
    _get_field_config,
    check_dependencies_exist,
    detect_circular_dependencies,
    evaluate_condition,
    get_field_execution_order,
    get_group_execution_units,
    get_nested_value,
    should_skip_field,
    topological_sort,
)
from dataframeit.core import _executed_form, _validate_processed_rows, _validated_where_same
from dataframeit.llm import LLMConfig, SearchConfig, SearchGroupConfig


class TestGetNestedValue:
    """Testes para get_nested_value."""

    def test_simple_field(self):
        """Testa acesso a campo simples."""
        data = {"nome": "João", "idade": 30}
        assert get_nested_value(data, "nome") == "João"
        assert get_nested_value(data, "idade") == 30

    def test_nested_field(self):
        """Testa acesso a campo aninhado."""
        data = {
            "nome": "João",
            "endereco": {
                "cidade": "São Paulo",
                "rua": "Av. Paulista",
                "numero": 1000,
            },
        }
        assert get_nested_value(data, "endereco.cidade") == "São Paulo"
        assert get_nested_value(data, "endereco.rua") == "Av. Paulista"
        assert get_nested_value(data, "endereco.numero") == 1000

    def test_deeply_nested_field(self):
        """Testa acesso a campo profundamente aninhado."""
        data = {"empresa": {"endereco": {"localizacao": {"cidade": "Rio de Janeiro"}}}}
        assert get_nested_value(data, "empresa.endereco.localizacao.cidade") == "Rio de Janeiro"

    def test_nonexistent_field(self):
        """Testa acesso a campo inexistente."""
        data = {"nome": "João"}
        assert get_nested_value(data, "idade") is None
        assert get_nested_value(data, "endereco.cidade") is None

    def test_empty_path(self):
        """Testa caminho vazio."""
        data = {"nome": "João"}
        assert get_nested_value(data, "") is None

    def test_none_value(self):
        """Testa campo com valor None."""
        data = {"nome": None}
        assert get_nested_value(data, "nome") is None

    def test_caminho_nao_entra_em_lista_nem_em_escalar(self):
        """Só o dict é seguido: nem o campo do item nem o índice da lista têm valor."""
        data = {"itens": [{"preco": 1}], "nome": "João"}
        assert get_nested_value(data, "itens.preco") is None
        assert get_nested_value(data, "itens.0.preco") is None
        assert get_nested_value(data, "nome.primeiro") is None


class TestEvaluateCondition:
    """Testes para evaluate_condition."""

    def test_equals_true(self):
        """Testa condição equals verdadeira."""
        data = {"tipo": "pf", "status": "ativo"}
        condition = {"field": "tipo", "equals": "pf"}
        assert evaluate_condition(condition, data, "cpf") is True

    def test_equals_false(self):
        """Testa condição equals falsa."""
        data = {"tipo": "pf", "status": "ativo"}
        condition = {"field": "tipo", "equals": "pj"}
        assert evaluate_condition(condition, data, "cnpj") is False

    def test_not_equals(self):
        """Testa condição not_equals."""
        data = {"tipo": "pf"}
        assert evaluate_condition({"field": "tipo", "not_equals": "pj"}, data, "x") is True
        assert evaluate_condition({"field": "tipo", "not_equals": "pf"}, data, "x") is False

    def test_in_list(self):
        """Testa condição in (valor está na lista)."""
        data = {"status": "ativo"}
        condition = {"field": "status", "in": ["ativo", "pendente"]}
        assert evaluate_condition(condition, data, "x") is True

        data = {"status": "inativo"}
        assert evaluate_condition(condition, data, "x") is False

    def test_not_in_list(self):
        """Testa condição not_in (valor não está na lista)."""
        data = {"status": "inativo"}
        condition = {"field": "status", "not_in": ["ativo", "pendente"]}
        assert evaluate_condition(condition, data, "x") is True

        data = {"status": "ativo"}
        assert evaluate_condition(condition, data, "x") is False

    def test_exists_true(self):
        """Testa condição exists verdadeira."""
        data = {"nome": "João"}
        condition = {"field": "nome", "exists": True}
        assert evaluate_condition(condition, data, "x") is True

    def test_exists_false(self):
        """Testa condição exists falsa."""
        data = {"nome": None}
        condition = {"field": "nome", "exists": True}
        assert evaluate_condition(condition, data, "x") is False

        data = {}
        condition = {"field": "nome", "exists": False}
        assert evaluate_condition(condition, data, "x") is True

    def test_nested_field_condition(self):
        """Testa condição com campo aninhado."""
        data = {"endereco": {"cidade": "São Paulo", "estado": "SP"}}
        condition = {"field": "endereco.cidade", "equals": "São Paulo"}
        assert evaluate_condition(condition, data, "x") is True

        condition = {"field": "endereco.estado", "in": ["SP", "RJ"]}
        assert evaluate_condition(condition, data, "x") is True

    def test_callable_condition(self):
        """Testa condição callable."""
        data = {"idade": 25}

        def condition(d):
            return d.get("idade", 0) >= 18

        assert evaluate_condition(condition, data, "pode_votar") is True

        data = {"idade": 15}
        assert evaluate_condition(condition, data, "pode_votar") is False

    def test_none_condition(self):
        """Testa condição None (sempre True)."""
        data = {"nome": "João"}
        assert evaluate_condition(None, data, "x") is True

    def test_invalid_condition_type(self):
        """Testa tipo de condição inválido."""
        data = {"nome": "João"}
        assert evaluate_condition("invalid", data, "x") is False
        assert evaluate_condition(123, data, "x") is False

    def test_condition_without_field(self):
        """Testa condição dict sem campo 'field'."""
        data = {"nome": "João"}
        condition = {"equals": "João"}
        assert evaluate_condition(condition, data, "x") is False

    def test_condition_without_operator(self):
        """Testa condição dict sem operador válido."""
        data = {"nome": "João"}
        condition = {"field": "nome"}
        assert evaluate_condition(condition, data, "x") is False

    def test_submodelo_compara_cada_valor_do_dict(self):
        """O submodelo chega como dict, e o valor diferente torna a condição falsa."""
        data = {"endereco": {"uf": "SP", "situacao": _Situacao.ATIVA}}
        igual = {"field": "endereco", "equals": {"uf": "SP", "situacao": "ativa"}}
        diferente = {"field": "endereco", "equals": {"uf": "RJ", "situacao": "ativa"}}
        assert evaluate_condition(igual, data, "x") is True
        assert evaluate_condition(diferente, data, "x") is False


# O dono é declarado antes do submodelo, e o Pydantic só resolve a referência
# na primeira validação. Até lá, a anotação guarda um typing.ForwardRef.
class _DonoDeEnderecoPosterior(BaseModel):
    endereco: Optional["_EnderecoPosterior"] = None


class _EnderecoPosterior(BaseModel):
    cidade: str


class TestDependencies:
    """Testes para funções de dependências."""

    def test_caminho_por_referencia_adiantada_confere_o_submodelo(self):
        """O segmento seguinte é conferido no modelo a que a referência leva."""
        missing = check_dependencies_exist(
            ["endereco.cidade", "endereco.cidadee"], _DonoDeEnderecoPosterior
        )
        assert missing == ["endereco.cidadee"]

    def test_check_dependencies_exist_all_valid(self):
        """Testa verificação de dependências válidas."""

        class M(BaseModel):
            a: str
            b: str
            c: str

        missing = check_dependencies_exist(["a", "b"], M)
        assert missing == []

    def test_check_dependencies_exist_some_invalid(self):
        """Testa verificação com dependências inválidas."""

        class M(BaseModel):
            a: str
            b: str
            c: str

        missing = check_dependencies_exist(["a", "x", "y"], M)
        assert set(missing) == {"x", "y"}

    def test_check_dependencies_nested_field(self):
        """Testa verificação de dependência com campo aninhado."""

        class Endereco(BaseModel):
            cidade: str

        class M(BaseModel):
            endereco: Endereco
            nome: str

        missing = check_dependencies_exist(["endereco.cidade", "endereco.cidadee"], M)
        assert missing == ["endereco.cidadee"]

    def test_detect_circular_dependencies_no_cycle(self):
        """Testa detecção sem ciclos."""
        deps = {"a": [], "b": ["a"], "c": ["a", "b"]}
        assert detect_circular_dependencies(deps) is None

    def test_detect_circular_dependencies_simple_cycle(self):
        """Testa detecção de ciclo simples."""
        deps = {"a": ["b"], "b": ["a"]}
        cycle = detect_circular_dependencies(deps)
        assert cycle is not None
        assert "a" in cycle
        assert "b" in cycle

    def test_detect_circular_dependencies_complex_cycle(self):
        """Testa detecção de ciclo complexo."""
        deps = {"a": ["b"], "b": ["c"], "c": ["a"]}
        cycle = detect_circular_dependencies(deps)
        assert cycle is not None
        assert set(cycle) >= {"a", "b", "c"}

    def test_topological_sort_simple(self):
        """Testa ordenação topológica simples."""
        deps = {"a": [], "b": ["a"], "c": ["b"]}
        result = topological_sort(deps)
        assert result.index("a") < result.index("b")
        assert result.index("b") < result.index("c")

    def test_topological_sort_complex(self):
        """Testa ordenação topológica complexa."""
        deps = {
            "a": [],
            "b": [],
            "c": ["a"],
            "d": ["b"],
            "e": ["c", "d"],
        }
        result = topological_sort(deps)
        assert result.index("a") < result.index("c")
        assert result.index("b") < result.index("d")
        assert result.index("c") < result.index("e")
        assert result.index("d") < result.index("e")

    def test_topological_sort_with_cycle_raises(self):
        """Testa que ordenação topológica levanta erro com ciclo."""
        deps = {"a": ["b"], "b": ["c"], "c": ["a"]}
        mensagem = "Dependências circulares detectadas: a -> b -> c -> a"
        with pytest.raises(ValueError, match=f"^{re.escape(mensagem)}$"):
            topological_sort(deps)

    def test_ciclo_que_nao_comeca_no_primeiro_campo_sai_sem_o_prefixo(self):
        """O ciclo começa no campo reencontrado, e não no início do caminho."""
        deps = {"a": ["b"], "b": ["c"], "c": ["b"]}
        assert detect_circular_dependencies(deps) == ["b", "c", "b"]


class TestGetFieldExecutionOrder:
    """Testes para get_field_execution_order."""

    def test_simple_order(self):
        """Testa ordem de execução simples (depends_on derivado de condition dict)."""

        class SimpleModel(BaseModel):
            a: str
            b: str = Field(json_schema_extra={"condition": {"field": "a", "equals": "x"}})

        field_configs: dict[str, FieldConfig] = {
            "a": {},
            "b": {"condition": {"field": "a", "equals": "x"}},
        }

        order, deps = get_field_execution_order(SimpleModel, field_configs)
        assert order.index("a") < order.index("b")
        assert deps["b"] == ["a"]

    def test_complex_order(self):
        """Testa ordem de execução complexa via auto-derivação."""

        class ComplexModel(BaseModel):
            tipo: str
            cpf: str = Field(json_schema_extra={"condition": {"field": "tipo", "equals": "pf"}})
            cnpj: str = Field(json_schema_extra={"condition": {"field": "tipo", "equals": "pj"}})
            validacao: str = Field(
                json_schema_extra=field_condition(
                    lambda data: bool(data.get("cpf") or data.get("cnpj")),
                    depends_on=["cpf", "cnpj"],
                )
            )

        field_configs: dict[str, FieldConfig] = {
            "tipo": {},
            "cpf": {"condition": {"field": "tipo", "equals": "pf"}},
            "cnpj": {"condition": {"field": "tipo", "equals": "pj"}},
            "validacao": {
                "depends_on": ["cpf", "cnpj"],
                "condition": lambda data: bool(data.get("cpf") or data.get("cnpj")),
            },
        }

        order, _deps = get_field_execution_order(ComplexModel, field_configs)
        assert order.index("tipo") < order.index("cpf")
        assert order.index("tipo") < order.index("cnpj")
        assert order.index("cpf") < order.index("validacao")
        assert order.index("cnpj") < order.index("validacao")

    def test_missing_dependency_raises(self):
        """Testa que dependência inexistente levanta erro (via condition dict)."""

        class ModelWithInvalidDep(BaseModel):
            a: str = Field(json_schema_extra={"condition": {"field": "nonexistent", "equals": "x"}})

        field_configs: dict[str, FieldConfig] = {
            "a": {"condition": {"field": "nonexistent", "equals": "x"}},
        }

        with pytest.raises(ValueError, match="depende de campos inexistentes"):
            get_field_execution_order(ModelWithInvalidDep, field_configs)

    def test_circular_dependency_raises(self):
        """Testa que dependência circular levanta erro (via condition dict)."""

        class ModelWithCircular(BaseModel):
            a: str = Field(json_schema_extra={"condition": {"field": "b", "equals": "x"}})
            b: str = Field(json_schema_extra={"condition": {"field": "a", "equals": "x"}})

        field_configs: dict[str, FieldConfig] = {
            "a": {"condition": {"field": "b", "equals": "x"}},
            "b": {"condition": {"field": "a", "equals": "x"}},
        }

        with pytest.raises(ValueError, match="Dependências circulares"):
            get_field_execution_order(ModelWithCircular, field_configs)

    def test_auto_derive_from_condition_dict(self):
        """Testa que condition dict deriva depends_on automaticamente."""

        class M(BaseModel):
            tipo: str
            cpf: str = Field(json_schema_extra={"condition": {"field": "tipo", "equals": "pf"}})

        configs: dict[str, FieldConfig] = {
            "tipo": {},
            "cpf": {"condition": {"field": "tipo", "equals": "pf"}},
        }
        order, deps = get_field_execution_order(M, configs)
        assert deps["cpf"] == ["tipo"]
        assert order.index("tipo") < order.index("cpf")

    def test_explicit_depends_on_unions_with_condition(self):
        """Testa que depends_on explícito é unido com a derivação automática."""

        class M(BaseModel):
            a: str
            b: str
            c: str = Field(
                json_schema_extra={
                    "depends_on": ["a", "b"],
                    "condition": {"field": "a", "equals": "x"},
                }
            )

        configs: dict[str, FieldConfig] = {
            "a": {},
            "b": {},
            "c": {
                "depends_on": ["a", "b"],
                "condition": {"field": "a", "equals": "x"},
            },
        }
        order, deps = get_field_execution_order(M, configs)
        assert deps["c"] == ["a", "b"]
        assert order.index("a") < order.index("c")
        assert order.index("b") < order.index("c")

    def test_explicit_depends_on_unions_with_condition_field(self):
        """Testa união quando o explícito não inclui o campo da condition."""

        class M(BaseModel):
            tipo: str
            x: str
            c: str = Field(
                json_schema_extra={
                    "depends_on": ["x"],
                    "condition": {"field": "tipo", "equals": "pf"},
                }
            )

        configs: dict[str, FieldConfig] = {
            "tipo": {},
            "x": {},
            "c": {
                "depends_on": ["x"],
                "condition": {"field": "tipo", "equals": "pf"},
            },
        }
        order, deps = get_field_execution_order(M, configs)
        assert set(deps["c"]) == {"x", "tipo"}
        assert deps["c"][0] == "x"  # explícito preservado primeiro
        assert order.index("x") < order.index("c")
        assert order.index("tipo") < order.index("c")

    def test_nested_condition_field_uses_root(self):
        """Testa que campo aninhado em condition ('endereco.cidade') resolve para raiz ('endereco')."""

        class M(BaseModel):
            endereco: dict  # ty: ignore[missing-type-argument]
            taxa: float = Field(
                json_schema_extra={"condition": {"field": "endereco.cidade", "equals": "SP"}}
            )

        configs: dict[str, FieldConfig] = {
            "endereco": {},
            "taxa": {"condition": {"field": "endereco.cidade", "equals": "SP"}},
        }
        order, deps = get_field_execution_order(M, configs)
        assert deps["taxa"] == ["endereco"]
        assert order.index("endereco") < order.index("taxa")

    def test_depends_on_without_condition_emits_warning(self, caplog):
        """Testa que depends_on sem condition emite warning e é ignorado."""

        class M(BaseModel):
            a: str
            b: str = Field(json_schema_extra={"depends_on": ["a"]})

        configs: dict[str, FieldConfig] = {
            "a": {},
            "b": {"depends_on": ["a"]},
        }
        with caplog.at_level(logging.WARNING, logger="dataframeit.conditional"):
            _order, deps = get_field_execution_order(M, configs)
        assert deps["b"] == []
        assert any(
            "depends_on" in rec.message and "condition" in rec.message for rec in caplog.records
        )

    def test_callable_condition_without_depends_on_has_no_deps(self):
        """Testa que callable sem depends_on não impõe ordem (não levanta erro)."""

        # O helper field_condition exige depends_on; sem ele, só o dict escrito à mão.
        sem_dependencia: dict[str, Any] = {"condition": lambda data: bool(data.get("a"))}

        class M(BaseModel):
            a: str
            b: str = Field(json_schema_extra=sem_dependencia)

        configs: dict[str, FieldConfig] = {
            "a": {},
            "b": {"condition": lambda data: bool(data.get("a"))},
        }
        order, deps = get_field_execution_order(M, configs)
        assert deps["b"] == []
        assert set(order) == {"a", "b"}

    def test_callable_condition_without_depends_on_emits_warning(self, caplog):
        """Testa que callable sem depends_on emite warning."""

        # O helper field_condition exige depends_on; sem ele, só o dict escrito à mão.
        sem_dependencia: dict[str, Any] = {"condition": lambda data: bool(data.get("a"))}

        class M(BaseModel):
            a: str
            b: str = Field(json_schema_extra=sem_dependencia)

        configs: dict[str, FieldConfig] = {
            "a": {},
            "b": {"condition": lambda data: bool(data.get("a"))},
        }
        with caplog.at_level(logging.WARNING, logger="dataframeit.conditional"):
            get_field_execution_order(M, configs)
        assert any(
            "callable" in rec.message and "depends_on" in rec.message for rec in caplog.records
        )

    def test_callable_condition_with_depends_on_no_warning(self, caplog):
        """Testa que callable com depends_on não emite warning."""

        class M(BaseModel):
            a: str
            b: str = Field(
                json_schema_extra=field_condition(
                    lambda data: bool(data.get("a")), depends_on=["a"]
                )
            )

        configs: dict[str, FieldConfig] = {
            "a": {},
            "b": {
                "depends_on": ["a"],
                "condition": lambda data: bool(data.get("a")),
            },
        }
        with caplog.at_level(logging.WARNING, logger="dataframeit.conditional"):
            _order, deps = get_field_execution_order(M, configs)
        assert deps["b"] == ["a"]
        assert not any(
            "callable" in rec.message and "depends_on" in rec.message for rec in caplog.records
        )


class TestShouldSkipField:
    """Testes para should_skip_field."""

    def test_no_condition(self):
        """Testa campo sem condição (não deve pular)."""
        field_config: FieldConfig = {}
        field_data = {"tipo": "pf"}
        assert should_skip_field("cpf", field_config, field_data) is False

    def test_condition_satisfied(self):
        """Testa condição satisfeita (não deve pular)."""
        field_config: FieldConfig = {"condition": {"field": "tipo", "equals": "pf"}}
        field_data = {"tipo": "pf"}
        assert should_skip_field("cpf", field_config, field_data) is False

    def test_condition_not_satisfied(self):
        """Testa condição não satisfeita (deve pular)."""
        field_config: FieldConfig = {"condition": {"field": "tipo", "equals": "pf"}}
        field_data = {"tipo": "pj"}
        assert should_skip_field("cpf", field_config, field_data) is True

    def test_complex_condition(self):
        """Testa condição complexa."""
        field_config: FieldConfig = {"condition": {"field": "status", "in": ["ativo", "pendente"]}}

        field_data = {"status": "ativo"}
        assert should_skip_field("campo", field_config, field_data) is False

        field_data = {"status": "inativo"}
        assert should_skip_field("campo", field_config, field_data) is True

    def test_falha_da_condicao_callable_registra_o_campo(self, caplog):
        """A condição que levanta pula o campo, e o log diz qual."""
        field_config: FieldConfig = {"condition": lambda _dados: 1 / 0}
        with caplog.at_level(logging.WARNING, logger="dataframeit.conditional"):
            assert should_skip_field("desconto", field_config, {}) is True
        assert "'desconto'" in caplog.text


class TestIntegrationScenarios:
    """Testes de cenários de integração."""

    def test_pessoa_fisica_juridica_scenario(self):
        """Testa cenário real de pessoa física vs jurídica."""

        class PessoaModel(BaseModel):
            tipo: str = Field(description="Tipo de pessoa: 'pf' ou 'pj'")
            cpf: str = Field(
                description="CPF (pessoa física)",
                json_schema_extra={
                    "depends_on": ["tipo"],
                    "condition": {"field": "tipo", "equals": "pf"},
                },
            )
            cnpj: str = Field(
                description="CNPJ (pessoa jurídica)",
                json_schema_extra={
                    "depends_on": ["tipo"],
                    "condition": {"field": "tipo", "equals": "pj"},
                },
            )

        field_configs: dict[str, FieldConfig] = {
            "tipo": {},
            "cpf": {"depends_on": ["tipo"], "condition": {"field": "tipo", "equals": "pf"}},
            "cnpj": {"depends_on": ["tipo"], "condition": {"field": "tipo", "equals": "pj"}},
        }

        order, _deps = get_field_execution_order(PessoaModel, field_configs)
        assert order.index("tipo") < order.index("cpf")
        assert order.index("tipo") < order.index("cnpj")

        # Testar skip para pessoa física
        field_data_pf = {"tipo": "pf"}
        assert should_skip_field("cpf", field_configs["cpf"], field_data_pf) is False
        assert should_skip_field("cnpj", field_configs["cnpj"], field_data_pf) is True

        # Testar skip para pessoa jurídica
        field_data_pj = {"tipo": "pj"}
        assert should_skip_field("cpf", field_configs["cpf"], field_data_pj) is True
        assert should_skip_field("cnpj", field_configs["cnpj"], field_data_pj) is False

    def test_nested_field_scenario(self):
        """Testa cenário com campos aninhados."""

        class EnderecoModel(BaseModel):
            pais: str
            estado: str = Field(
                json_schema_extra={
                    "depends_on": ["pais"],
                    "condition": {"field": "pais", "equals": "Brasil"},
                }
            )
            cep: str = Field(
                json_schema_extra={
                    "depends_on": ["estado"],
                    "condition": {"field": "estado", "exists": True},
                }
            )

        field_configs: dict[str, FieldConfig] = {
            "pais": {},
            "estado": {"depends_on": ["pais"], "condition": {"field": "pais", "equals": "Brasil"}},
            "cep": {"depends_on": ["estado"], "condition": {"field": "estado", "exists": True}},
        }

        order, _deps = get_field_execution_order(EnderecoModel, field_configs)
        assert order.index("pais") < order.index("estado")
        assert order.index("estado") < order.index("cep")

        # Brasil: todos os campos devem ser processados
        field_data = {"pais": "Brasil", "estado": "SP"}
        assert should_skip_field("estado", field_configs["estado"], {"pais": "Brasil"}) is False
        assert should_skip_field("cep", field_configs["cep"], field_data) is False

        # Outro país: estado e cep devem ser pulados
        field_data = {"pais": "EUA"}
        assert should_skip_field("estado", field_configs["estado"], field_data) is True


# =============================================================================
# Condições no modo por grupo e validação de modo
# =============================================================================


_CONDICAO_PF: JsonDict = {"condition": {"field": "tipo", "equals": "pf"}}
_CONDICAO_PJ: JsonDict = {"condition": {"field": "tipo", "equals": "pj"}}


class ModeloPessoaCondicional(BaseModel):
    tipo: str = Field(description="'pf' ou 'pj'")
    cpf: str | None = Field(None, json_schema_extra=_CONDICAO_PF)
    cnpj: str | None = Field(None, json_schema_extra=_CONDICAO_PJ)
    razao_social: str | None = Field(None, json_schema_extra=_CONDICAO_PJ)


def _config_por_grupo(grupos):

    return LLMConfig(
        model="teste",
        provider="teste",
        api_key=None,
        max_retries=1,
        base_delay=0.0,
        max_delay=0.0,
        rate_limit_delay=0,
        search_config=SearchConfig(
            enabled=True,
            per_field=True,
            groups={nome: SearchGroupConfig(fields=campos) for nome, campos in grupos.items()},
        ),
    )


def _call_agent_falso(valores, chamadas):
    """Simula call_agent: registra os campos pedidos e devolve `valores`."""

    def call_agent(text, model, prompt, config, save_trace=None):
        campos = list(model.model_fields.keys())
        chamadas.append(campos)
        return {
            "data": {campo: valores[campo] for campo in campos},
            "usage": {"input_tokens": 1, "search_count": 1},
        }

    return call_agent


class TestCondicaoNoModoPorGrupo:
    """O modo por grupo aplica `condition` como o caminho por campo."""

    def test_grupo_com_condicao_falsa_nao_e_chamado(self):

        chamadas = []
        valores = {"tipo": "pf", "cpf": "123", "cnpj": "999", "razao_social": "XYZ"}
        config = _config_por_grupo({"empresa": ["cnpj", "razao_social"]})

        with patch(
            "dataframeit.agent.call_agent", side_effect=_call_agent_falso(valores, chamadas)
        ):
            resultado = field_extractor(ModeloPessoaCondicional, "Analise {texto}", config)("texto")

        assert resultado["data"] == {
            "tipo": "pf",
            "cpf": "123",
            "cnpj": None,
            "razao_social": None,
        }
        assert sorted(map(tuple, chamadas)) == [("cpf",), ("tipo",)]
        # `tipo` precisa vir antes de `cpf`, que depende dele
        assert chamadas.index(["tipo"]) < chamadas.index(["cpf"])
        assert resultado["usage"]["search_count"] == 2

    def test_grupo_pede_so_os_campos_com_condicao_verdadeira(self):

        chamadas = []
        valores = {"tipo": "pj", "cpf": "123", "cnpj": "999", "razao_social": "XYZ"}
        config = _config_por_grupo({"documentos": ["cpf", "cnpj"]})

        with patch(
            "dataframeit.agent.call_agent", side_effect=_call_agent_falso(valores, chamadas)
        ):
            resultado = field_extractor(ModeloPessoaCondicional, "Analise {texto}", config)("texto")

        assert ["cnpj"] in chamadas
        assert not any("cpf" in campos for campos in chamadas)
        assert resultado["data"]["cpf"] is None
        assert resultado["data"]["cnpj"] == "999"
        assert resultado["data"]["razao_social"] == "XYZ"

    def test_condicao_dentro_do_mesmo_grupo_e_avaliada_na_resposta(self):
        """Dependência no mesmo grupo não tem valor antes da chamada: o campo é anulado depois."""

        chamadas = []
        valores = {"tipo": "pj", "cpf": "123", "cnpj": "999", "razao_social": "XYZ"}
        config = _config_por_grupo({"identificacao": ["tipo", "cpf"]})

        with patch(
            "dataframeit.agent.call_agent", side_effect=_call_agent_falso(valores, chamadas)
        ):
            resultado = field_extractor(ModeloPessoaCondicional, "Analise {texto}", config)("texto")

        assert resultado["data"]["tipo"] == "pj"
        assert resultado["data"]["cpf"] is None
        assert resultado["data"]["cnpj"] == "999"

    def test_ciclo_entre_grupo_e_campo_isolado_levanta_erro(self):

        class ModeloCiclico(BaseModel):
            a: str
            b: str | None = Field(
                None, json_schema_extra={"condition": {"field": "a", "exists": True}}
            )
            c: str | None = Field(
                None, json_schema_extra={"condition": {"field": "b", "exists": True}}
            )

        config = _config_por_grupo({"g": ["a", "c"]})

        with (
            patch("dataframeit.agent.call_agent") as call_agent,
            pytest.raises(ValueError, match="grupo 'g'"),
        ):
            field_extractor(ModeloCiclico, "Analise {texto}", config)("texto")
        call_agent.assert_not_called()

    def test_grupo_segue_a_ordem_de_search_groups(self):

        chamadas = []
        valores = {"tipo": "pj", "cpf": "123", "cnpj": "999", "razao_social": "XYZ"}
        config = _config_por_grupo({"empresa": ["razao_social", "cnpj"]})

        with patch(
            "dataframeit.agent.call_agent", side_effect=_call_agent_falso(valores, chamadas)
        ):
            field_extractor(ModeloPessoaCondicional, "Analise {texto}", config)("texto")

        assert ["razao_social", "cnpj"] in chamadas


def test_ordem_de_execucao_nao_depende_do_hash_seed():
    """A ordem entre campos independentes segue o modelo em qualquer processo."""

    codigo = (
        "from pydantic import BaseModel\n"
        "from dataframeit.conditional import get_field_execution_order\n"
        "class M(BaseModel):\n"
        "    zeta: str\n    alfa: str\n    meio: str\n    beta: str\n"
        "print(get_field_execution_order(M, {})[0])\n"
    )
    processos = [
        subprocess.Popen(  # noqa: S603 (roda o próprio interpretador com código fixo do teste)
            [sys.executable, "-c", codigo],
            env={**os.environ, "PYTHONHASHSEED": semente},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for semente in ("0", "1", "2", "3")
    ]
    saidas = set()
    try:
        for processo in processos:
            stdout, stderr = processo.communicate(timeout=60)
            assert processo.returncode == 0, stderr
            saidas.add(stdout.strip())
    finally:
        for processo in processos:
            if processo.poll() is None:
                processo.kill()
                processo.wait(timeout=10)
            if processo.stdout is not None:
                processo.stdout.close()
            if processo.stderr is not None:
                processo.stderr.close()

    assert saidas == {"['zeta', 'alfa', 'meio', 'beta']"}


_RESPOSTA_PF = {
    "data": {"tipo": "pf", "cpf": "123", "cnpj": None, "razao_social": None},
    "usage": None,
}


class TestCondicaoForaDoModoPorCampo:
    """`condition` e `depends_on` só são aplicados com search_per_field=True."""

    @pytest.mark.parametrize(
        "opcoes_busca",
        [
            {},
            {"use_search": True, "search_per_field": False},
        ],
    )
    def test_condition_sem_search_per_field_levanta_erro(self, opcoes_busca):

        with (
            patch("dataframeit.core.validate_provider_dependencies"),
            patch("dataframeit.core.validate_search_dependencies"),
            patch("dataframeit.core.call_langchain", return_value=_RESPOSTA_PF) as call_langchain,
            patch("dataframeit.agent.call_agent", return_value=_RESPOSTA_PF) as call_agent,
            pytest.raises(ValueError, match="search_per_field=True"),
        ):
            dataframeit(
                pd.DataFrame({"texto": ["x"]}),
                questions=ModeloPessoaCondicional,
                prompt="Analise {texto}",
                **opcoes_busca,
            )
        call_langchain.assert_not_called()
        call_agent.assert_not_called()

    def test_depends_on_sem_search_per_field_levanta_erro(self):

        class ModeloDependsOn(BaseModel):
            a: str
            b: str = Field(json_schema_extra={"depends_on": ["a"]})

        with (
            patch("dataframeit.core.validate_provider_dependencies"),
            patch(
                "dataframeit.core.call_langchain",
                return_value={"data": {"a": "1", "b": "2"}, "usage": None},
            ) as call_langchain,
            pytest.raises(ValueError, match="depends_on"),
        ):
            dataframeit(
                pd.DataFrame({"texto": ["x"]}),
                questions=ModeloDependsOn,
                prompt="Analise {texto}",
            )
        call_langchain.assert_not_called()


# =============================================================================
# Condições pela API pública, no modo por campo
# =============================================================================


def _executar_por_campo(modelo, valores):
    """Roda dataframeit por campo com call_agent falso; devolve a linha e os campos pedidos."""
    chamadas = []
    with (
        patch("dataframeit.core.validate_provider_dependencies"),
        patch("dataframeit.core.validate_search_dependencies"),
        patch("dataframeit.agent.call_agent", side_effect=_call_agent_falso(valores, chamadas)),
    ):
        resultado = dataframeit(
            pd.DataFrame({"texto": ["x"]}),
            questions=modelo,
            prompt="Analise {texto}",
            use_search=True,
            search_per_field=True,
            track_tokens=False,
        )
    return resultado.iloc[0], chamadas


class TestCondicaoPelaApi:
    def test_condicao_callable_que_levanta_pula_o_campo(self, caplog):
        def condicao_quebrada(dados):
            return dados["inexistente"] == 1

        class Modelo(BaseModel):
            tipo: str
            detalhe: str | None = Field(
                None, json_schema_extra=field_condition(condicao_quebrada, depends_on=["tipo"])
            )

        with caplog.at_level(logging.WARNING, logger="dataframeit.conditional"):
            linha, chamadas = _executar_por_campo(Modelo, {"tipo": "pf", "detalhe": "x"})

        assert chamadas == [["tipo"]]
        assert linha["detalhe"] is None
        assert "Erro ao avaliar condição callable para campo 'detalhe'" in caplog.text

    def test_caminho_que_atravessa_uma_lista_e_recusado_antes_de_processar(self):
        """'pedidos.nome' não se resolve numa lista: a condição seria sempre falsa."""

        class Pedido(BaseModel):
            nome: str

        class Modelo(BaseModel):
            pedidos: list[Pedido]
            observacao: str | None = Field(
                None,
                json_schema_extra={"condition": {"field": "pedidos.nome", "exists": True}},
            )

        mensagem = "Campo 'observacao' depende de campos inexistentes: ['pedidos.nome']"
        with pytest.raises(ValueError, match=f"^{re.escape(mensagem)}$"):
            _executar_por_campo(Modelo, {"pedidos": [{"nome": "dipirona"}], "observacao": "x"})

    def test_depends_on_em_texto_vale_como_lista_de_um_campo(self):
        """Com depends_on='tipo', 'detalhe' espera 'tipo', mesmo declarado antes dele."""

        # Dict escrito à mão: field_condition guardaria o texto já convertido em lista.
        configuracao: dict[str, Any] = {
            "condition": lambda dados: dados.get("tipo") == "pj",
            "depends_on": "tipo",
        }

        class Modelo(BaseModel):
            detalhe: str | None = Field(None, json_schema_extra=configuracao)
            tipo: str

        linha, chamadas = _executar_por_campo(Modelo, {"tipo": "pj", "detalhe": "x"})

        assert chamadas == [["tipo"], ["detalhe"]]
        assert linha["detalhe"] == "x"

    def test_depends_on_em_tupla_vale_como_lista(self, caplog):
        """A tupla de nomes ordena o campo e não dispara o aviso de depends_on ausente."""

        # Dict escrito à mão: field_condition guardaria a tupla já convertida em lista.
        configuracao: dict[str, Any] = {
            "condition": lambda dados: dados.get("tipo") == "pj",
            "depends_on": ("tipo",),
        }

        class Modelo(BaseModel):
            detalhe: str | None = Field(None, json_schema_extra=configuracao)
            tipo: str

        with caplog.at_level(logging.WARNING, logger="dataframeit.conditional"):
            linha, chamadas = _executar_por_campo(Modelo, {"tipo": "pj", "detalhe": "x"})

        assert chamadas == [["tipo"], ["detalhe"]]
        assert linha["detalhe"] == "x"
        assert "depends_on" not in caplog.text

    def test_depends_on_em_tupla_se_une_a_condicao_em_dict(self):
        config: FieldConfig = {
            "condition": {"field": "tipo", "equals": "pf"},
            "depends_on": ("cnpj",),
        }

        _, dependencias = get_field_execution_order(ModeloPessoaCondicional, {"cpf": config})

        assert dependencias["cpf"] == ["cnpj", "tipo"]

    def test_depends_on_em_tupla_sem_condicao_avisa_que_e_ignorado(self, caplog):
        with caplog.at_level(logging.WARNING, logger="dataframeit.conditional"):
            _, dependencias = get_field_execution_order(
                ModeloPessoaCondicional, {"cpf": {"depends_on": ("tipo",)}}
            )

        assert dependencias["cpf"] == []
        assert "Campo 'cpf' tem 'depends_on' mas não tem 'condition'" in caplog.text

    @pytest.mark.parametrize("depends_on", [5, {"tipo"}, {"tipo": 1}, ["tipo", 1], ("tipo", None)])
    def test_depends_on_de_forma_nao_aceita_levanta_erro(self, depends_on):
        config: FieldConfig = {"condition": lambda dados: True, "depends_on": depends_on}

        with pytest.raises(ValueError, match=r"Campo 'cpf'.*'depends_on'.*lista ou tupla"):
            get_field_execution_order(ModeloPessoaCondicional, {"cpf": config})

    def test_depends_on_em_texto_vazio_e_campo_inexistente(self):
        config: FieldConfig = {"condition": lambda dados: True, "depends_on": ""}

        with pytest.raises(ValueError, match=r"Campo 'cpf' depende de campos inexistentes: \[''\]"):
            get_field_execution_order(ModeloPessoaCondicional, {"cpf": config})

    def test_depends_on_de_forma_nao_aceita_falha_antes_de_processar(self):
        # O set é a forma recusada que o teste exercita, e field_condition já o recusaria.
        configuracao: dict[str, Any] = {"condition": lambda dados: True, "depends_on": {"tipo"}}

        class Modelo(BaseModel):
            tipo: str
            detalhe: str | None = Field(None, json_schema_extra=configuracao)

        with (
            patch("dataframeit.core.validate_provider_dependencies"),
            patch("dataframeit.core.validate_search_dependencies"),
            patch("dataframeit.agent.call_agent") as call_agent,
            pytest.raises(ValueError, match="Campo 'detalhe'"),
        ):
            dataframeit(
                pd.DataFrame({"texto": ["x"]}),
                questions=Modelo,
                prompt="Analise {texto}",
                use_search=True,
                search_per_field=True,
            )
        call_agent.assert_not_called()

    @pytest.mark.parametrize(
        "condicao",
        [
            {},
            {"equals": "pj"},
            {"field": 5, "equals": 1},
            {"field": "tipo"},
            {"field": "tipo", "in": 5},
            {"field": "tipo", "not_in": "pfj"},
            "tipo",
        ],
    )
    def test_condicao_de_forma_nao_aceita_falha_antes_de_processar(self, condicao):
        class Modelo(BaseModel):
            tipo: str
            detalhe: str | None = Field(None, json_schema_extra={"condition": condicao})

        with (
            patch("dataframeit.core.validate_provider_dependencies"),
            patch("dataframeit.core.validate_search_dependencies"),
            patch("dataframeit.agent.call_agent") as call_agent,
            pytest.raises(ValueError, match="Campo 'detalhe' tem 'condition'"),
        ):
            dataframeit(
                pd.DataFrame({"texto": ["x"]}),
                questions=Modelo,
                prompt="Analise {texto}",
                use_search=True,
                search_per_field=True,
            )
        call_agent.assert_not_called()


def test_modelo_auto_referente_e_validado_sem_laco():
    """A validação percorre os campos aninhados e para ao reencontrar o próprio modelo."""

    class No(BaseModel):
        nome: str
        filhos: list["No"] = []

    with (
        patch("dataframeit.core.validate_provider_dependencies"),
        patch(
            "dataframeit.core.call_langchain",
            return_value={"data": {"nome": "raiz", "filhos": []}, "usage": None},
        ),
    ):
        resultado = dataframeit(
            pd.DataFrame({"texto": ["x"]}), questions=No, prompt="{texto}", track_tokens=False
        )

    assert resultado["nome"].tolist() == ["raiz"]


# =============================================================================
# Mensagens de log e unidades de execução por grupo
# =============================================================================


def _mensagens(caplog):
    return [
        (registro.levelname, registro.getMessage())
        for registro in caplog.records
        if registro.name == "dataframeit.conditional"
    ]


def _falha(_dados):
    msg = "boom"
    raise RuntimeError(msg)


@pytest.mark.parametrize(
    ("condicao", "mensagem"),
    [
        (_falha, "Erro ao avaliar condição callable para campo 'x': RuntimeError: boom"),
        ({"equals": 1}, "Condição para campo 'x' não tem 'field' definido"),
        (
            {"field": "tipo"},
            (
                "Condição para campo 'x' não tem operador válido "
                "(equals, not_equals, in, not_in, exists)"
            ),
        ),
        ("tipo", "Condição para campo 'x' tem tipo inválido: <class 'str'>"),
    ],
)
def test_condicao_invalida_avisa_com_a_mensagem_exata(caplog, condicao, mensagem):
    with caplog.at_level(logging.DEBUG, logger="dataframeit.conditional"):
        assert evaluate_condition(condicao, {"tipo": "pf"}, "x") is False

    assert _mensagens(caplog) == [("WARNING", mensagem)]


@pytest.mark.parametrize(
    ("condicao", "mensagem"),
    [
        ({"field": "tipo", "equals": "pf"}, "Campo 'x': tipo=pf == pf -> True"),
        ({"field": "tipo", "exists": True}, "Campo 'x': tipo exists=True == True -> True"),
    ],
)
def test_condicao_avaliada_registra_a_comparacao_em_debug(caplog, condicao, mensagem):
    with caplog.at_level(logging.DEBUG, logger="dataframeit.conditional"):
        assert evaluate_condition(condicao, {"tipo": "pf"}, "x") is True

    assert _mensagens(caplog) == [("DEBUG", mensagem)]


@pytest.mark.parametrize(("tipo", "pulado"), [("pj", True), ("pf", False)])
def test_campo_pulado_registra_em_info_so_quando_pula(caplog, tipo, pulado):
    config: FieldConfig = {"condition": {"field": "tipo", "equals": "pf"}}

    with caplog.at_level(logging.INFO, logger="dataframeit.conditional"):
        assert should_skip_field("x", config, {"tipo": tipo}) is pulado

    esperado = [("INFO", "Campo 'x' pulado (condição não satisfeita)")] if pulado else []
    assert _mensagens(caplog) == esperado


@pytest.mark.parametrize(
    ("config", "mensagem"),
    [
        (
            {"depends_on": ["tipo"]},
            (
                "Campo 'cpf' tem 'depends_on' mas não tem 'condition': depends_on será "
                "ignorado (sem condition, ordem não afeta o resultado)."
            ),
        ),
        (
            {"condition": lambda dados: True},
            (
                "Campo 'cpf' tem 'condition' callable sem 'depends_on': a ordem de execução "
                "não é garantida. Declare 'depends_on' com os campos lidos pela função."
            ),
        ),
    ],
)
def test_depends_on_ignorado_ou_ausente_avisa_com_a_mensagem_exata(caplog, config, mensagem):
    with caplog.at_level(logging.WARNING, logger="dataframeit.conditional"):
        get_field_execution_order(ModeloPessoaCondicional, {"cpf": config})

    assert _mensagens(caplog) == [("WARNING", mensagem)]


@pytest.mark.parametrize(
    ("condicao", "mensagem"),
    [
        (
            "tipo",
            (
                "Campo 'cpf' tem 'condition' 'tipo': use um dict com 'field' e um operador, "
                "ou uma função que recebe os campos já preenchidos"
            ),
        ),
        (
            {"equals": "pf"},
            (
                "Campo 'cpf' tem 'condition' {'equals': 'pf'}: 'field' deve ser o nome de um "
                "campo em texto"
            ),
        ),
        (
            {"field": 5, "equals": 1},
            (
                "Campo 'cpf' tem 'condition' {'field': 5, 'equals': 1}: 'field' deve ser o "
                "nome de um campo em texto"
            ),
        ),
        (
            {"field": "tipo"},
            (
                "Campo 'cpf' tem 'condition' {'field': 'tipo'}: falta um operador, um de "
                "equals, not_equals, in, not_in, exists"
            ),
        ),
        (
            {"field": "tipo", "in": 5},
            (
                "Campo 'cpf' tem 'condition' {'field': 'tipo', 'in': 5}: 'in' deve ser uma "
                "lista, tupla, set ou frozenset dos valores aceitos"
            ),
        ),
        (
            {"field": "tipo", "not_in": "pfj"},
            (
                "Campo 'cpf' tem 'condition' {'field': 'tipo', 'not_in': 'pfj'}: 'not_in' "
                "deve ser uma lista, tupla, set ou frozenset dos valores aceitos"
            ),
        ),
        (
            {"field": "tipo", "equals": "pf", "in": "pf"},
            (
                "Campo 'cpf' tem 'condition' {'field': 'tipo', 'equals': 'pf', 'in': 'pf'}: "
                "'in' deve ser uma lista, tupla, set ou frozenset dos valores aceitos"
            ),
        ),
    ],
)
def test_condicao_de_forma_nao_aceita_tem_a_mensagem_exata(condicao, mensagem):
    with pytest.raises(ValueError, match=f"^{re.escape(mensagem)}$"):
        get_field_execution_order(ModeloPessoaCondicional, {"cpf": {"condition": condicao}})


@pytest.mark.parametrize("operador", ["in", "not_in"])
@pytest.mark.parametrize(
    "operando", [["pf", "pj"], ("pf", "pj"), {"pf", "pj"}, frozenset({"pf", "pj"})]
)
def test_operando_de_in_e_not_in_aceita_colecao(operador, operando):
    condicao = {"field": "tipo", operador: operando}

    _, dependencias = get_field_execution_order(
        ModeloPessoaCondicional, {"cpf": {"condition": condicao}}
    )

    assert dependencias["cpf"] == ["tipo"]
    assert evaluate_condition(condicao, {"tipo": "pf"}, "cpf") is (operador == "in")


def test_condicao_vazia_pula_o_campo_como_evaluate_condition():
    """O dict vazio é condição sem 'field': falsa nas duas funções."""
    assert evaluate_condition({}, {"tipo": "pf"}, "cpf") is False
    assert should_skip_field("cpf", {"condition": {}}, {"tipo": "pf"}) is True


def test_depends_on_de_forma_nao_aceita_tem_a_mensagem_exata():
    config: FieldConfig = {"condition": lambda dados: True, "depends_on": 5}

    mensagem = (
        "Campo 'cpf' tem 'depends_on' 5: use o nome de um campo em texto, "
        "ou uma lista ou tupla de nomes"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(mensagem)}$"):
        get_field_execution_order(ModeloPessoaCondicional, {"cpf": config})


class _Endereco(BaseModel):
    cidade: str


class _ModeloComGrupo(BaseModel):
    endereco: _Endereco
    tipo: str
    taxa: str | None = None


def test_unidade_por_grupo_depende_do_campo_raiz_de_um_caminho_aninhado():
    grupos = {"g": SearchGroupConfig(fields=["tipo", "taxa"])}

    _, unidade_do_campo, dependencias = get_group_execution_units(
        _ModeloComGrupo, grupos, {"endereco": [], "tipo": [], "taxa": ["endereco.cidade"]}
    )

    assert dependencias[unidade_do_campo["taxa"]] == [unidade_do_campo["endereco"]]


def test_ciclo_entre_grupo_e_campo_nomeia_cada_unidade():
    grupos = {"g": SearchGroupConfig(fields=["tipo", "taxa"])}
    dependencias = {"endereco": ["taxa"], "tipo": [], "taxa": ["endereco"]}

    mensagem = "Dependências circulares entre grupos e campos: grupo 'g' -> 'endereco' -> grupo 'g'"
    with pytest.raises(ValueError, match=f"^{re.escape(mensagem)}$"):
        get_group_execution_units(_ModeloComGrupo, grupos, dependencias)


def _tipo_pj(dados):
    return dados.get("tipo") == "pj"


def test_field_condition_devolve_o_dict_que_o_motor_le():
    extra = field_condition(_tipo_pj, depends_on=["tipo"])

    assert extra == {"condition": _tipo_pj, "depends_on": ["tipo"]}
    _, dependencias = get_field_execution_order(
        ModeloPessoaCondicional, {"cpf": _get_field_config(extra)}
    )
    assert dependencias["cpf"] == ["tipo"]


@pytest.mark.parametrize("depends_on", ["tipo", ("tipo",), ["tipo"]])
def test_field_condition_guarda_depends_on_como_lista(depends_on):
    assert field_condition(_tipo_pj, depends_on=depends_on)["depends_on"] == ["tipo"]


def test_field_condition_aceita_outras_chaves_desempacotado():
    extra = {**field_condition(_tipo_pj, depends_on="tipo"), "search_depth": "advanced"}

    assert extra == {"condition": _tipo_pj, "depends_on": ["tipo"], "search_depth": "advanced"}


@pytest.mark.parametrize("condicao", [{"field": "tipo", "equals": "pj"}, "tipo", None])
def test_field_condition_recusa_condicao_que_nao_e_funcao(condicao):
    with pytest.raises(ValueError, match="a condição deve ser uma função"):
        field_condition(condicao, depends_on="tipo")


@pytest.mark.parametrize("depends_on", [[], (), "", {"tipo"}, None])
def test_field_condition_recusa_depends_on_vazio_ou_de_outra_forma(depends_on):
    with pytest.raises(ValueError, match="declare os campos lidos pela condição"):
        field_condition(_tipo_pj, depends_on=depends_on)


# =============================================================================
# Caminho aninhado conferido inteiro contra o modelo
# =============================================================================


class _EnderecoDeEntrega(BaseModel):
    cidade: str
    uf: str | None = None


class _Filial(BaseModel):
    endereco: _EnderecoDeEntrega


def _sempre(_dados):
    return True


def _entrega(anotacao, configuracao):
    return create_model(
        "Entrega",
        endereco=(anotacao, None),
        taxa=(Optional[float], Field(None, json_schema_extra=configuracao)),
    )


_SUBMODELOS_DE_ENDERECO = [
    _EnderecoDeEntrega,
    Optional[_EnderecoDeEntrega],
    Optional[Annotated[_EnderecoDeEntrega, "endereço"]],
    Union[_EnderecoDeEntrega, _Filial],
    # A união dentro do `Annotated` dentro do Optional é aberta também.
    Optional[Annotated[Union[_EnderecoDeEntrega, _Filial], Field(description="endereço")]],
]


@pytest.mark.parametrize("anotacao", _SUBMODELOS_DE_ENDERECO)
@pytest.mark.parametrize(
    "configuracao",
    [
        {"condition": {"field": "endereco.cidadee", "equals": "SP"}},
        field_condition(_sempre, depends_on="endereco.cidadee"),
    ],
    ids=["condicao_dict", "depends_on"],
)
def test_caminho_aninhado_com_campo_inexistente_e_recusado(anotacao, configuracao):
    """O erro de digitação depois da raiz é recusado como a raiz inexistente."""
    modelo = _entrega(anotacao, configuracao)

    mensagem = "Campo 'taxa' depende de campos inexistentes: ['endereco.cidadee']"
    with pytest.raises(ValueError, match=f"^{re.escape(mensagem)}$"):
        get_field_execution_order(modelo, {"taxa": configuracao})


@pytest.mark.parametrize(
    ("anotacao", "caminho"),
    [
        (_EnderecoDeEntrega, "endereco.cidade"),
        (Optional[Annotated[_EnderecoDeEntrega, "endereço"]], "endereco.uf"),
        # O segmento vale quando é campo de um dos modelos da união.
        (Union[_EnderecoDeEntrega, _Filial], "endereco.endereco.cidade"),
        # Sem campos declarados para conferir, o resto do caminho é aceito.
        (dict[str, str], "endereco.cidade"),
        (Any, "endereco.cidade.nome"),
        (Union[_EnderecoDeEntrega, dict[str, str]], "endereco.bairro"),
        # O texto e a coleção da união não têm chave, e o caminho segue pelo modelo.
        (Union[_EnderecoDeEntrega, str], "endereco.cidade"),
        (Union[_EnderecoDeEntrega, list[_Filial]], "endereco.cidade"),
        (Union[_EnderecoDeEntrega, typing.Sequence[_EnderecoDeEntrega]], "endereco.cidade"),
        (Union[_EnderecoDeEntrega, set[str]], "endereco.cidade"),
    ],
)
def test_caminho_aninhado_que_existe_no_modelo_e_aceito(anotacao, caminho):
    configuracao = {"condition": {"field": caminho, "equals": "SP"}}

    _, dependencias = get_field_execution_order(
        _entrega(anotacao, configuracao), {"taxa": _get_field_config(configuracao)}
    )

    assert dependencias["taxa"] == ["endereco"]


@pytest.mark.parametrize(
    ("anotacao", "caminho"),
    [
        (list[_EnderecoDeEntrega], "endereco.cidade"),
        (list[_EnderecoDeEntrega], "endereco.cidadee"),
        (list[_EnderecoDeEntrega], "endereco.0.cidade"),
        (Optional[list[_EnderecoDeEntrega]], "endereco.cidade"),
        (tuple[_EnderecoDeEntrega, ...], "endereco.0.cidade"),
        (list[str], "endereco.0"),
        (list, "endereco.cidade"),
        (Union[_Filial, list[_EnderecoDeEntrega]], "endereco.cidade"),
        (tuple[_EnderecoDeEntrega, str], "endereco.0.cidade"),
        (tuple[_EnderecoDeEntrega, str], "endereco.cidade"),
        (list[Union[_EnderecoDeEntrega, _Filial]], "endereco.cidade"),
        # As outras coleções também, com e sem `typing`.
        (typing.Sequence[_EnderecoDeEntrega], "endereco.cidade"),
        (typing.Sequence[_EnderecoDeEntrega], "endereco.0.cidade"),
        (collections.abc.Sequence[_EnderecoDeEntrega], "endereco.cidade"),
        (typing.Iterable[_EnderecoDeEntrega], "endereco.cidade"),
        (collections.abc.Iterable[_EnderecoDeEntrega], "endereco.cidade"),
        (collections.deque[_EnderecoDeEntrega], "endereco.cidade"),
        (set[str], "endereco.x"),
        (frozenset[str], "endereco.x"),
        # Na união, a coleção não abre o resto do caminho para o erro de digitação.
        (Union[_EnderecoDeEntrega, typing.Sequence[_EnderecoDeEntrega]], "endereco.cidadee"),
        (Union[_EnderecoDeEntrega, set[str]], "endereco.cidadee"),
    ],
)
def test_caminho_que_atravessa_colecao_e_recusado(anotacao, caminho):
    """`get_nested_value` só segue dict: o caminho dentro da coleção nunca teria valor.

    Nem o campo do item, como `endereco.cidade` com `list[Endereco]`, nem o
    índice, como `endereco.0.cidade`, são seguidos na avaliação, e a condição
    seria sempre falsa. Vale para lista, tupla, set, deque, `Sequence` e
    `Iterable`.
    """
    configuracao = {"condition": {"field": caminho, "exists": True}}

    mensagem = f"Campo 'taxa' depende de campos inexistentes: ['{caminho}']"
    with pytest.raises(ValueError, match=f"^{re.escape(mensagem)}$"):
        get_field_execution_order(
            _entrega(anotacao, configuracao), {"taxa": _get_field_config(configuracao)}
        )


class _DocumentoPF(BaseModel):
    cpf: str


class _DocumentoPJ(BaseModel):
    cnpj: str


class _PessoaFisica(BaseModel):
    documento: _DocumentoPF


class _PessoaJuridica(BaseModel):
    documento: _DocumentoPJ


@pytest.mark.parametrize(
    ("caminho", "existe"),
    [
        ("endereco.documento.cpf", True),
        ("endereco.documento.cnpj", True),
        ("endereco.documento.rg", False),
    ],
)
def test_caminho_segue_todos_os_modelos_da_uniao_que_tem_o_segmento(caminho, existe):
    """Os dois modelos têm `documento`, de submodelos diferentes.

    O caminho vale quando algum dos ramos chega ao fim, e não só o do primeiro
    modelo que tem o segmento.
    """
    configuracao = {"condition": {"field": caminho, "exists": True}}
    modelo = _entrega(Union[_PessoaFisica, _PessoaJuridica], configuracao)

    if existe:
        _, dependencias = get_field_execution_order(
            modelo, {"taxa": _get_field_config(configuracao)}
        )
        assert dependencias["taxa"] == ["endereco"]
    else:
        mensagem = f"Campo 'taxa' depende de campos inexistentes: ['{caminho}']"
        with pytest.raises(ValueError, match=f"^{re.escape(mensagem)}$"):
            get_field_execution_order(modelo, {"taxa": _get_field_config(configuracao)})


class _Situacao(Enum):
    ATIVA = "ativa"


class _Cadastro(BaseModel):
    cidade: str
    numero: int
    area: float | None = None
    ativo: bool = True
    situacao: _Situacao = _Situacao.ATIVA
    porte: Literal["pequeno", "grande"] = "pequeno"
    rotulo: Annotated[str, "rótulo"] = ""
    codigo: str | int = ""
    inicio: dt.date | None = None
    bruto: bytes = b""
    fase: complex = 0j
    preco: Decimal | None = None
    hora: dt.time | None = None
    prazo: dt.timedelta | None = None


@pytest.mark.parametrize(
    "caminho",
    [
        "endereco.cidade.nome",
        "endereco.numero.x",
        "endereco.area.valor",
        "endereco.ativo.x",
        "endereco.situacao.value",
        "endereco.porte.x",
        "endereco.rotulo.x",
        "endereco.codigo.x",
        "endereco.inicio.year",
        "endereco.bruto.x",
        "endereco.fase.real",
        "endereco.preco.x",
        "endereco.hora.hour",
        "endereco.prazo.days",
        "nome.primeiro",
    ],
)
def test_caminho_depois_de_campo_escalar_e_recusado(caminho):
    """O valor que só pode ser escalar não tem chave: o resto do caminho nunca teria valor."""
    configuracao: JsonDict = {"condition": {"field": caminho, "exists": True}}
    modelo = create_model(
        "Entrega",
        endereco=(_Cadastro, None),
        nome=(str, ""),
        taxa=(Optional[float], Field(None, json_schema_extra=configuracao)),
    )

    mensagem = f"Campo 'taxa' depende de campos inexistentes: ['{caminho}']"
    with pytest.raises(ValueError, match=f"^{re.escape(mensagem)}$"):
        get_field_execution_order(modelo, {"taxa": _get_field_config(configuracao)})


def test_caminho_que_so_o_texto_da_uniao_poderia_ter_e_recusado():
    configuracao = {"condition": {"field": "endereco.cidadee", "exists": True}}
    modelo = _entrega(Union[_EnderecoDeEntrega, str], configuracao)

    with pytest.raises(ValueError, match=re.escape("inexistentes: ['endereco.cidadee']")):
        get_field_execution_order(modelo, {"taxa": _get_field_config(configuracao)})


def test_caminho_aninhado_inexistente_falha_antes_de_processar():
    modelo = _entrega(
        _EnderecoDeEntrega, {"condition": {"field": "endereco.cidadee", "equals": "SP"}}
    )

    with (
        patch("dataframeit.core.validate_provider_dependencies"),
        patch("dataframeit.core.validate_search_dependencies"),
        patch("dataframeit.agent.call_agent") as call_agent,
        pytest.raises(ValueError, match=re.escape("inexistentes: ['endereco.cidadee']")),
    ):
        dataframeit(
            pd.DataFrame({"texto": ["x"]}),
            questions=modelo,
            prompt="Analise {texto}",
            use_search=True,
            search_per_field=True,
        )
    call_agent.assert_not_called()


# =============================================================================
# Condição sobre campo Enum: a execução e a retomada comparam pelo valor
# =============================================================================


class _Tipo(Enum):
    PF = "pf"
    PJ = "pj"


# Cada condição com o resultado esperado para tipo 'pf', com o operando escrito
# como valor e como membro do Enum.
_CONDICOES_SOBRE_ENUM = [
    ({"field": "tipo", "equals": "pf"}, True),
    ({"field": "tipo", "equals": _Tipo.PF}, True),
    ({"field": "tipo", "equals": "pj"}, False),
    ({"field": "tipo", "not_equals": "pf"}, False),
    ({"field": "tipo", "not_equals": _Tipo.PJ}, True),
    ({"field": "tipo", "in": ["pf", "pj"]}, True),
    ({"field": "tipo", "in": {_Tipo.PF}}, True),
    ({"field": "tipo", "not_in": ("pf",)}, False),
    ({"field": "tipo", "not_in": frozenset({_Tipo.PJ})}, True),
]


@pytest.mark.parametrize(("condicao", "verdadeira"), _CONDICOES_SOBRE_ENUM)
def test_condicao_sobre_enum_na_execucao_compara_o_valor_do_membro(condicao, verdadeira):
    """O call_agent devolve o model_dump da resposta, que guarda o membro do Enum."""

    class Pessoa(BaseModel):
        tipo: _Tipo
        cpf: str | None = Field(None, json_schema_extra={"condition": condicao})

    linha, chamadas = _executar_por_campo(Pessoa, Pessoa(tipo="pf", cpf="111").model_dump())

    assert chamadas == ([["tipo"], ["cpf"]] if verdadeira else [["tipo"]])
    assert linha["cpf"] == ("111" if verdadeira else None)


@pytest.mark.parametrize("tipo_relido", ["pf", _Tipo.PF], ids=["texto", "membro"])
@pytest.mark.parametrize(("condicao", "verdadeira"), _CONDICOES_SOBRE_ENUM)
def test_condicao_sobre_enum_na_retomada_da_o_resultado_da_execucao(
    condicao, verdadeira, tipo_relido
):
    """O checkpoint relido traz o Enum como texto, e a saída em memória, como membro.

    Com a condição verdadeira, o cpf obrigatório ausente é acusado; com a falsa,
    ele foi pulado, e a linha passa.
    """

    class Pessoa(BaseModel):
        tipo: _Tipo
        cpf: str = Field(json_schema_extra={"condition": condicao})

    df = pd.DataFrame({"tipo": [tipo_relido], "cpf": [None], "_dataframeit_status": ["processed"]})

    incompativeis, _ = _validate_processed_rows(df, "_dataframeit_status", Pessoa, set())

    assert incompativeis == (["cpf"] if verdadeira else [])


# =============================================================================
# Condição sobre coleção de Enum: lista, tupla e conjunto comparam pelo valor
# =============================================================================


# Cada valor do campo na execução, como o model_dump o entrega, ao lado do que a
# retomada relê do checkpoint para o mesmo campo. A tupla e o conjunto voltam
# como lista, e o conjunto na ordem em que o checkpoint o grava.
_COLECOES_DE_ENUM = [
    pytest.param([_Tipo.PF], ["pf"], id="lista"),
    pytest.param((_Tipo.PF,), ["pf"], id="tupla"),
    pytest.param({_Tipo.PF}, ["pf"], id="conjunto"),
    pytest.param(frozenset({_Tipo.PJ, _Tipo.PF}), ["pf", "pj"], id="frozenset"),
    pytest.param([_Tipo.PJ, _Tipo.PF], ["pj", "pf"], id="lista-em-ordem"),
    pytest.param([], [], id="lista-vazia"),
    pytest.param(set(), [], id="conjunto-vazio"),
    pytest.param([_Tipo.PF, "outro", 3, None], ["pf", "outro", 3, None], id="misto"),
    pytest.param([{"tipo": _Tipo.PF}], [{"tipo": "pf"}], id="lista-de-submodelo"),
    pytest.param(collections.deque([_Tipo.PF]), ["pf"], id="deque"),
    pytest.param(("a", "b"), ["a", "b"], id="tupla-sem-enum"),
]

# Operandos que dizem o mesmo que o valor relido, escritos com valor, com membro
# e em outras formas de coleção.
_OPERANDOS_IGUAIS = [
    pytest.param(lambda relido: relido, id="valor"),
    pytest.param(tuple, id="tupla-de-valor"),
    pytest.param(
        lambda relido: [_Tipo(item) if item in ("pf", "pj") else item for item in relido],
        id="membro",
    ),
]


@pytest.mark.parametrize("operando", _OPERANDOS_IGUAIS)
@pytest.mark.parametrize(("executado", "relido"), _COLECOES_DE_ENUM)
def test_condicao_sobre_colecao_de_enum_da_o_mesmo_resultado_na_execucao_e_na_retomada(
    executado, relido, operando
):
    """Cada operador dá o mesmo resultado com o valor da execução e com o relido."""
    igual = operando(relido)
    diferente = [*relido, "pj"]
    casos = [
        ({"equals": igual}, True),
        ({"not_equals": igual}, False),
        ({"equals": diferente}, False),
        ({"not_equals": diferente}, True),
        ({"in": [diferente, igual]}, True),
        ({"in": (diferente,)}, False),
        ({"not_in": [igual]}, False),
        ({"not_in": [diferente]}, True),
    ]
    for operador, esperado in casos:
        condicao = {"field": "tipos", **operador}
        for valor in (executado, relido):
            assert evaluate_condition(condicao, {"tipos": valor}, "cpf") is esperado, (
                condicao,
                valor,
            )


def test_conjunto_de_enum_e_igual_ao_conjunto_do_operando_em_qualquer_ordem():
    """O conjunto do campo e o do operando saem na mesma ordem, a do checkpoint."""
    condicao = {"field": "tipos", "equals": {"pj", _Tipo.PF}}

    for valor in ({_Tipo.PJ, _Tipo.PF}, ["pf", "pj"]):
        assert evaluate_condition(condicao, {"tipos": valor}, "cpf") is True


class _ComLista(BaseModel):
    tags: list[_Tipo]
    cpf: str = Field(json_schema_extra={"condition": {"field": "tags", "equals": ["pf"]}})


class _ComTupla(BaseModel):
    tags: tuple[_Tipo, ...]
    cpf: str = Field(json_schema_extra={"condition": {"field": "tags", "equals": ["pf"]}})


class _ComConjunto(BaseModel):
    tags: set[_Tipo]
    cpf: str = Field(json_schema_extra={"condition": {"field": "tags", "in": [["pf"], ["pj"]]}})


class _ComDeque(BaseModel):
    tags: collections.deque[_Tipo]
    cpf: str = Field(json_schema_extra={"condition": {"field": "tags", "equals": ["pf"]}})


class _ItemComTag(BaseModel):
    tag: _Tipo


class _ComListaDeSubmodelo(BaseModel):
    itens: list[_ItemComTag]
    cpf: str = Field(json_schema_extra={"condition": {"field": "itens", "equals": [{"tag": "pf"}]}})


def _rodar_com_parada(modelo, parar_em=None, df=None, **kwargs):
    """Roda dataframeit por campo em `df`, ou em duas linhas; a cota acaba ao chegar em `parar_em`."""
    resposta = {
        "tags": ["pf"],
        "evento": {"data": dt.date(2024, 1, 1), "nome": "x"},
        "eventos": [{"data": dt.date(2024, 1, 1), "nome": "x"}],
        "itens": [{"tag": "pf"}],
        "data": dt.date(2024, 1, 1),
        "datas": [dt.date(2024, 1, 1)],
        "valores": [Decimal("1.5")],
        "valor": Decimal("0.1"),
        "mapa": {1: "a"},
        "cpf": "123",
    }

    def call_agent(text, model, *args, **kw):
        if text == parar_em:
            mensagem = "cota"
            raise ProviderUsageLimitError(mensagem)
        dados = model.model_validate({campo: resposta[campo] for campo in model.model_fields})
        return {"data": dados.model_dump(), "usage": {}}

    with (
        patch("dataframeit.agent.call_agent", side_effect=call_agent),
        patch("dataframeit.core.validate_provider_dependencies"),
        patch("dataframeit.core.validate_search_dependencies"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        return dataframeit(
            pd.DataFrame({"texto": ["a", "b"]}) if df is None else df,
            questions=modelo,
            prompt="{texto}",
            use_search=True,
            search_per_field=True,
            track_tokens=False,
            **kwargs,
        )


@pytest.mark.parametrize("formato", ["csv", "parquet"])
@pytest.mark.parametrize(
    "modelo", [_ComLista, _ComTupla, _ComConjunto, _ComDeque, _ComListaDeSubmodelo]
)
def test_condicao_sobre_colecao_de_enum_extrai_o_campo_na_execucao_e_na_retomada(
    modelo, formato, tmp_path
):
    """O campo condicionado sai na execução direta e a retomada chega ao mesmo cpf."""
    if formato == "parquet":
        pytest.importorskip("pyarrow")
    checkpoint = tmp_path / f"checkpoint.{formato}"

    direta = _rodar_com_parada(modelo)
    _rodar_com_parada(modelo, parar_em="b", checkpoint_path=checkpoint, batch_size=1)
    retomada = _rodar_com_parada(modelo, checkpoint_path=checkpoint, batch_size=1)

    assert direta["cpf"].tolist() == ["123", "123"]
    assert retomada["cpf"].tolist() == ["123", "123"]


class _ComData(BaseModel):
    data: dt.date
    cpf: str = Field(json_schema_extra={"condition": {"field": "data", "equals": "2024-01-01"}})


class _ComListaDeData(BaseModel):
    datas: list[dt.date]
    cpf: str = Field(json_schema_extra={"condition": {"field": "datas", "equals": ["2024-01-01"]}})


class _ComListaDeDecimal(BaseModel):
    valores: list[Decimal]
    cpf: str = Field(json_schema_extra={"condition": {"field": "valores", "equals": ["1.5"]}})


class _ComDictDeChaveInteira(BaseModel):
    mapa: dict[int, str]
    cpf: str = Field(json_schema_extra={"condition": {"field": "mapa", "equals": {"1": "a"}}})


# O operando Decimal não é JsonValue, o tipo que o pydantic declara.
_DIFERENTE_DE_UM_DECIMO: Any = {"field": "valor", "not_equals": Decimal("0.1")}


class _ComDecimal(BaseModel):
    valor: Decimal
    cpf: str = Field(json_schema_extra={"condition": _DIFERENTE_DE_UM_DECIMO})


class _ComCondicaoCallableSobreData(BaseModel):
    data: dt.date
    cpf: str = Field(
        json_schema_extra=field_condition(
            lambda dados: dados["data"] != dt.date(2024, 1, 1), depends_on="data"
        )
    )


@pytest.mark.parametrize("formato", ["csv", "parquet"])
@pytest.mark.parametrize(
    "modelo",
    [
        _ComData,
        _ComListaDeData,
        _ComListaDeDecimal,
        _ComDecimal,
        _ComDictDeChaveInteira,
        _ComCondicaoCallableSobreData,
    ],
)
def test_condicao_sobre_valor_gravado_como_texto_pula_o_campo_na_execucao_e_na_retomada(
    modelo, formato, tmp_path
):
    """A data, o Decimal e a chave inteira chegam à condição no tipo do campo nos dois caminhos.

    O checkpoint os grava como texto. Na execução, a condição é falsa e o cpf
    fica None; relido, o valor passa pelo modelo do campo antes da condição, e
    a retomada também pula o cpf, sem acusar a linha nem restaurar texto vazio.
    """
    if formato == "parquet":
        pytest.importorskip("pyarrow")
    checkpoint = tmp_path / f"checkpoint.{formato}"

    direta = _rodar_com_parada(modelo)
    _rodar_com_parada(modelo, parar_em="b", checkpoint_path=checkpoint, batch_size=1)
    retomada = _rodar_com_parada(modelo, checkpoint_path=checkpoint, batch_size=1)

    assert direta["cpf"].tolist() == [None, None]
    assert retomada["cpf"].tolist() == [None, None]


class _ComValidadorEExcluido(BaseModel):
    data: dt.date
    tag: Annotated[str, AfterValidator(lambda texto: texto + "!")]
    valor: Decimal
    nota: Annotated[str, BeforeValidator(lambda valor: valor.strip())] = Field("x", exclude=True)


@pytest.mark.parametrize(
    ("campo", "relido", "esperado"),
    [
        ("data", "2024-01-01", dt.date(2024, 1, 1)),
        # O CSV relê o Decimal como float.
        ("valor", 0.1, Decimal("0.1")),
        # O valor que o tipo recusa vai como foi relido.
        ("data", "não é data", "não é data"),
        # O validador que muda o valor a cada passada não roda de novo.
        ("tag", "pf!", "pf!"),
        # O campo com exclude=True é None para a execução, e a célula nem é validada.
        ("nota", 3, None),
        ("data", None, None),
    ],
)
def test_valor_relido_chega_a_condicao_na_forma_da_execucao(campo, relido, esperado):
    """Cada valor relido é convertido à forma em que a execução o passa às condições."""
    assert _executed_form(_ComValidadorEExcluido)(campo, relido) == esperado


class _EventoComValidador(BaseModel):
    data: dt.date
    nome: Annotated[str, AfterValidator(lambda texto: texto + "!")]


class _ComSubmodeloComValidador(BaseModel):
    evento: _EventoComValidador
    cpf: str = Field(
        json_schema_extra={"condition": {"field": "evento.data", "equals": "2024-01-01"}}
    )


class _ComListaDeSubmodeloComValidador(BaseModel):
    eventos: list[_EventoComValidador]
    cpf: str = Field(
        json_schema_extra=field_condition(
            lambda dados: dados["eventos"][0]["data"] != dt.date(2024, 1, 1),
            depends_on="eventos",
        )
    )


@pytest.mark.parametrize("formato", ["csv", "parquet"])
@pytest.mark.parametrize("modelo", [_ComSubmodeloComValidador, _ComListaDeSubmodeloComValidador])
def test_validador_que_muda_o_item_deixa_so_ele_como_relido_na_retomada(modelo, formato, tmp_path):
    """O validador do submodelo muda o nome a cada passada, e a data ao lado volta ao tipo do campo.

    Validado de novo na retomada, o nome muda e fica como foi relido; a data
    gravada como texto chega à condição como date, como na execução, e o cpf
    é pulado nos dois caminhos.
    """
    if formato == "parquet":
        pytest.importorskip("pyarrow")
    checkpoint = tmp_path / f"checkpoint.{formato}"
    campo = next(iter(modelo.model_fields))

    direta = _rodar_com_parada(modelo)
    _rodar_com_parada(modelo, parar_em="b", checkpoint_path=checkpoint, batch_size=1)
    retomada = _rodar_com_parada(modelo, checkpoint_path=checkpoint, batch_size=1)

    assert direta["cpf"].tolist() == [None, None]
    assert retomada["cpf"].tolist() == [None, None]
    assert retomada[campo].tolist() == direta[campo].tolist()


_PRIMEIRO_DE_JANEIRO = dt.date(2024, 1, 1)


@pytest.mark.parametrize(
    ("validado", "relido", "esperado"),
    [
        # A chave int que o checkpoint grava como texto diz o mesmo.
        (
            {1: _PRIMEIRO_DE_JANEIRO, 2: "x!!"},
            {"1": "2024-01-01", "2": "x!"},
            {1: _PRIMEIRO_DE_JANEIRO, 2: "x!"},
        ),
        ((_PRIMEIRO_DE_JANEIRO, "x!!"), ["2024-01-01", "x!"], (_PRIMEIRO_DE_JANEIRO, "x!")),
        # O item int não diz o mesmo que o float relido do JSON.
        ([1, "x!!"], [1.0, "x!"], [1.0, "x!"]),
        # Sem o mesmo formato dos dois lados, a estrutura fica como foi relida.
        ({"a": _PRIMEIRO_DE_JANEIRO}, {"b": "2024-01-01"}, {"b": "2024-01-01"}),
        ([_PRIMEIRO_DE_JANEIRO, "x!!"], ["2024-01-01"], ["2024-01-01"]),
        ({"a": _PRIMEIRO_DE_JANEIRO}, ["2024-01-01"], ["2024-01-01"]),
    ],
)
def test_valor_validado_substitui_o_relido_item_a_item(validado, relido, esperado):
    """Cada item volta validado quando diz o mesmo que o relido."""
    assert _validated_where_same(validado, relido) == esperado


@pytest.mark.parametrize(
    ("tipo", "relido", "operando"),
    [
        (dt.date, "2024-01-01", dt.date(2024, 1, 1)),
        (Decimal, 0.1, Decimal("0.1")),
    ],
)
def test_reprocessamento_passa_a_condicao_o_valor_ja_gravado_no_tipo_do_campo(
    tipo, relido, operando
):
    """No reprocess_columns, o valor relido em outro tipo chega à condição no tipo do campo.

    A linha é recusada pelo cpf ausente com a condição verdadeira, e a célula
    do valor fica como foi relida; a condição do reprocessamento a vê no tipo
    do campo.
    """
    # O operando date ou Decimal não é JsonValue, o tipo que o pydantic declara.
    condicao: Any = {"field": "valor", "equals": operando}
    modelo = create_model(
        "ComOperandoTipado",
        valor=(tipo, ...),
        cpf=(str, Field(json_schema_extra={"condition": condicao})),
    )
    df = pd.DataFrame(
        {
            "texto": ["a"],
            "valor": [relido],
            "cpf": [None],
            "_dataframeit_status": ["processed"],
        }
    )

    resultado = _rodar_com_parada(modelo, df=df, resume=True, reprocess_columns=["cpf"])

    assert resultado["cpf"].tolist() == ["123"]
