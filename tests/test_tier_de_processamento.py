"""``service_tier`` em model_kwargs fora do Azure: envio ao Gemini, espera, retomada e recusa.

O pedido é montado pelos SDKs e respondido no transporte (``pedidos_http``),
sem rede. O envio pelo Azure e a contagem de tokens estão em ``test_azure.py``.
"""

import json

import pandas as pd
import pytest
from auxiliares_de_caixa import ErroHttp, assert_moldura_de_80
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from dataframeit import dataframeit, read_df
from dataframeit.errors import get_friendly_error_message
from dataframeit.llm import LLMConfig, chat_model

CABECALHO_DO_VERTEX = "x-vertex-ai-llm-shared-request-type"


class Resposta(BaseModel):
    campo: str


# =============================================================================
# Gemini: campo do corpo na Gemini API, cabeçalho no Vertex AI
# =============================================================================


def _credenciais():
    from google.oauth2.credentials import Credentials  # noqa: PLC0415

    return Credentials(token="token-falso")  # noqa: S106 (sem rede)


@pytest.mark.parametrize("provider", ["google_genai", "google_vertexai"])
def test_service_tier_chega_ao_gemini(provider, pedidos_http, sem_ambiente_do_google):
    pytest.importorskip("langchain_google_genai")
    enviados = []

    def responde(http, request):
        corpo = json.loads(request.content)
        enviados.append((corpo.get("serviceTier"), request.headers.get(CABECALHO_DO_VERTEX)))
        candidato = {"content": {"role": "model", "parts": [{"text": "oi"}]}}
        return http.Response(200, json={"candidates": [candidato]}, request=request)

    pedidos_http.falha = responde
    vertex = provider == "google_vertexai"
    acesso = {"project": "projeto", "credentials": _credenciais()} if vertex else {}
    config = LLMConfig(
        model="gemini-3.8-flash",
        provider=provider,
        api_key=None if vertex else "chave-falsa",
        max_retries=1,
        base_delay=0.0,
        max_delay=0.0,
        rate_limit_delay=0.0,
        model_kwargs={**acesso, "service_tier": "flex"},
    )

    chat_model(config).invoke([HumanMessage("oi")])

    assert enviados == [(None, "flex") if vertex else ("flex", None)]


# =============================================================================
# Flex sem capacidade: a espera e a retomada no preço normal
# =============================================================================


def test_linha_sem_capacidade_no_flex_e_retomada_no_tier_normal(
    tmp_path, pedidos_http, monkeypatch, sem_ambiente_do_azure
):
    """O 429 do Flex espera o Retry-After, e o checkpoint aceita a troca do tier."""
    pytest.importorskip("langchain_openai")
    tiers = []

    def responde(http, request):
        corpo = json.loads(request.content)
        tier = corpo["service_tier"]
        texto = corpo["messages"][-1]["content"]
        tiers.append((texto, tier))
        if tier == "flex" and texto == "b":
            erro = {"message": "sem capacidade", "code": "flex_unavailable"}
            cabecalhos = {"Retry-After": "300"}
            return http.Response(429, json={"error": erro}, headers=cabecalhos, request=request)
        mensagem = {"role": "assistant", "content": json.dumps({"campo": texto})}
        escolha = {"index": 0, "message": mensagem, "finish_reason": "stop"}
        resposta = {
            "id": "c",
            "object": "chat.completion",
            "created": 1,
            "model": corpo["model"],
            "service_tier": tier,
            "choices": [escolha],
        }
        return http.Response(200, json=resposta, request=request)

    pedidos_http.falha = responde
    esperas = []
    monkeypatch.setattr("dataframeit.errors.time.sleep", esperas.append)
    monkeypatch.setattr("dataframeit.errors.random.uniform", lambda *_: 0)
    checkpoint = tmp_path / "saida.csv"

    def executa(entrada, tier):
        return dataframeit(
            entrada.copy(),
            Resposta,
            "{texto}",
            provider="openai",
            model="meu-deployment",
            api_key="chave-falsa",
            model_kwargs={
                "base_url": "https://meu-recurso.openai.azure.com/openai/v1/",
                "service_tier": tier,
            },
            max_retries=2,
            max_delay=600,
            batch_size=1,
            checkpoint_path=checkpoint,
            track_tokens=False,
        )

    entrada = pd.DataFrame({"texto": ["a", "b"]})
    with (
        pytest.warns(UserWarning, match="LIMITE DE REQUISIÇÕES"),
        pytest.warns(UserWarning, match="Tentativa 1/2"),
    ):
        parcial = executa(entrada, "flex")

    assert parcial["_dataframeit_status"].tolist() == ["processed", "error"]
    assert 300 in esperas
    tiers.clear()

    # A mesma chamada em outro tier retoma o checkpoint, em que as duas linhas têm status.
    assert executa(entrada, "default")["_dataframeit_status"].tolist() == ["processed", "error"]
    assert tiers == []

    df = read_df(checkpoint, Resposta)
    com_erro = df["_dataframeit_status"] == "error"
    df.loc[com_erro, ["_dataframeit_status", "_error_details"]] = None
    completo = executa(df, "default")

    assert completo["campo"].tolist() == ["a", "b"]
    assert tiers == [("b", "default")]


# =============================================================================
# Modelo sem o tier: a caixa do 400
# =============================================================================


@pytest.mark.parametrize("texto", ["Unsupported value: 'service_tier'", "Service tier flex: no"])
def test_400_do_tier_manda_conferir_o_modelo_e_nao_as_credenciais(texto):
    caixa = get_friendly_error_message(ErroHttp(400, texto), "azure_openai")

    assert "TIER DE PROCESSAMENTO RECUSADO" in caixa
    assert texto in caixa
    assert "Global Standard" in caixa
    assert "credenciais" not in caixa
    assert_moldura_de_80(caixa)


@pytest.mark.parametrize(
    ("param", "texto", "do_tier"),
    [
        ("service_tier", "Unsupported value", True),
        # Um campo do modelo Pydantic com o nome do parâmetro.
        ("response_format", "Invalid schema: ('properties', 'service_tier')", False),
        (None, "Unsupported value: 'service_tier'", True),
    ],
)
def test_o_param_do_sdk_decide_a_caixa_do_tier_antes_do_texto(param, texto, do_tier):
    erro = ErroHttp(400, texto)
    vars(erro)["param"] = param

    caixa = get_friendly_error_message(erro, "openai")

    assert ("TIER DE PROCESSAMENTO RECUSADO" in caixa) is do_tier


@pytest.mark.parametrize(("status", "texto"), [(400, "Invalid schema"), (500, "service_tier")])
def test_outros_erros_ficam_fora_da_caixa_do_tier(status, texto):
    assert "TIER" not in get_friendly_error_message(ErroHttp(status, texto), "openai")
