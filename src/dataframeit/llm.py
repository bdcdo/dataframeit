"""Chamadas de LLM via LangChain: configuração, structured output e correção."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
from dataclasses import dataclass, field, replace
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Generic, NoReturn, TypedDict, TypeVar, cast

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, ValidationError
from typing_extensions import override

from .errors import (
    MAX_REJECTED_RULES,
    ProviderRejectedOutputError,
    dump_response,
    retry_with_backoff,
    validation_error_summary,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import LLMResult
    from langchain_core.runnables import Runnable

T = TypeVar("T")


class _BuildOnce(Generic[T]):
    """Constrói o valor na primeira chamada e o reusa nas seguintes.

    A construção acontece na primeira linha processada, e não na entrada do
    backend: um erro de construção, como chave de API ausente, continua sendo
    erro da linha. Falha não fica em cache, então a linha seguinte tenta de
    novo. O lock impede que threads do modo paralelo construam duas vezes.
    """

    def __init__(self, build: Callable[[], T]) -> None:
        self._build = build
        self._lock = threading.Lock()
        self._built = False
        self._value: T | None = None

    def __call__(self) -> T:
        if not self._built:
            with self._lock:
                if not self._built:
                    self._value = self._build()
                    self._built = True
        # Depois de _built, _value guarda o valor construído, do tipo T.
        return cast("T", self._value)


@dataclass
class SearchGroupConfig:
    """Configuração de um grupo de busca.

    Permite agrupar múltiplos campos que compartilham contexto de busca,
    reduzindo chamadas de API redundantes.

    Attributes:
        fields: Lista de nomes dos campos que pertencem a este grupo.
        prompt: Prompt customizado para o grupo. Use {query} para inserir
            o texto de busca. Se None, usa o prompt padrão.
        max_results: Número máximo de resultados por busca (1-20).
            Se None, usa o valor global.
        search_depth: Profundidade da busca ("basic" ou "advanced").
            Se None, usa o valor global.
        max_search_calls: Máximo de buscas por execução do agente do grupo.
            Se None, usa o valor global.
    """

    fields: list[str]
    prompt: str | None = None
    max_results: int | None = None
    search_depth: str | None = None
    max_search_calls: int | None = None


@dataclass
class SearchConfig:
    """Configuração para busca web.

    Suporta múltiplos provedores de busca:
    - tavily: Motor de busca otimizado para IA (default)
    - exa: Motor de busca semântico, mais econômico para alto volume
    """

    enabled: bool = False
    provider: str = "tavily"  # "tavily" ou "exa"
    per_field: bool = False  # Um agente por campo
    max_results: int = 5
    search_depth: str = "basic"  # "basic" ou "advanced" (apenas Tavily)
    # Máximo de buscas por execução do agente; ao atingi-lo, o agente responde
    # com o que já encontrou.
    max_search_calls: int = 10
    groups: dict[str, SearchGroupConfig] | None = None


@dataclass
class LLMConfig:
    """Configuração para chamadas de LLM.

    `model` é None só com providers cujo runtime escolhe o modelo (codex, claude_code,
    antigravity).
    """

    model: str | None
    provider: str
    api_key: str | None
    max_retries: int
    base_delay: float
    max_delay: float
    rate_limit_delay: float
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    search_config: SearchConfig | None = None
    # Chave de roteamento do cache de prompt da OpenAI, a mesma em todas as
    # linhas da execução; preenchida por _provider_backend a partir do modelo,
    # do template e do schema, e por isso fora da comparação.
    prompt_cache_key: str | None = field(default=None, repr=False, compare=False)
    # Modelo LangChain da execução, preenchido por _provider_backend. As cópias
    # com overrides de busca por campo ou grupo herdam o mesmo objeto, então
    # todas as linhas e threads reusam um único cliente.
    shared_chat_model: _BuildOnce[BaseChatModel] | None = field(
        default=None, repr=False, compare=False
    )


def prompt_cache_key(model: str | None, user_prompt: str, pydantic_model: type[BaseModel]) -> str:
    """Chave estável para o mesmo modelo, template e schema.

    A OpenAI usa a chave para mandar ao mesmo servidor as chamadas com o mesmo
    prefixo, o que aumenta o acerto do cache. Template e schema formam o prefixo
    de toda linha, então a chave se repete entre linhas e entre execuções.
    """
    digest = hashlib.sha256(
        "\0".join((model or "", user_prompt, pydantic_model.__qualname__)).encode()
    ).hexdigest()
    return f"dataframeit-{digest[:32]}"


def build_prompt(user_prompt: str, text: str) -> str:
    """Substitui {texto} pelo texto a ser analisado.

    Args:
        user_prompt: Template do prompt (já com {texto} incluído).
        text: Texto a ser processado.

    Returns:
        Prompt formatado pronto para envio ao LLM.
    """
    return user_prompt.replace("{texto}", text)


class Usage(TypedDict, total=False):
    """Uso de uma linha que o backend devolve em `usage`, e que o core soma.

    Os backends LLM informam só os tokens; o de busca soma também as buscas e o
    provider, e o Claude Code, o custo. A chave ausente conta como zero.
    """

    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    total_tokens: int
    reasoning_tokens: int
    search_credits: int
    search_count: int
    search_provider: str
    cost_usd: float


@dataclass(frozen=True)
class _FailedCallUsage:
    error: BaseException
    usage: Usage
    cost_usd: float = 0.0


_failed_call_usage = threading.local()


def _clear_failed_usage() -> None:
    _failed_call_usage.value = None


def _set_failed_usage(error: BaseException, usage: Usage, cost_usd: float = 0.0) -> None:
    """Guarda o gasto no worker, separado de exceções que um SDK pode reutilizar."""
    _failed_call_usage.value = _FailedCallUsage(error, cast("Usage", dict(usage)), cost_usd)


def _take_failed_usage(error: BaseException) -> _FailedCallUsage | None:
    """Lê e limpa apenas o gasto da falha atual neste worker."""
    value = getattr(_failed_call_usage, "value", None)
    _failed_call_usage.value = None
    return value if value is not None and value.error is error else None


# Contadores de tokens, os que toda chamada ao LLM informa e o resumo soma.
_TOKEN_KEYS = (
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "total_tokens",
    "reasoning_tokens",
)
# Os tokens e os contadores de busca, que o uso da linha e o resumo somam.
_USAGE_COUNTERS = (*_TOKEN_KEYS, "search_credits", "search_count")


def _parse_usage_metadata(meta: object) -> Usage:
    """Extrai tokens de um usage_metadata dict ou objeto.

    ``cache_read`` representa tokens lidos do cache. ``cache_creation`` não
    entra nessa métrica porque continua sendo consumo de entrada sem cache.
    """
    if isinstance(meta, dict):
        input_tokens = meta.get("input_tokens", 0)
        output_tokens = meta.get("output_tokens", 0)
        total_tokens = meta.get("total_tokens", 0)
        output_details = meta.get("output_token_details") or {}
        input_details = meta.get("input_token_details") or {}
    else:
        input_tokens = getattr(meta, "input_tokens", 0)
        output_tokens = getattr(meta, "output_tokens", 0)
        total_tokens = getattr(meta, "total_tokens", 0)
        output_details = getattr(meta, "output_token_details", None) or {}
        input_details = getattr(meta, "input_token_details", None) or {}

    if isinstance(output_details, dict):
        reasoning_tokens = output_details.get("reasoning", 0)
    else:
        reasoning_tokens = getattr(output_details, "reasoning", 0)

    if isinstance(input_details, dict):
        cached_input_tokens = input_details.get("cache_read", 0)
    else:
        cached_input_tokens = getattr(input_details, "cache_read", 0)

    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "reasoning_tokens": reasoning_tokens,
    }


class _ParserUsageCapture(BaseCallbackHandler):
    """Guarda o uso da resposta quando o parser levanta antes de devolvê-la."""

    def __init__(self) -> None:
        self.usage: Usage = {}
        self._lock = threading.Lock()

    @override
    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                metadata = getattr(getattr(generation, "message", None), "usage_metadata", None)
                if metadata is not None:
                    with self._lock:
                        _add_usage(self.usage, _parse_usage_metadata(metadata))


def with_shared_chat_model(config: LLMConfig) -> LLMConfig:
    """Cópia da config com um único modelo LangChain para a execução inteira."""
    return replace(config, shared_chat_model=_BuildOnce(lambda: _chat_model_for(config)))


def chat_model(config: LLMConfig) -> BaseChatModel:
    """Devolve o modelo LangChain da execução, ou cria um se não há compartilhado."""
    if config.shared_chat_model is not None:
        return config.shared_chat_model()
    return _chat_model_for(config)


def _chat_model_for(config: LLMConfig) -> BaseChatModel:
    llm = _create_langchain_llm(config.model, config.provider, config.api_key, config.model_kwargs)
    if config.provider == "openai" and config.prompt_cache_key is not None:
        return _with_openai_cache_key(llm, config.prompt_cache_key)
    return llm


def _with_openai_cache_key(llm: BaseChatModel, key: str) -> BaseChatModel:
    """O modelo com ``prompt_cache_key`` no corpo das chamadas à API da OpenAI.

    O cache de prefixo da OpenAI é automático; a chave só melhora o roteamento.
    Servidores compatíveis com a API da OpenAI, em outra base_url, podem
    recusar o parâmetro, e ficam sem ele. A chave que o usuário passa em
    ``model_kwargs`` prevalece.
    """
    model_kwargs = getattr(llm, "model_kwargs", None)
    client = getattr(llm, "root_client", None)
    host = getattr(getattr(client, "base_url", None), "host", None)
    if not isinstance(model_kwargs, dict) or host != _OPENAI_API_HOST:
        return llm
    if "prompt_cache_key" in model_kwargs:
        return llm
    # model_copy mantém os clientes HTTP já criados; model_kwargs vai ao corpo
    # de cada chamada, na Chat Completions e na Responses API.
    return llm.model_copy(update={"model_kwargs": {**model_kwargs, "prompt_cache_key": key}})


_OPENAI_API_HOST = "api.openai.com"


def build_structured_llm(
    pydantic_model: type[BaseModel], config: LLMConfig, llm: BaseChatModel | None = None
) -> Runnable[Any, Any]:
    """Modelo com structured output para ``pydantic_model``.

    No Claude pelo ``ChatAnthropic`` e pelos derivados dele, o método é a saída
    estruturada nativa (json_schema) quando o esquema cabe nela (ver
    ``native_structured_output``). Fora dela, e no Claude pelas demais
    integrações, a resposta vem pela ferramenta do esquema, forçada só quando
    ``forces_tool_choice`` permite. Nos demais modelos, o padrão de cada
    integração LangChain. ``include_raw=True`` mantém a mensagem crua, de onde
    sai o ``usage_metadata``. ``llm`` é o modelo já criado; sem ele, vale o de
    ``chat_model(config)``.
    """
    if llm is None:
        llm = chat_model(config)
    if native_structured_output(pydantic_model, llm):
        return llm.with_structured_output(pydantic_model, include_raw=True, method="json_schema")
    if not _forces_tool_choice(llm):
        return _unforced_tool_output(llm, pydantic_model)
    return llm.with_structured_output(pydantic_model, include_raw=True)


def _unforced_tool_output(
    llm: BaseChatModel, pydantic_model: type[BaseModel]
) -> Runnable[Any, Any]:
    """A ferramenta do esquema sem ``tool_choice``, com a saída do ``include_raw=True``.

    O ``with_structured_output`` de cada integração decide sozinho se força a
    ferramenta, e a força em casos que ``forces_tool_choice`` recusa. A
    resposta que vem sem a ferramenta sai com ``parsed`` None, e
    ``structured_attempt`` pede a correção levando o texto dela.
    """
    from langchain_core.output_parsers.openai_tools import PydanticToolsParser  # noqa: PLC0415
    from langchain_core.runnables import RunnableMap, RunnablePassthrough  # noqa: PLC0415

    parser = PydanticToolsParser(tools=[pydantic_model], first_tool_only=True)
    parse = RunnablePassthrough.assign(parsed=itemgetter("raw") | parser).with_fallbacks(
        [RunnablePassthrough.assign(parsed=lambda _: None)], exception_key="parsing_error"
    )
    return RunnableMap(raw=llm.bind_tools([pydantic_model])) | parse


# Modelos da Anthropic que recusam tool_choice "any" ou "tool" com erro 400,
# qualquer que seja o thinking, segundo a documentação da API.
_ANTHROPIC_NO_FORCED_TOOL = (
    "claude-fable-5-1",
    "claude-fable-5-2",
    "claude-mythos-5-1",
    "claude-mythos-5-2",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
)


def forces_tool_choice(config: LLMConfig) -> bool:
    """Se a resposta por ferramenta pode forçá-la (``tool_choice`` "any" ou "tool").

    É a regra da chamada direta (``build_structured_llm``) e do agente de busca
    (``build_search_agent``), que a leem em ``_forces_tool_choice`` com o modelo
    já criado. Ela vale para o Claude em todas as integrações LangChain que o
    chamam (ver ``_claude_model_id``), e a ferramenta não é forçada:

    - no modelo que recusa a ferramenta forçada com erro 400, da lista
      ``_ANTHROPIC_NO_FORCED_TOOL`` ou da que o langchain-anthropic mantém;
    - no nome de modelo sem perfil na integração nem no langchain-anthropic: o
      nome de um deployment do Microsoft Foundry, que não precisa ser o ID do
      modelo, o ARN de um perfil de inferência do Bedrock, ou um modelo lançado
      depois da versão instalada. Vale o perfil que as integrações têm para o
      nome, e não o passado em ``model_kwargs``, que não diz qual é o modelo.
      Sem saber o modelo, não forçar é o que todo modelo aceita;
    - quando a chamada pede raciocínio: ``thinking`` ligado, ou
      ``reasoning_effort`` (``effort``) sem ``thinking``, com que o
      langchain-anthropic liga o thinking adaptive no corpo da chamada dos
      modelos que aceitam o esforço ``xhigh``. Com o thinking manual
      (``enabled``), a API recusa a ferramenta forçada; com o adaptive, ela a
      aceita, mas a resposta forçada sai sem raciocínio.

    O modelo que pensa por padrão, como o Claude Opus 5 e o Haiku 5.5, sem
    ``thinking`` nem esforço na configuração, segue com a ferramenta forçada,
    que a API aceita, e responde sem raciocinar. Nos modelos que não são o
    Claude, vale o padrão da integração.
    """
    return _forces_tool_choice(chat_model(config))


def _forces_tool_choice(llm: BaseChatModel) -> bool:
    model = _claude_model_id(llm)
    if model is None:
        return True
    known = bool(llm._resolve_model_profile()) or _anthropic_profile_known(model)  # noqa: SLF001 (gancho do langchain-core para o perfil do nome)
    if (
        not known
        or model.startswith(_ANTHROPIC_NO_FORCED_TOOL)
        or _integration_refuses_forced_tool(model)
    ):
        return False
    return not _requests_thinking(llm)


# Classes LangChain que chamam a Messages API da Anthropic, em que todo nome de
# modelo é de um Claude: o ChatAnthropic, de que derivam o ChatAnthropicBedrock
# e o ChatAnthropicMantle do langchain-aws, e o ChatAnthropicVertex.
_CHAT_ANTHROPIC = ("langchain_anthropic.chat_models", "ChatAnthropic")
_VERTEX = ("langchain_google_vertexai.model_garden", "ChatAnthropicVertex")
_MESSAGES_API_CLASSES = (_CHAT_ANTHROPIC, _VERTEX)
_BEDROCK_ANTHROPIC = (
    ("langchain_aws.chat_models.anthropic", "ChatAnthropicBedrock"),
    ("langchain_aws.chat_models.anthropic", "ChatAnthropicMantle"),
)
# Classes do Bedrock que chamam modelos de vários fornecedores.
_BEDROCK_CLASSES = (
    ("langchain_aws.chat_models.bedrock_converse", "ChatBedrockConverse"),
    ("langchain_aws.chat_models.bedrock", "ChatBedrock"),
)
# ID do Claude no Bedrock: prefixo de região opcional, o do fornecedor e a
# versão opcional no fim (``global.anthropic.claude-sonnet-5``,
# ``us.anthropic.claude-opus-4-5-20251101-v1:0``).
_BEDROCK_CLAUDE_ID = re.compile(
    r"(?:[a-z-]+\.)?anthropic\.(?P<model>claude-.+?)(?:-v\d+(?::\d+)?)?"
)


def _is_instance(llm: object, classes: Sequence[tuple[str, str]]) -> bool:
    """Se ``llm`` é instância de uma das classes, sem importar a integração.

    O módulo da classe de um objeto já criado está carregado; a integração que
    não está carregada não tem instância.
    """
    for module, name in classes:
        cls = getattr(sys.modules.get(module), name, None)
        if isinstance(cls, type) and isinstance(llm, cls):
            return True
    return False


def _claude_model_id(llm: BaseChatModel) -> str | None:
    """O ID do Claude que ``llm`` chama, na forma da API da Anthropic, ou None se não é o Claude.

    No ChatAnthropic, o nome fica como veio: pode ser o de um deployment do
    Foundry, que não diz qual é o modelo. No Vertex, o ID perde a data depois
    de ``@``. No Bedrock, o ID do Claude perde o prefixo e a versão, e vale o
    ``base_model_id`` do perfil de inferência de aplicação, quando há; o ARN
    sem ele fica como veio nos derivados do ChatAnthropic, e no Converse e no
    ChatBedrock não é reconhecido como Claude.
    """
    if _is_instance(llm, (_VERTEX,)):
        return str(getattr(llm, "model_name", "")).partition("@")[0]
    if _is_instance(llm, (*_BEDROCK_ANTHROPIC, *_BEDROCK_CLASSES)):
        raw = (
            getattr(llm, "base_model_id", None)
            or getattr(llm, "model_id", None)
            or getattr(llm, "model", "")
        )
        match = _BEDROCK_CLAUDE_ID.fullmatch(raw)
        if match is not None:
            return match["model"]
        return raw if _is_instance(llm, _BEDROCK_ANTHROPIC) else None
    if _is_instance(llm, (_CHAT_ANTHROPIC,)):
        return getattr(llm, "model", "")
    return None


def _native_output_supported(llm: BaseChatModel) -> bool:
    """Se a integração monta a saída nativa e o modelo a aceita.

    O ChatAnthropic e os derivados dele montam o ``output_config`` pelo
    langchain-anthropic. Na API da Anthropic e no Foundry, vale para qualquer
    nome. No Bedrock, que ainda serve modelos sem a saída estruturada, só com
    ``structured_output`` no perfil que o langchain-aws tem para o ID; o ARN
    não tem perfil. Se a função do perfil sumir, a resposta vem pela
    ferramenta, que todo modelo aceita.
    """
    if not _is_instance(llm, (_CHAT_ANTHROPIC,)):
        return False
    if not _is_instance(llm, _BEDROCK_ANTHROPIC):
        return True
    # O módulo da classe está carregado; a função é privada no langchain-aws.
    profile_of = getattr(
        sys.modules.get(_BEDROCK_ANTHROPIC[0][0]), "_get_default_model_profile", None
    )
    if profile_of is None:
        return False
    return bool(profile_of(getattr(llm, "model", "")).get("structured_output"))


def _anthropic_profile_known(model: str) -> bool:
    """Se o langchain-anthropic tem perfil para o ID do modelo na forma da API da Anthropic.

    O ChatAnthropicBedrock e o ChatAnthropicMantle herdam do ChatAnthropic a
    busca do perfil, que não reconhece o ID com o prefixo do Bedrock; o
    ChatBedrockConverse e o ChatAnthropicVertex têm perfis próprios, que podem
    não ter um modelo que o langchain-anthropic já tem.
    """
    try:
        from langchain_anthropic import ChatAnthropic  # noqa: PLC0415
    except ImportError:
        return False
    return bool(ChatAnthropic.model_construct(model=model)._resolve_model_profile())  # noqa: SLF001 (gancho do langchain-core para o perfil do nome)


def _integration_refuses_forced_tool(model: str) -> bool:
    """Se o langchain-anthropic marca o modelo como sem ferramenta forçada.

    A lista é privada na integração, que a atualiza a cada lançamento. Se ela
    sumir, ou o langchain-anthropic não estiver instalado, vale só
    ``_ANTHROPIC_NO_FORCED_TOOL``.
    """
    try:
        from langchain_anthropic.chat_models import _supports_forced_tool_choice  # noqa: PLC0415
    except ImportError:
        return False
    return not _supports_forced_tool_choice(model)


def _requests_thinking(llm: BaseChatModel) -> bool:
    """Se o corpo da chamada que a integração monta leva thinking ligado.

    O ``thinking`` fica no campo do ``ChatAnthropic``, em
    ``additional_model_request_fields`` no ChatBedrockConverse (que o põe ali
    também a partir de ``reasoning_effort``) e em ``model_kwargs`` no
    ChatAnthropicVertex e no ChatBedrock. Sem ``thinking`` explícito, o
    langchain-anthropic o liga (adaptive) quando há ``reasoning_effort`` e o
    perfil do modelo lista o esforço ``xhigh``.
    """
    thinking = getattr(llm, "thinking", None)
    for fields in ("additional_model_request_fields", "model_kwargs"):
        if thinking is None:
            thinking = (getattr(llm, fields, None) or {}).get("thinking")
    if thinking is not None:
        return thinking.get("type") in {"enabled", "adaptive"}
    levels = (getattr(llm, "profile", None) or {}).get("reasoning_effort_levels") or ()
    return bool(getattr(llm, "reasoning_effort", None)) and "xhigh" in levels


def marks_prompt_cache(llm: BaseChatModel) -> bool:
    """Se o prompt da linha vai com a parte fixa marcada para o cache (``prompt_content``).

    O marcador ``cache_control`` é da Messages API da Anthropic, que o
    ChatAnthropic, os derivados dele e o ChatAnthropicVertex mandam no corpo. O
    ChatBedrockConverse o descarta (o Converse marca o cache com ``cachePoint``).
    """
    return _is_instance(llm, _MESSAGES_API_CLASSES)


# Tetos da saída estruturada nativa da Anthropic, somados no esquema inteiro:
# campos fora de `required` e uniões (anyOf, oneOf ou lista de tipos). Acima
# deles, a API recusa a chamada com erro 400.
_ANTHROPIC_MAX_OPTIONAL = 24
_ANTHROPIC_MAX_UNIONS = 16
# Chaves que dão tipo a um nó do JSON Schema; o nó sem nenhuma delas é `Any`.
_SCHEMA_KINDS = frozenset({"type", "anyOf", "oneOf", "allOf", "const", "enum"})


def native_structured_output(pydantic_model: type[BaseModel], llm: BaseChatModel) -> bool:
    """Se a resposta vem pela saída estruturada nativa da Anthropic (``output_config.format``).

    Vale para o ``ChatAnthropic`` e os derivados dele (ver
    ``_native_output_supported``).

    A saída nativa restringe a geração ao esquema e dispensa forçar a
    ferramenta, que os modelos atuais da Anthropic recusam com erro 400. Ela
    aceita só parte do JSON Schema: objeto de chaves livres (``dict``,
    ``extra="allow"``) só pode sair vazio, ``Any`` e esquema recursivo são
    recusados, e há teto de campos opcionais e de uniões. Com esse esquema, a
    resposta vem por tool calling, que aceita o esquema inteiro. As restrições
    de valor que a API não aceita, como ``ge`` e ``max_length``, saem do
    esquema enviado, e o modelo Pydantic continua a validá-las.
    """
    if not _native_output_supported(llm):
        return False
    schema = pydantic_model.model_json_schema()
    counts = {"optional": 0, "union": 0}
    return (
        schema.get("type") == "object"
        and _fits_native_output(schema, schema.get("$defs", {}), (), counts)
        and counts["optional"] <= _ANTHROPIC_MAX_OPTIONAL
        and counts["union"] <= _ANTHROPIC_MAX_UNIONS
    )


def _fits_native_output(
    node: dict[str, Any], defs: dict[str, Any], seen: tuple[str, ...], counts: dict[str, int]
) -> bool:
    """Confere um nó do esquema e soma os campos opcionais e as uniões dele.

    Toda união conta, inclusive a de itens de lista e a de uma definição. Cada
    uso de uma definição de ``$defs`` conta de novo, porque a API monta o
    esquema expandido; ``seen`` guarda as definições do caminho, e uma que
    volta nele é recursão. Tupla de tamanho fixo (``prefixItems``) não cabe: a
    API não restringe a posição dos itens, e a lista sairia sem tipo.
    """
    ref = node.get("$ref")
    if ref is not None:
        name = ref.rpartition("/")[2]
        if name in seen or name not in defs:
            return False
        return _fits_native_output(defs[name], defs, (*seen, name), counts)
    if not _SCHEMA_KINDS.intersection(node):
        return False
    if node.get("additionalProperties", False) is not False:
        return False
    if "patternProperties" in node or "prefixItems" in node:
        return False
    counts["union"] += bool({"anyOf", "oneOf"} & node.keys() or isinstance(node.get("type"), list))
    children = [*node.get("anyOf", ()), *node.get("oneOf", ()), *node.get("allOf", ())]
    children.append(node.get("items"))
    required = set(node.get("required", ()))
    for name, prop in node.get("properties", {}).items():
        counts["optional"] += name not in required
        children.append(prop)
    return all(
        _fits_native_output(child, defs, seen, counts)
        for child in children
        if isinstance(child, dict)
    )


def call_langchain(
    text: str,
    pydantic_model: type[BaseModel],
    user_prompt: str,
    config: LLMConfig,
    structured_llm: _BuildOnce[Runnable[Any, Any]] | None = None,
) -> dict[str, Any]:
    """Processa texto usando LangChain com structured output.

    Args:
        text: Texto a ser processado.
        pydantic_model: Modelo Pydantic para estruturar resposta.
        user_prompt: Template do prompt do usuário.
        config: Configuração do LLM.
        structured_llm: Modelo estruturado compartilhado pela execução. Se
            None, é construído nesta chamada.

    Returns:
        Dicionário com 'data' (dados extraídos) e 'usage' (metadata de uso de tokens).
    """
    llm = chat_model(config)
    if structured_llm is not None:
        model = structured_llm()
    else:
        model = build_structured_llm(pydantic_model, config, llm)

    prompt = prompt_content(user_prompt, text, marks_cache=marks_prompt_cache(llm))
    # Estado entre tentativas: depois de uma resposta recusada, a tentativa
    # seguinte leva ao modelo a resposta e o erro, porque repetir o mesmo prompt
    # tende a repetir o mesmo erro. O uso soma as tentativas cuja resposta chegou,
    # recusadas ou não, porque todas são cobradas.
    correction: dict[str, str | None] = {"ai": None, "human": None}
    usage_total: Usage = {}

    def _call() -> dict[str, Any]:
        parsed, _ = structured_attempt(
            model, pydantic_model, _messages(prompt, correction), correction, usage_total
        )
        return {"data": dump_response(parsed), "usage": dict(usage_total) or None}

    def _on_failure(error: Exception) -> None:
        error.row_usage = usage_total  # ty: ignore[unresolved-attribute]
        _set_failed_usage(error, usage_total)

    return retry_with_backoff(
        _call,
        config.max_retries,
        config.base_delay,
        config.max_delay,
        on_failure=_on_failure,
    )


def structured_attempt(
    model: Runnable[Any, Any],
    pydantic_model: type[BaseModel],
    messages: str | Sequence[Any],
    correction: dict[str, Any],
    usage_total: Usage,
) -> tuple[BaseModel, Any]:
    """Uma chamada ao modelo de ``build_structured_llm``: a resposta validada e a mensagem crua.

    O uso da chamada entra em ``usage_total``, recusada ou não. A resposta
    recusada prepara em ``correction`` o pedido da tentativa seguinte e levanta
    ProviderRejectedOutputError.
    """
    capture = _ParserUsageCapture()
    try:
        result = model.invoke(messages, config={"callbacks": [capture]})
    except ValidationError as error:
        # O SDK da OpenAI valida a resposta dentro da chamada (json_schema e
        # Responses API) e levanta antes de devolver a mensagem. Só a validação
        # do próprio modelo é resposta recusada: um ValidationError de outro
        # modelo, como a configuração do provider, segue como erro comum.
        if error.title != _model_title(pydantic_model):
            _add_usage(usage_total, capture.usage)
            raise
        raw_text, usage = _sdk_rejected_response(error)
        _add_usage(usage_total, usage if usage is not None else capture.usage)
        _request_correction(pydantic_model, None, error, correction, raw_text=raw_text)
    except OutputParserException as error:
        # Resposta sem tool call quando a integração não pode forçar a
        # ferramenta, como o Gemini com cached_content. A integração levanta
        # dentro da chamada.
        # Sem llm_output, o texto do erro é aviso interno do LangChain, que não
        # ajuda o modelo; o pedido fica o genérico de formato. O callback
        # recebe o uso mesmo quando o parser não devolve a mensagem.
        _add_usage(usage_total, capture.usage)
        _request_correction(
            pydantic_model,
            None,
            error if bool(error.llm_output) else None,
            correction,
            raw_text=str(error.llm_output or ""),
        )
    except Exception:
        # O modelo pode devolver uma resposta cobrada antes de um validador
        # da cadeia levantar; não há dict `raw` nesse caminho.
        _add_usage(usage_total, capture.usage)
        raise

    raw_message = result.get("raw")
    if raw_message is not None and getattr(raw_message, "usage_metadata", None):
        _add_usage(usage_total, _parse_usage_metadata(raw_message.usage_metadata))

    if result.get("parsing_error"):
        _request_correction(pydantic_model, raw_message, result["parsing_error"], correction)
    parsed = result.get("parsed")
    if parsed is None:
        _request_correction(pydantic_model, raw_message, None, correction)
    return parsed, raw_message


def _model_title(pydantic_model: type[BaseModel]) -> str:
    """O título que o Pydantic põe no ValidationError do modelo."""
    return pydantic_model.model_config.get("title") or pydantic_model.__name__


def _add_usage(total: Usage, usage: Usage) -> None:
    for key in _TOKEN_KEYS:
        total[key] = total.get(key, 0) + (usage.get(key) or 0)


def _sdk_rejected_response(error: ValidationError) -> tuple[str, Usage | None]:
    """Texto e uso da resposta que o SDK da OpenAI recusou, lidos da resposta HTTP.

    O langchain-openai anexa a resposta HTTP à exceção (`error.response`). Sem
    ela, ou com corpo em formato desconhecido, devolve texto vazio e uso None.
    """
    try:
        # response é anexada pelo langchain-openai e não faz parte do tipo.
        return _read_sdk_body(error.response.json())  # ty: ignore[unresolved-attribute]
    except Exception:  # noqa: BLE001 (resposta ausente ou em formato desconhecido)
        return "", None


def _read_sdk_body(body: dict[str, Any]) -> tuple[str, Usage | None]:
    """Chat Completions ou Responses API; falha de formato levanta, e quem chama ignora."""
    usage = body.get("usage") or {}
    if "choices" in body:
        text = (body["choices"][0].get("message") or {}).get("content") or ""
        input_details = usage.get("prompt_tokens_details") or {}
        output_details = usage.get("completion_tokens_details") or {}
        tokens = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
    else:
        text = "".join(
            part.get("text", "")
            for item in body.get("output") or []
            if item.get("type") == "message"
            for part in item.get("content") or []
            if isinstance(part, dict)
        )
        input_details = usage.get("input_tokens_details") or {}
        output_details = usage.get("output_tokens_details") or {}
        tokens = (usage.get("input_tokens"), usage.get("output_tokens"))
    if tokens == (None, None):
        return text, None
    input_tokens, output_tokens = tokens[0] or 0, tokens[1] or 0
    return text, {
        "input_tokens": input_tokens,
        "cached_input_tokens": input_details.get("cached_tokens") or 0,
        "output_tokens": output_tokens,
        "total_tokens": usage.get("total_tokens") or input_tokens + output_tokens,
        "reasoning_tokens": output_details.get("reasoning_tokens") or 0,
    }


# Marca do fim do prefixo que a Anthropic guarda em cache. O TTL padrão, de
# 5 minutos, conta a partir do início de cada chamada que lê o cache, e as
# linhas de uma execução saem com intervalos bem menores que isso.
_ANTHROPIC_CACHE_CONTROL = {"type": "ephemeral"}

PromptContent = str | list[str | dict[Any, Any]]


def prompt_content(user_prompt: str, text: str, *, marks_cache: bool) -> PromptContent:
    """O prompt da linha, com a parte fixa marcada para o cache da Anthropic.

    O cache de prompt dos providers casa o prefixo da chamada: schema (tools ou
    formato de resposta) e o template até ``{texto}`` se repetem em toda linha.
    OpenAI e Google guardam esse prefixo sozinhos. A Anthropic só guarda até um
    marcador ``cache_control``, que aqui fecha o bloco da parte fixa; o texto da
    linha vai em outro bloco, depois dele. Sem parte fixa antes de ``{texto}``,
    não há o que marcar. Prefixo abaixo do mínimo do modelo não entra no cache,
    sem erro. ``marks_cache`` vem de ``marks_prompt_cache``.
    """
    prompt = build_prompt(user_prompt, text)
    if not marks_cache:
        return prompt
    prefix, placeholder, _ = user_prompt.partition("{texto}")
    if not placeholder or not prefix.strip():
        return prompt
    blocks: list[str | dict[Any, Any]] = [
        {"type": "text", "text": prefix, "cache_control": _ANTHROPIC_CACHE_CONTROL}
    ]
    # A Anthropic recusa bloco de texto vazio: com texto e sufixo vazios, o
    # prompt é só a parte fixa.
    if rest := prompt[len(prefix) :]:
        blocks.append({"type": "text", "text": rest})
    return blocks


def _with_text(content: PromptContent, extra: str) -> PromptContent:
    """O conteúdo com ``extra`` no fim, mantendo os blocos e o marcador de cache."""
    if isinstance(content, str):
        return f"{content}\n\n{extra}"
    return [*content, {"type": "text", "text": f"\n\n{extra}"}]


def _messages(
    prompt: PromptContent, correction: dict[str, Any], history: Sequence[BaseMessage] = ()
) -> str | list[Any]:
    """O prompt sozinho, ou a conversa com a resposta recusada e o pedido de correção.

    Sem a resposta bruta, o pedido vai na mesma mensagem do prompt: duas
    mensagens seguidas do usuário não são aceitas por todo provider. Prompt em
    blocos vai sempre numa mensagem do usuário, porque uma lista solta seria
    lida como lista de mensagens. ``history`` vem antes do prompt.
    """
    if not correction["human"]:
        if isinstance(prompt, str) and not history:
            return prompt
        turns = [("human", prompt)]
    elif correction["ai"]:
        turns = [("human", prompt), ("ai", correction["ai"]), ("human", correction["human"])]
    else:
        turns = [("human", _with_text(prompt, correction["human"]))]
    return [*history, *turns]


def _raw_payload(raw_message: object) -> tuple[dict[str, Any] | None, str]:
    """Resposta bruta do modelo como dict, quando dá, e como texto.

    O structured output chega por tool call (function calling) ou no conteúdo
    da mensagem (json_schema), em texto ou em blocos, conforme o provider. Tool
    call com argumentos que não são JSON válido fica em `invalid_tool_calls`.
    """
    if raw_message is None:
        return None, ""
    # O AIMessage valida tool_calls, e os argumentos de cada uma são sempre um
    # dicionário: a primeira chamada é a resposta estruturada.
    tool_calls = getattr(raw_message, "tool_calls", None)
    if tool_calls:
        args = tool_calls[0]["args"]
        return args, json.dumps(args, ensure_ascii=False)
    for call in getattr(raw_message, "invalid_tool_calls", None) or []:
        if call.get("args"):
            return None, str(call["args"])
    content = getattr(raw_message, "content", "")
    if isinstance(content, list):
        # Blocos sem texto, como os de raciocínio, não fazem parte da resposta.
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        )
    text = str(content or "")
    try:
        payload = json.loads(text)
    except ValueError:
        return None, text
    return (payload if isinstance(payload, dict) else None), text


# Tetos do pedido de correção: ele volta ao modelo a cada recusa, e um esquema
# grande pode gerar dezenas de erros com trechos longos.
_MAX_INPUT_CHARS = 300
_MAX_ERROR_TEXT = 2000


def _validation_error_of(
    error: Exception | None, pydantic_model: type[BaseModel], payload: dict[str, Any] | None
) -> ValidationError | None:
    """O ValidationError por campo, direto, embrulhado pelo parser ou revalidando."""
    if isinstance(error, ValidationError):
        return error
    cause = getattr(error, "__cause__", None)
    if isinstance(cause, ValidationError):
        return cause
    if payload is not None:
        try:
            pydantic_model.model_validate(payload)
        except ValidationError as validation_error:
            return validation_error
    return None


def _format_validation_error(error: ValidationError) -> str:
    """Uma linha por erro, com o caminho do campo e o valor recusado."""
    lines = []
    for detail in error.errors()[:MAX_REJECTED_RULES]:
        location = ".".join(str(part) for part in detail.get("loc", ())) or "(resposta inteira)"
        value = json.dumps(detail.get("input"), ensure_ascii=False, default=str)
        if len(value) > _MAX_INPUT_CHARS:
            value = value[:_MAX_INPUT_CHARS] + "..."
        lines.append(f"- {location}: {detail.get('msg', '')} Valor recusado: {value}")
    return "\n".join(lines)


def _request_correction(
    pydantic_model: type[BaseModel],
    raw_message: object,
    error: Exception | None,
    correction: dict[str, Any],
    raw_text: str = "",
) -> NoReturn:
    """Prepara o pedido de correção da tentativa seguinte e levanta ProviderRejectedOutputError.

    A mensagem da exceção, que fica em `_error_details`, leva o caminho e a regra
    de cada erro, sem o valor recusado. Caminho e regra ainda podem conter dado do
    texto quando o esquema o põe ali, como chave de dict ou validador que cita o
    valor na mensagem. A classificação da exceção é pela classe, não pelo texto.
    """
    payload, raw_from_message = _raw_payload(raw_message)
    request, message = _rejected_output(pydantic_model, error, payload)
    correction["ai"] = raw_text or raw_from_message or None
    correction["human"] = request
    raise ProviderRejectedOutputError(message)


def _rejected_output(
    pydantic_model: type[BaseModel], error: Exception | None, payload: dict[str, Any] | None
) -> tuple[str, str]:
    """O pedido de correção que volta ao modelo e a mensagem da exceção da resposta recusada.

    O pedido leva o valor recusado de cada erro; a mensagem, não.
    """
    validation_error = _validation_error_of(error, pydantic_model, payload)
    if validation_error is not None:
        detail = _format_validation_error(validation_error)
        summary = validation_error_summary(validation_error)
    elif error is not None:
        detail = str(error)[:_MAX_ERROR_TEXT]
        summary = f"resposta fora do esquema ({type(error).__name__})"
    else:
        detail = "A resposta não veio no formato estruturado pedido."
        summary = "Structured output retornou None"
    request = _CORRECTION_REQUEST.format(errors=detail)
    return request, f"Falha no parsing do structured output: {summary}"


_CORRECTION_REQUEST = (
    "A resposta anterior não passou na validação do esquema:\n{errors}\n"
    "Responda de novo ao pedido original, com a resposta completa, corrigindo esses pontos."
)


def _create_langchain_llm(
    model: str | None,
    provider: str,
    api_key: str | None,
    extra_kwargs: dict[str, Any] | None = None,
) -> BaseChatModel:
    """Cria instância de LLM do LangChain baseado no provider.

    Args:
        model: Nome do modelo.
        provider: Nome do provider ('google_genai', etc).
        api_key: Chave de API (opcional).
        extra_kwargs: Parâmetros extras para o modelo (reasoning_effort, use_responses_api, etc).

    Returns:
        Instância do LLM configurado.
    """
    # langchain.chat_models é pesado, e só carrega quando um modelo é criado.
    from langchain.chat_models import init_chat_model  # noqa: PLC0415

    # Nenhum parâmetro de amostragem é injetado: vários modelos rejeitam
    # `temperature` com erro 400, e a lista muda a cada lançamento. Quem quer
    # determinismo passa `temperature` em `model_kwargs`, nos modelos que aceitam.
    kwargs: dict[str, Any] = {"model_provider": provider}
    if bool(api_key):
        kwargs["api_key"] = api_key

    # Adicionar parâmetros extras do usuário
    if bool(extra_kwargs):
        kwargs.update({key: _copy_containers(item) for key, item in extra_kwargs.items()})

    # Com model=None o LangChain devolve um modelo configurável; aqui model só é
    # None com codex, claude_code e antigravity, que não criam modelo LangChain.
    return init_chat_model(model, **kwargs)  # ty: ignore[invalid-return-type]


def _copy_containers(value: object) -> object:
    """Cópia dos dicts e listas de ``value``, com os demais objetos compartilhados.

    As integrações do LangChain alteram os dicts que recebem (a da Anthropic
    tira ``thinking`` de ``model_kwargs``). O ``deepcopy`` copiaria, ou
    recusaria pelo lock, objetos que devem ser os mesmos em todos os modelos,
    como o ``rate_limiter`` e o ``http_client``.
    """
    if isinstance(value, dict):
        return {key: _copy_containers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_containers(item) for item in value]
    return value
