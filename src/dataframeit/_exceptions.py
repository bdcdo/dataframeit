"""Exceções dos providers e texto de erro sem os valores recebidos, base dos demais módulos."""

from __future__ import annotations

from pydantic import ValidationError


class ProviderError(RuntimeError):
    """Falha de execução reportada por um provider."""

    def __init__(self, *args: object, status_code: int | None = None) -> None:
        """Guarda, além da mensagem, o status HTTP que o provider informou como dado.

        A mensagem pode trazer texto do modelo, e por isso get_friendly_error_message
        escolhe a caixa pela classe e por `status_code`, e nunca pelo texto. Sem
        status informado, fica None.
        """
        super().__init__(*args)
        self.status_code = status_code


class ProviderTransientError(ProviderError):
    """Falha transitória que pode ser repetida sem reduzir o paralelismo."""


class ProviderOverloadedError(ProviderTransientError):
    """Falha transitória causada por sobrecarga ou limitação do provider."""


class ProviderRejectedOutputError(ProviderTransientError, ValueError):
    """Resposta recusada pela validação do modelo; ganha nova tentativa.

    A tentativa seguinte leva ao modelo a resposta recusada e os erros, e pede a
    correção.

    É transitória por classe, e não pela mensagem: um número como '404' no texto
    analisado faria a classificação por texto tratá-la como erro HTTP definitivo.
    Continua ValueError para quem já capturava a falha de parsing.
    """


class ProviderAbortError(ProviderError):
    """Falha que impede o processamento de qualquer linha seguinte.

    A execução para de despachar linhas: a que recebeu o erro e as que faltam
    ficam sem status, o checkpoint é gravado, e `resume=True` as retoma quando a
    causa passar.
    """


class ProviderUsageLimitError(ProviderAbortError):
    """Cota de uso da conta esgotada."""


class ProviderBuildError(ProviderAbortError):
    """Falha ao montar o modelo, o agente de busca ou a ferramenta de busca.

    A montagem depende só da configuração da execução, e falharia igual em toda
    linha. A mensagem traz a falha original, que fica também em `__cause__`, e a
    caixa de get_friendly_error_message, que diz o que passar ou conferir.
    """


class ProviderConfigurationError(ValueError):
    """Configuração local incompatível com o contrato de um provider."""


class ProviderOutputError(ValueError):
    """Resposta definitiva incompatível com o contrato de saída."""


class BatchError(RuntimeError):
    """O lote não pôde ser enviado, confirmado ou recolhido; a mensagem diz o que fazer."""


class BatchNotReadyError(BatchError):
    """O lote ainda está em processamento."""


# Teto de erros de validação listados por resposta recusada, na mensagem da
# exceção e no pedido de correção.
MAX_REJECTED_RULES = 20


def validation_error_summary(error: ValidationError, whole: str = "(resposta inteira)") -> str:
    """Caminho e regra de cada erro de validação, sem o valor recusado (`input`).

    A mensagem vai para `_error_details`, e o valor recusado levaria dado da
    linha para a coluna. O caminho e a regra ainda trazem texto da resposta
    quando o Pydantic o põe ali: chave de dict, tag de união discriminada,
    mensagem de validador próprio. Por isso a classificação das exceções que
    carregam este resumo decide pela classe, e não pelo texto. `whole` nomeia
    o erro sem caminho, do validador do modelo inteiro.
    """
    rules = [
        f"{'.'.join(str(part) for part in item['loc']) or whole}: {item['msg']}"
        for item in error.errors()[:MAX_REJECTED_RULES]
    ]
    return f"{error.error_count()} erro(s): {'; '.join(rules)}"


def shown_error_text(error: BaseException, whole: str | None = None) -> str:
    """Texto da exceção, sem os valores recebidos pelo ``ValidationError``.

    O ``ValidationError`` repete em ``input_value`` os parâmetros recebidos, e
    no que vem ao criar o modelo LangChain eles incluem o ``api_key``. Dele
    sai o caminho e a regra de cada erro; `whole` nomeia o erro do validador
    do modelo inteiro, e sem ele vale o nome do modelo validado.
    """
    if isinstance(error, ValidationError):
        return validation_error_summary(error, whole=whole or error.title)
    return str(error)


def error_text(error: BaseException) -> str:
    """Tipo e texto da exceção, mesmo quando o `__str__` dela levanta.

    O repr padrão de uma exceção vem de `args` e não passa pelo `__str__`; se
    também ele levantar, fica só o tipo. Do ValidationError, sem os valores
    recebidos (`shown_error_text`).
    """
    name = type(error).__name__
    try:
        text = shown_error_text(error)
    except Exception:  # noqa: BLE001 (o texto de exceção alheia pode levantar qualquer coisa)
        try:
            text = repr(error)
        except Exception:  # noqa: BLE001 (idem)
            return name
    return f"{name}: {text}"
