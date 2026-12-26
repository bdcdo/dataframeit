"""Envio e recolhimento de um lote do Azure OpenAI (Global Batch e Data Zone Batch).

Os corpos dos pedidos e a leitura das respostas são os da chamada comum: o
cliente HTTP do modelo LangChain é trocado por um que não vai à rede. No envio,
ele guarda o corpo que o SDK montou; no recolhimento, devolve a resposta que o
lote trouxe para a linha.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import sys
import tempfile
import time
import warnings
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, cast

import pandas as pd

from ._exceptions import (
    BatchError,
    BatchNotReadyError,
    ProviderError,
    ProviderUsageLimitError,
    shown_error_text,
)
from .core import ProviderBackend, _ProgressBar, batch_hook, dataframeit
from .errors import _AZURE_HOST_SUFFIXES, _is_recoverable_http_status, _own_http_status
from .llm import LLMConfig, building, chat_model
from .utils import _batch_state_path, _file_hash, _read_checkpoint_signature

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Iterator

    from openai import OpenAI
    from openai.types import Batch
    from polars import DataFrame as PolarsDataFrame
    from polars import Series as PolarsSeries
    from pydantic import BaseModel

    from .core import PendingRows, RowResult

# Limites do arquivo de entrada no Azure OpenAI.
_MAX_REQUESTS = 100_000
_MAX_BYTES = 200_000_000

# Intervalo entre consultas que a Microsoft recomenda, e quantas falhas seguidas
# de rede a espera tolera antes de desistir.
_POLL_SECONDS = 60
_MAX_POLL_FAILURES = 30

_HTTP_TOO_MANY_REQUESTS = 429

# `model_kwargs` que levam a chamada a um cliente pronto, fora do que não vai à rede.
_CLIENT_KWARGS = frozenset({"client", "async_client", "root_client", "root_async_client"})

# `model_kwargs` que só dão acesso ao recurso. Ficam fora da assinatura, para que o
# token renovado entre o envio e o recolhimento não prenda um lote já pago.
_ACCESS_KWARGS = frozenset(
    {
        "api_key",
        "openai_api_key",
        "azure_ad_token",
        "azure_ad_token_provider",
        "http_client",
        "http_async_client",
    }
)

# Espera pelo processamento do arquivo de entrada: intervalo e número de consultas.
_FILE_POLL_SECONDS = 5
_MAX_FILE_POLLS = 120

# Caracteres que alguns leitores de JSONL tomam por fim de linha.
_LINE_BREAKS = {0x85: "\\u0085", 0x2028: "\\u2028", 0x2029: "\\u2029"}


@dataclass(frozen=True)
class BatchStatus:
    """Situação de um lote e a contagem de pedidos que o Azure informa.

    `state` é o `status` do Azure em minúsculas: `validating`, `in_progress`,
    `finalizing`, `completed`, `failed`, `expired`, `cancelling` ou `cancelled`.
    """

    state: str
    total: int
    completed: int
    failed: int

    @property
    def done(self) -> bool:
        """Se o lote terminou, com ou sem todas as respostas."""
        return self.state in {"completed", "failed", "expired", "cancelled"}


@dataclass(frozen=True)
class BatchJob:
    """Um lote enviado por `submit_batch`, ou nenhum, quando não havia linha a enviar.

    `id` é o ID do lote no Azure, ou None sem linha a enviar.
    """

    id: str | None
    _run: _Run = field(repr=False)

    def status(self) -> BatchStatus:
        """Consulta a situação do lote no Azure."""
        if self.id is None:
            return BatchStatus("completed", 0, 0, 0)
        return _status_of(self._run.client().batches.retrieve(self.id))

    def collect(
        self,
        *,
        wait: bool = False,
        track_tokens: bool = True,
        on_row_done: Callable[[RowResult], None] | None = None,
    ) -> pd.DataFrame | PolarsDataFrame:
        """Grava as respostas do lote no checkpoint e devolve o DataFrame.

        Repetir a chamada devolve o resultado do checkpoint, sem ir à rede. A
        linha sem resposta (lote expirado ou cancelado, falha transitória) fica
        sem status, e o `submit_batch` seguinte a envia.

        Args:
            wait: Se True, consulta o lote a cada 60 segundos até ele terminar.
            track_tokens: Se True, inclui as colunas de uso de tokens.
            on_row_done: Chamado com o `RowResult` de cada linha gravada.

        Raises:
            BatchNotReadyError: O lote não terminou e `wait` é False.
            BatchError: O Azure recusou o lote inteiro, ou o estado gravado ao
                lado do checkpoint é de outro lote.
        """
        state_path = self._run.state_path
        state = _read_state(state_path)
        answers: dict[str, bytes] = {}
        reasons = ""
        if state is not None:
            if self.id is None or state.batch_id != self.id:
                msg = (
                    f"Este job é do lote {self.id}, e o estado em {state_path} é do lote "
                    f"{state.batch_id}. Repita o submit_batch com os argumentos do lote "
                    "que quer recolher."
                )
                raise BatchError(msg)
            client = self._run.client()
            batch = _finished_batch(client, self.id, wait=wait)
            answers = _answers(client, batch, state_path)
            reasons = "; ".join(_batch_errors(batch))
            # O Azure pode dar arquivos, vazios, também ao lote que recusou inteiro.
            if _status_of(batch).state == "failed" and not answers:
                _remove_state(state_path, self.id)
                _raise_refused(self.id, reasons)

        hook = _Collect(self._run, state, answers)
        df = self._run.execute(hook, track_tokens=track_tokens, on_row_done=on_row_done)
        if hook.unanswered:
            warnings.warn(
                f"{hook.unanswered} linha(s) ficaram sem status, porque o lote não trouxe "
                f"resposta para elas ({reasons or 'lote expirado ou cancelado, ou falha transitória'}"
                "). Repita o submit_batch com os mesmos argumentos para enviar só elas.",
                stacklevel=2,
            )
        return df


def submit_batch(  # noqa: PLR0913 (os argumentos de dataframeit que decidem o pedido)
    data: pd.DataFrame | pd.Series | PolarsDataFrame | PolarsSeries | list[Any] | dict[Any, Any],
    questions: type[BaseModel],
    prompt: str,
    *,
    model: str,
    checkpoint_path: str | os.PathLike[str],
    provider: str = "azure_openai",
    text_column: str | None = None,
    status_column: str | None = None,
    api_key: str | None = None,
    model_kwargs: dict[str, Any] | None = None,
) -> BatchJob:
    """Envia as linhas pendentes num lote do Azure OpenAI, pela metade do preço.

    O deployment tem de ser do tipo Global Batch ou Data Zone Batch. O ID do
    lote fica em `<checkpoint_path>.batch.json` até o recolhimento: repetir a
    chamada com os mesmos argumentos devolve o lote já enviado, sem enviar outro.

    Args:
        data: Dados com os textos, como em `dataframeit`, sem a coluna de status.
            Não é alterado.
        questions: Modelo Pydantic definindo a estrutura a extrair.
        prompt: Template do prompt, com {texto} onde o texto entra.
        model: Como em `dataframeit`: o ID do modelo no `azure_openai`, com o
            deployment em `model_kwargs['azure_deployment']`, ou o nome do
            deployment no endpoint v1.
        checkpoint_path: Arquivo do resultado (.csv, .xlsx ou .parquet), retomado
            como em `dataframeit`.
        provider: `'azure_openai'`, ou `'openai'` com a `base_url` do endpoint v1
            do Azure em `model_kwargs`.
        text_column: Coluna do texto, inferida como em `dataframeit`.
        status_column: Coluna de status da saída.
        api_key: Chave do recurso, ou None para ler a do ambiente.
        model_kwargs: Parâmetros do modelo LangChain, como em `dataframeit`.

    Returns:
        O `BatchJob`, com o `status()` e o `collect()` do lote.

    Raises:
        ValueError: Argumento inválido, ou base acima do limite de um lote.
        BatchError: O Azure recusou o lote, o envio não pôde ser confirmado ou
            há outro lote por recolher neste checkpoint.
    """
    if provider not in {"azure_openai", "openai"}:
        msg = (
            f"submit_batch só envia ao Azure OpenAI; recebido provider={provider!r}. Use "
            "provider='azure_openai', ou provider='openai' com a base_url do endpoint v1 do Azure."
        )
        raise ValueError(msg)
    ready_clients = sorted(_CLIENT_KWARGS.intersection(model_kwargs or {}))
    if ready_clients:
        msg = f"submit_batch não aceita cliente pronto em model_kwargs: {ready_clients}"
        raise ValueError(msg)
    status_col = status_column or "_dataframeit_status"
    if status_col in getattr(data, "columns", ()):
        msg = (
            f"A entrada já traz a coluna de status '{status_col}'. O submit_batch retoma só "
            "pelo checkpoint_path: passe a entrada sem essa coluna e sem os campos do modelo."
        )
        raise ValueError(msg)

    checkpoint = Path(checkpoint_path)
    if not checkpoint.parent.is_dir():
        msg = f"A pasta do checkpoint não existe: {checkpoint.parent}"
        raise ValueError(msg)

    run = _Run(
        # O recolhimento parte da entrada como ela está agora.
        data=copy.copy(data),
        questions=questions,
        prompt=prompt,
        checkpoint=checkpoint,
        model=model,
        provider=provider,
        text_column=text_column,
        status_column=status_column,
        api_key=api_key,
        model_kwargs=dict(model_kwargs or {}),
    )
    try:
        run.execute(_Submit(run))
    except _Submitted as submitted:
        return BatchJob(submitted.batch_id, run)
    _forget_collected(run)
    return BatchJob(None, run)


@dataclass(frozen=True)
class _Run:
    """Os argumentos da execução, os mesmos no envio e no recolhimento."""

    data: Any
    questions: type[BaseModel]
    prompt: str
    checkpoint: Path
    model: str
    provider: str
    text_column: str | None
    status_column: str | None
    api_key: str | None
    model_kwargs: dict[str, Any]

    @property
    def state_path(self) -> Path:
        return _batch_state_path(self.checkpoint)

    def execute(
        self,
        hook: _Submit | _Collect,
        *,
        track_tokens: bool = True,
        on_row_done: Callable[[RowResult], None] | None = None,
    ) -> pd.DataFrame | PolarsDataFrame:
        token = batch_hook.set(hook)
        try:
            return dataframeit(
                # A execução altera o DataFrame pandas que recebe.
                self.data.copy() if isinstance(self.data, pd.DataFrame) else self.data,
                self.questions,
                self.prompt,
                model=self.model,
                provider=self.provider,
                text_column=self.text_column,
                status_column=self.status_column,
                api_key=self.api_key,
                model_kwargs={
                    key: value
                    for key, value in self.model_kwargs.items()
                    if key not in _ACCESS_KWARGS
                },
                checkpoint_path=self.checkpoint,
                # O intervalo não vale no lote, que grava uma vez, no fim.
                batch_size=1,
                # A resposta recusada vira erro da linha: outra tentativa seria
                # uma chamada fora do lote, em outro deployment.
                max_retries=1,
                track_tokens=track_tokens,
                on_row_done=on_row_done,
            )
        finally:
            batch_hook.reset(token)

    def client(self) -> OpenAI:
        """O cliente da OpenAI que o modelo LangChain montou com a credencial da execução."""
        config = LLMConfig(
            model=self.model,
            provider=self.provider,
            api_key=self.api_key,
            max_retries=1,
            base_delay=0.0,
            max_delay=0.0,
            rate_limit_delay=0.0,
            model_kwargs=self.model_kwargs,
        )
        with building("do modelo"):
            client = cast("Any", chat_model(config)).root_client
        host = client.base_url.host
        if self.provider == "openai" and not host.endswith(_AZURE_HOST_SUFFIXES):
            msg = (
                f"submit_batch só envia ao Azure OpenAI, e a base_url aponta para {host}. Passe "
                "em model_kwargs a base_url do endpoint v1 do recurso: "
                "'https://<recurso>.openai.azure.com/openai/v1/'."
            )
            raise ValueError(msg)
        return client.with_options(max_retries=2)

    def deployment(self) -> str:
        """O nome que vai no `model` de cada pedido do lote."""
        kwargs = self.model_kwargs
        # O langchain-openai aceita os dois nomes.
        return kwargs.get("azure_deployment") or kwargs.get("deployment_name") or self.model


@dataclass(frozen=True)
class _State:
    """O que fica ao lado do checkpoint do envio ao recolhimento, num arquivo JSON."""

    signature: str
    texts: str
    created_at: str
    # Quantas linhas o lote levou.
    rows: int
    input_file_id: str
    # None enquanto a criação do lote não é confirmada.
    batch_id: str | None


class _Submitted(Exception):  # noqa: N818 (encerra a execução, não é erro)
    """Encerra a execução antes da primeira linha, com o lote já enviado."""

    def __init__(self, batch_id: str) -> None:
        super().__init__(batch_id)
        self.batch_id = batch_id


class _Captured(BaseException):
    """Interrompe a chamada no ponto em que ela iria à rede.

    Deriva de BaseException para passar pelos `except Exception` do SDK e do laço
    de tentativas.
    """

    def __init__(self, path: str, content: bytes) -> None:
        super().__init__(path)
        self.path = path
        self.content = content


class _CaptureTransport:
    """Transporte HTTP que levanta o pedido montado em `_Captured`."""

    def handle_request(self, request: object) -> NoReturn:
        sent = cast("Any", request)
        raise _Captured(sent.url.path, sent.read())


class _ReplayTransport:
    """Transporte HTTP que devolve a resposta que o lote trouxe para a linha da vez."""

    answer: dict[str, Any]

    def handle_request(self, request: object) -> object:
        # O SDK usa httpx ou httpx2, conforme a versão, e a resposta é da mesma.
        http = sys.modules[type(request).__module__.partition(".")[0]]
        return http.Response(self.answer["status_code"], json=self.answer["body"], request=request)


def _offline_config(config: LLMConfig, transport: object) -> LLMConfig:
    import openai  # noqa: PLC0415 (extra openai opcional)

    # Credencial fictícia: o SDK pediria um token novo a cada linha, e a falha desse
    # pedido viraria erro de uma linha que já tem resposta.
    return replace(
        config,
        api_key="sem-rede",
        model_kwargs={
            # Sem as chaves de _ACCESS_KWARGS, que `execute` já tirou.
            **config.model_kwargs,
            "http_client": openai.DefaultHttpxClient(transport=cast("Any", transport)),
            # O langchain-openai recusa proxy junto de http_client, também o do ambiente.
            "openai_proxy": None,
            # Uma resposta do cache do LangChain deixaria a linha sem pedido no lote.
            "cache": False,
            "max_retries": 0,
        },
    )


class _Submit:
    """Envia as linhas pendentes, ou reencontra o lote já enviado, e encerra a execução."""

    def __init__(self, run: _Run) -> None:
        self._run = run
        # Lido antes da retomada: se mudar até o envio, outro processo recolheu
        # as linhas que este tomou por pendentes.
        self._checkpoint_hash = _hash_or_none(run.checkpoint)

    def offline(self, config: LLMConfig) -> LLMConfig:
        return _offline_config(config, _CaptureTransport())

    def plan(self, rows: PendingRows) -> tuple[ProviderBackend, list[bool]]:
        client = self._run.client()
        state = _read_state(self._run.state_path)
        if state is not None:
            _check_state(state, rows, self._run.state_path)
            raise _Submitted(state.batch_id or self._find_batch(client, state))

        pending = list(_rows_with_text(rows))
        if not pending:
            return rows.backend, [False] * len(rows.to_process)
        if _has_lazy_field(self._run.questions.__pydantic_core_schema__):
            # A execução para na primeira resposta com esse campo, e trocar o schema
            # depois do envio deixaria o lote pago sem recolhimento.
            msg = (
                "O modelo Pydantic tem um campo Iterable ou Generator, que volta como iterador "
                "e não cabe na célula. Declare list[...] nesse campo. Nada foi enviado."
            )
            raise ValueError(msg)
        # O arquivo é maior que os textos: a base que já passa aqui é recusada sem
        # montar os pedidos, que leva minutos.
        if len(pending) > _MAX_REQUESTS or sum(len(text) for _, text in pending) > _MAX_BYTES:
            _raise_too_large(len(pending))
        with tempfile.TemporaryDirectory(prefix="dataframeit-") as folder:
            path = Path(folder, "dataframeit.jsonl")
            self._write_requests(path, rows.backend, pending)
            input_file_id = _upload(client, path)
        raise _Submitted(self._create(client, rows, len(pending), input_file_id))

    def finish(self) -> None:
        """Nada a fazer: sem linha a enviar, não há lote a esquecer."""

    def _write_requests(
        self, path: Path, backend: ProviderBackend, pending: list[tuple[int, str]]
    ) -> None:
        deployment = self._run.deployment()
        size = 0
        with (
            path.open("wb") as file,
            _ProgressBar(total=len(pending), desc="Montando o lote") as pbar,
        ):
            for position, text in pending:
                request = _captured_request(backend, text)
                body = json.loads(request.content)
                if body.get("stream"):
                    msg = "O lote não aceita streaming: tire 'streaming' de model_kwargs."
                    raise ValueError(msg)
                body["model"] = deployment
                api = "responses" if request.path.endswith("/responses") else "chat/completions"
                line = json.dumps(
                    {
                        "custom_id": _custom_id(position),
                        "method": "POST",
                        "url": f"/v1/{api}",
                        "body": body,
                    },
                    ensure_ascii=False,
                )
                size += file.write(line.translate(_LINE_BREAKS).encode() + b"\n")
                if size > _MAX_BYTES:
                    _raise_too_large(len(pending))
                pbar.update()

    def _create(self, client: OpenAI, rows: PendingRows, sent: int, input_file_id: str) -> str:
        """Cria o lote uma vez só, com o estado em disco antes do pedido.

        O Azure não documenta chave de idempotência. A criação exclusiva do
        arquivo deixa um só processo enviar, e o `input_file_id` nele é o que
        permite achar o lote quando a resposta da criação se perde.
        """
        import openai  # noqa: PLC0415 (extra openai opcional)

        state = _State(
            signature=rows.signature,
            texts=_texts_digest(rows.texts),
            created_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            rows=sent,
            input_file_id=input_file_id,
            batch_id=None,
        )
        try:
            with self._run.state_path.open("x", encoding="utf-8") as file:
                json.dump(asdict(state), file)
        except FileExistsError:
            _delete_file(client, input_file_id)
            msg = (
                f"Outro processo está enviando o lote deste checkpoint ({self._run.state_path}). "
                "Nada foi enviado por este; repita o submit_batch para reencontrar aquele lote."
            )
            raise BatchError(msg) from None
        if _hash_or_none(self._run.checkpoint) != self._checkpoint_hash:
            self._run.state_path.unlink()
            _delete_file(client, input_file_id)
            msg = (
                f"O checkpoint {self._run.checkpoint} mudou durante o envio, e nada foi "
                "enviado. Repita o submit_batch para partir do conteúdo novo."
            )
            raise BatchError(msg)

        try:
            # Sem nova tentativa do SDK: a do tempo esgotado criaria um segundo lote.
            batch = client.with_options(max_retries=0).batches.create(
                input_file_id=input_file_id,
                # O valor da documentação do Azure, que é obrigatório e não decide
                # nada: a API de cada pedido sai do `url` da linha.
                endpoint=cast("Any", "/chat/completions"),
                completion_window="24h",
            )
        except openai.APIError as error:
            status = _own_http_status(error)
            # O 429 e o erro definitivo recusam a criação. Nos demais, como o 408 e o
            # 500, e sem status, o lote pode existir.
            if status is not None and (
                status == _HTTP_TOO_MANY_REQUESTS or not _is_recoverable_http_status(status)
            ):
                self._run.state_path.unlink()
                _delete_file(client, input_file_id)
                # Há versão do SDK que deixa o código fora do texto do erro.
                _raise_refused(None, f"{error.code}: {shown_error_text(error)}", error)
            msg = (
                f"O Azure não confirmou a criação do lote ({shown_error_text(error)}). Ela pode ter dado certo: "
                "repita o submit_batch, que procura o lote pelo arquivo de entrada "
                f"{input_file_id} e não envia outro."
            )
            raise BatchError(msg) from error
        self._record(state, batch.id)
        return batch.id

    def _find_batch(self, client: OpenAI, state: _State) -> str:
        """Acha o lote cuja criação não foi confirmada; sem achar, para sem reenviar."""
        for batch in client.batches.list(limit=100):
            if batch.input_file_id == state.input_file_id:
                self._record(state, batch.id)
                return batch.id
        msg = (
            f"Um envio de {state.created_at} não foi confirmado, e a lista de lotes do Azure "
            f"não traz nenhum com o arquivo de entrada {state.input_file_id}. Nada foi "
            "reenviado. Espere alguns minutos e repita; se o portal do Foundry também não "
            f"mostrar o lote, apague {self._run.state_path} para enviar de novo."
        )
        raise BatchError(msg)

    def _record(self, state: _State, batch_id: str) -> None:
        tmp = Path(f"{self._run.state_path}.tmp")
        tmp.write_text(json.dumps(asdict(replace(state, batch_id=batch_id))), encoding="utf-8")
        tmp.replace(self._run.state_path)


class _Collect:
    """Dá a cada linha pendente a resposta que o lote trouxe para ela."""

    def __init__(
        self,
        run: _Run,
        state: _State | None,
        answers: dict[str, bytes],
    ) -> None:
        self._run = run
        self._state = state
        self._answers = answers
        self._rows: PendingRows | None = None
        self._transport = _ReplayTransport()
        self.unanswered = 0

    def offline(self, config: LLMConfig) -> LLMConfig:
        return _offline_config(config, self._transport)

    def plan(self, rows: PendingRows) -> tuple[ProviderBackend, list[bool]]:
        self._rows = rows
        pending = [position for position, _ in _rows_with_text(rows)]
        if self._state is not None:
            _check_state(self._state, rows, self._run.state_path)
            if len(pending) > self._state.rows:
                # Há linha pendente que o lote não levou: o checkpoint que a trazia
                # respondida não foi retomado, e gravar por cima a perderia.
                msg = (
                    f"O checkpoint {self._run.checkpoint} mudou depois do envio do lote "
                    f"{self._state.batch_id}, que levou {self._state.rows} linha(s), e já "
                    "não pode ser retomado. O arquivo não foi alterado, e as respostas nele "
                    "podem ser lidas com read_df. Restaure o arquivo original, com o "
                    ".dataframeit.json ao lado, e recolha de novo."
                )
                raise BatchError(msg)
        elif not _is_saved_run(self._run.checkpoint, rows):
            # Seguir gravaria as linhas vazias por cima das respostas de outra execução.
            msg = (
                f"Não há lote por recolher, e {self._run.checkpoint} não guarda o resultado "
                "deste job. O arquivo não foi alterado. Repita o submit_batch com os argumentos "
                "do resultado que quer."
            )
            raise BatchError(msg)

        answered = [position for position in pending if _custom_id(position) in self._answers]
        self.unanswered = len(pending) - len(answered)
        to_process = list(rows.to_process)
        for position in set(pending).difference(answered):
            to_process[position] = False
        # As linhas são processadas na ordem da base, e o backend recebe só o
        # texto: as respostas saem na mesma ordem.
        remaining = iter(answered)

        def invoke(text: str) -> dict[str, Any]:
            row = json.loads(self._answers.pop(_custom_id(next(remaining))))
            if not _has_response(row):
                error = row.get("error") or {}
                msg = f"O lote não trouxe resposta: {error.get('code')}: {error.get('message')}"
                raise ProviderError(msg)
            self._transport.answer = row["response"]
            try:
                return rows.backend.invoke(text)
            except ProviderUsageLimitError as error:
                # A cota que uma linha encontrou não diz nada sobre as outras, já
                # respondidas, e interromper as deixaria fora do alcance.
                raise ProviderError(
                    shown_error_text(error), status_code=error.status_code
                ) from error

        return ProviderBackend(label=rows.backend.label, invoke=invoke), to_process

    def finish(self) -> None:
        # A falha ao gravar só a assinatura deixa um checkpoint que não se retoma.
        rows = cast("PendingRows", self._rows)
        if self._state is not None and _is_saved_run(self._run.checkpoint, rows):
            _remove_state(self._run.state_path, self._state.batch_id)


def _rows_with_text(rows: PendingRows) -> Iterator[tuple[int, str]]:
    """Posição e texto de cada linha pendente; a sem texto a execução registra sozinha."""
    # O hash da linha sem texto é None.
    texts = zip(rows.df[rows.text_column], rows.texts, rows.to_process, strict=True)
    for position, (text, digest, chosen) in enumerate(texts):
        if chosen and digest is not None:
            yield position, str(text)


def _has_lazy_field(schema: object) -> bool:
    """Se o core schema do pydantic tem, em qualquer nível, um campo lido como iterador."""
    if isinstance(schema, Mapping):
        return schema.get("type") == "generator" or any(map(_has_lazy_field, schema.values()))
    return isinstance(schema, (list, tuple)) and any(map(_has_lazy_field, schema))


def _custom_id(position: int) -> str:
    return f"linha-{position}"


def _captured_request(backend: ProviderBackend, text: str) -> _Captured:
    try:
        backend.invoke(text)
    except _Captured as request:
        return request
    msg = "A chamada ao modelo terminou sem pedido HTTP, e a linha não pode ir no lote."
    raise BatchError(msg)


def _raise_too_large(rows: int) -> NoReturn:
    msg = (
        f"As {rows} linhas pendentes passam do limite de um lote, de {_MAX_REQUESTS} linhas e "
        f"{_MAX_BYTES // 10**6} MB. Divida a base e use um checkpoint_path para cada parte."
    )
    raise ValueError(msg)


def _upload(client: OpenAI, path: Path) -> str:
    """Sobe o arquivo de entrada e espera o Azure processá-lo."""
    # Com o arquivo aberto, o SDK o envia em partes; com o caminho, o lê inteiro.
    with path.open("rb") as content:
        file = client.files.create(file=content, purpose="batch")
    for _ in range(_MAX_FILE_POLLS):
        if str(file.status) not in {"pending", "running"}:
            break
        time.sleep(_FILE_POLL_SECONDS)
        file = client.files.retrieve(file.id)
    return file.id


def _is_saved_run(checkpoint: Path, rows: PendingRows) -> bool:
    """Se o checkpoint em disco é o desta execução, com esta entrada."""
    saved = _read_checkpoint_signature(checkpoint) or {}
    return (
        saved.get("signature") == rows.signature
        and saved.get("texts") == rows.texts
        and saved.get("checkpoint") == _hash_or_none(checkpoint)
    )


def _answers(client: OpenAI, batch: Batch, state_path: Path) -> dict[str, bytes]:
    """As linhas definitivas dos arquivos de resultado, cruas, por `custom_id`.

    Decodificadas, as respostas de um lote inteiro ocupariam várias vezes o arquivo.

    Ficam de fora as falhas que valem novo envio: a transitória e a do pedido que
    o lote expirado ou cancelado não chegou a atender.
    """
    import openai  # noqa: PLC0415 (extra openai opcional)

    answers: dict[str, bytes] = {}
    # O Azure devolve ora null, ora "", no arquivo que não existe.
    for file_id in filter(None, (batch.error_file_id, batch.output_file_id)):
        try:
            content = client.files.content(file_id).content
        except openai.NotFoundError as error:
            msg = (
                f"O arquivo de resultado {file_id} do lote {batch.id} não está mais no Azure. "
                f"Para enviar as linhas de novo, e pagar por elas, apague {state_path}."
            )
            raise BatchError(msg) from error
        # bytes.splitlines só corta em \n e \r; o de str cortaria dentro do texto.
        for line in content.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if _has_response(row):
                retry = _is_recoverable_http_status(row["response"]["status_code"])
            else:
                retry = str((row.get("error") or {}).get("code")).startswith("batch_")
            if not retry:
                answers[row["custom_id"]] = line
    return answers


def _has_response(row: dict[str, Any]) -> bool:
    return bool((row.get("response") or {}).get("status_code"))


def _status_of(batch: Batch) -> BatchStatus:
    # A contagem e os campos dela podem vir nulos enquanto o lote é validado.
    total, completed, failed = (
        getattr(batch.request_counts, name, None) or 0 for name in ("total", "completed", "failed")
    )
    state = str(batch.status).lower()
    return BatchStatus(
        "cancelled" if state == "canceled" else state,
        total,
        completed,
        failed,
    )


def _finished_batch(client: OpenAI, batch_id: str, *, wait: bool) -> Batch:
    """O lote terminado; sem `wait`, o que ainda roda levanta."""
    import openai  # noqa: PLC0415 (extra openai opcional)

    failures = 0
    while True:
        try:
            batch = client.batches.retrieve(batch_id)
        except openai.APIError as error:
            failures += 1
            status = getattr(error, "status_code", None)
            transient = status is None or _is_recoverable_http_status(status)
            if not wait or not transient or failures > _MAX_POLL_FAILURES:
                raise
        else:
            failures = 0
            status = _status_of(batch)
            if status.done:
                return batch
            if not wait:
                msg = (
                    f"O lote {batch_id} ainda não terminou: {status.state}, "
                    f"{status.completed + status.failed} de {status.total} pedidos. Repita o "
                    "collect mais tarde, ou use collect(wait=True) para esperar."
                )
                raise BatchNotReadyError(msg)
        time.sleep(_POLL_SECONDS)


def _batch_errors(batch: Batch) -> list[str]:
    data = batch.errors.data if batch.errors else None
    return [f"{error.code}: {error.message}" for error in data or []]


def _raise_refused(batch_id: str | None, reason: str, cause: Exception | None = None) -> NoReturn:
    name = f"o lote {batch_id}" if batch_id is not None else "o lote"
    msg = f"O Azure recusou {name}, e nenhuma linha foi processada: {reason or 'sem motivo'}."
    if "token_limit_exceeded" in reason:
        msg += (
            " A cota de tokens enfileirados do deployment não comporta este lote agora: espere "
            "os outros lotes terminarem, aumente a cota ou divida a base, com um "
            "checkpoint_path para cada parte."
        )
    msg += " Repita o submit_batch para enviar de novo."
    raise BatchError(msg) from cause


def _delete_file(client: OpenAI, file_id: str) -> None:
    """Apaga o arquivo de entrada que nenhum lote usa; a falha só o deixa no Azure."""
    import openai  # noqa: PLC0415 (extra openai opcional)

    with suppress(openai.APIError):
        client.files.delete(file_id)


def _texts_digest(texts: list[str | None]) -> str:
    return hashlib.sha256(json.dumps(texts).encode()).hexdigest()


def _hash_or_none(path: Path) -> str | None:
    return _file_hash(path) if path.exists() else None


def _read_state(path: Path) -> _State | None:
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        return _State(**json.loads(content))
    except (ValueError, TypeError):
        msg = (
            f"O estado do lote em {path} está ilegível, e um lote pode ter sido enviado. "
            "Confira no portal do Foundry; se não houver lote, apague o arquivo."
        )
        raise BatchError(msg) from None


def _check_state(state: _State, rows: PendingRows, path: Path) -> None:
    if state.signature != rows.signature:
        changed = "outra configuração (prompt, modelo, model_kwargs ou schema)"
    elif state.texts != _texts_digest(rows.texts):
        changed = "outros textos"
    else:
        return
    msg = (
        f"Há um lote por recolher neste checkpoint, enviado com {changed}: "
        f"{state.batch_id or 'não confirmado'} ({path}). Recolha-o com os argumentos com que "
        "foi enviado, use outro checkpoint_path ou apague o arquivo para abandoná-lo."
    )
    raise BatchError(msg)


def _remove_state(path: Path, batch_id: str | None) -> None:
    """Esquece o lote recolhido, sem tocar no estado de outro enviado depois dele."""
    state = _read_state(path)
    if state is not None and state.batch_id == batch_id:
        path.unlink()


def _forget_collected(run: _Run) -> None:
    """Apaga o estado que sobrou de um recolhimento interrompido depois da gravação."""
    state = _read_state(run.state_path)
    if state is None:
        return
    saved = _read_checkpoint_signature(run.checkpoint) or {}
    if state.signature == saved.get("signature") and state.texts == _texts_digest(
        saved.get("texts", [])
    ):
        run.state_path.unlink()
