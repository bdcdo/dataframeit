# Performance

Optimize processing with parallelism, rate limiting, and token tracking.

## Parallel Processing

Use `parallel_requests` to speed up processing. Up to `parallel_requests` rows are in flight at once, and a new row is dispatched as soon as another finishes: a worker that finishes early does not wait for the slowest one.

```python
result = dataframeit(
    df,
    Model,
    PROMPT,
    parallel_requests=5  # 5 simultaneous requests
)
```

### Recommendations by Size

| Dataset | Configuration |
|---------|---------------|
| < 50 rows | `parallel_requests=1` (default) |
| 50-500 rows | `parallel_requests=3` to `5` |
| > 500 rows | `parallel_requests=5` to `10` |

### Auto-reduction on Rate Limits

When a row fails after all attempts with a rate limit error, DataFrameIt halves the cap on rows in flight; the rows already in flight finish:

```
Start: 10 workers
Rate limit detected → 5 workers
Rate limit detected → 2 workers
Rate limit detected → 1 worker
```

With `codex`, the rate limit and the app-server overload are recognized by the error code or status, without reading the message. With `claude_code`, the rate limit (429) and the overload (529) are recognized by the status the SDK reports. With the LangChain providers, the rate limit is recognized by the 429 status or the error class and, when the error carries neither, by the message text; Anthropic's 529 overload also reduces the workers, and 503 does not. The request-limit box in the row failure warning appears for the errors recognized as rate limits in this way, also when there are no workers left to reduce, as in sequential mode.

!!! info "Safety"
    Workers are only **reduced**, never automatically increased. This prevents unexpected costs.

### Per-Row Callback

`on_row_done` receives a `RowResult` for each row processed in this call, including errors, after the row is written to the DataFrame. A row skipped by `resume` is not delivered.

```python
from dataframeit import RowResult, dataframeit

def on_done(row: RowResult) -> None:
    print(row.position, row.index, row.success, row.values)

result = dataframeit(
    df,
    Model,
    PROMPT,
    parallel_requests=5,
    on_row_done=on_done,
)
```

The `RowResult` fields are in the [API reference](../reference/api.md#rowresult).

!!! warning "Worker thread"
    With `parallel_requests` > 1, the callback runs on the worker thread that processed the row while the others keep writing. Whatever it shares (a counter, a queue, a screen) needs its own synchronization, and what it needs from the row comes from the `RowResult`, not from the DataFrame. An exception inside it becomes a warning, and the run continues.

At the end of the run, a `UserWarning` reports the initial and final workers and suggests using the final number in `parallel_requests`.

## Rate Limiting

Use `rate_limit_delay` to prevent rate limit errors:

```python
result = dataframeit(
    df,
    Model,
    PROMPT,
    rate_limit_delay=1.0  # each worker pauses 1 second after each row
)
```

### Calculating Ideal Delay

`rate_limit_delay` is a pause each worker takes after each row completed successfully. With several workers, the pauses run in parallel, and the maximum request rate is `parallel_requests × 60 / rate_limit_delay` per minute. To stay below a limit:

```
delay = 60 × parallel_requests / requests_per_minute

Examples:
- 60 req/min,  1 worker   → delay = 1.0s
- 60 req/min,  5 workers  → delay = 5.0s
- 500 req/min, 5 workers  → delay = 0.6s
```

The actual rate stays below this ceiling, because each call to the model also takes time.

### By Provider

The requests-per-minute limit depends on the model and on the account tier, and changes often. Look up your account's value on the official page and apply the formula above:

- [Google Gemini](https://ai.google.dev/gemini-api/docs/rate-limits)
- [OpenAI](https://developers.openai.com/api/docs/guides/rate-limits)
- [Anthropic](https://platform.claude.com/docs/en/api/rate-limits)
- [Groq](https://console.groq.com/docs/rate-limits)

### Combining with Parallelism

```python
# 5 workers, each pausing 0.5s after each row: up to 600 req/min
result = dataframeit(
    df,
    Model,
    PROMPT,
    parallel_requests=5,
    rate_limit_delay=0.5
)
```

## Checkpoints for Long Runs

On large datasets (thousands of rows, hours of runtime), a kill or crash loses all in-memory progress. Use `batch_size` + `checkpoint_path` to persist the DataFrame every N processed rows:

```python
result = dataframeit(
    df,
    Model,
    PROMPT,
    batch_size=100,
    checkpoint_path="checkpoint.csv",
)
```

The format is inferred from the file extension (`.csv`, `.xlsx`, `.parquet`). On a large dataset, prefer `.csv` or `.parquet`, which save faster: `.xlsx` rebuilds the whole spreadsheet on the first save of each run and, on the following ones, the blocks of rows that changed. In every format, the model's structure fields, that is, list, tuple, `deque`, set, dict, `Sequence`, `AbstractSet`, `Mapping`, `TypedDict`, `NamedTuple` and nested model, are saved as JSON text, sets in a fixed order, and `Enum` values by their value; a `set` or `frozenset` field of submodels already comes out of the run as a list, with the dict of each item, in the order of its JSON text, and comes back as the same list, and the same goes for a set of submodels inside another submodel, a list, a tuple or the values of a dict. A field that holds such a set below the first level is written without pydantic's `model_dump`: in it, a `SerializeAsAny` at any position of the annotation applies to the sets at every position, an item of a subclass declared at another position comes out with the subclass fields, and a serializer placed in the `Annotated` of a type inside the field does not run; a list, dict or tuple that an `Any` field received is also saved as JSON text, and resuming returns it as a list or dict: the tuple of an `Any` field comes back as a list, because JSON does not tell them apart; the text of an `Any` field that would read as a structure, such as `"[1, 2]"`, is saved as quoted JSON text and comes back as the same text, and in CSV and XLSX so is the text the reader would return as a number, a bool or a missing value, such as `"123"`, `"true"`, `"NaN"` and `""`; this way, in CSV, the number and the bool of an `Any` field come back as number and bool also next to a text in the same column. A union of `str` with `int`, `float`, `bool`, `Decimal`, `date`, `datetime`, `time` or `Literal`, such as `Union[float, str]` or `Union[date, str]`, follows the same rule in CSV and XLSX: the text the reader would return as a number, a bool or a missing value, such as `"123"`, `"N/A"` and `""`, is saved with a pair of quotes around it and comes back as the same text, and, in CSV, the number and the bool come back as number and bool next to a text. The date, the time and the `Decimal` of such a union that share a CSV column with a text come back as text, and so does its `Decimal` NaN in both formats, because the cell does not say which of the types wrote it. In XLSX, the whole float of an `Any` field, or of a union with `int` and `float`, such as `2.0`, comes back as the integer `2` next to a text in the same column, because the cell stores only the number. `read_df` turns the structures back, and resuming returns structures and date, time, `datetime`, `Enum`, `int` and `bool` fields with their declared type, also with `strict=True`: a date saved as text, an integer read back as a float and a tuple read back as a list come back as `date`, `int` and `tuple`. CSV and XLSX write an empty string and `None` as the same empty cell. When resuming, that cell comes back as `""` in a text field that does not accept `None`, such as `str` or `str = "default"`, and as `None` in a field that accepts it, such as `Optional[str]` or `str | None = "x"`, never as its default; to keep the `""` of an optional field, use parquet. In a `str` field whose default is `None`, given directly or by a factory, it also comes back as `None`. For a text field that disallows `None` and whose factory reads other fields, CSV and XLSX store in quotes the empty string and any text the reader would return as a number, bool or missing value, such as `"123"` and `"N/A"`. Resuming through `checkpoint_path` and `read_df` with the model use the signature file, when it describes the file being read, to remove the added quotes and preserve any quotes in the original text. An unmarked empty cell still receives the factory value. A validator that turns an answer into `None` in a `str` field gives a value that the field's type rejects. In parquet, resuming flags that `None` for reprocessing. In CSV and XLSX, it flags the field when the validator turns the empty string itself into `None`, and returns `""` when it turns another answer, such as `"N/A"`, into `None`, because the empty cell does not say which of the two was saved. To keep that `None`, declare the field as `Optional[str]`. Parquet stores the empty string and `None` apart, and resuming returns the empty string as it was saved. In CSV, a datetime and a duration in a response are always saved in full, such as `2026-01-02 00:00:00` and `3:00:00`, and resuming returns them with the type of the field; in an `Any` field, or in a union with `str`, they come back as text, and so do a midnight datetime in `Union[date, datetime]` and a negative duration that is not a whole number of days, saved in ISO 8601 (`-PT3H`), which resuming rejects in a field with `strict=True`. A number or a bool that shares the CSV column with a date or a duration, as in `Union[int, date]`, also comes back as text. In XLSX, text that starts with `=` and text equal to an Excel error code, such as `#N/A`, are saved as text, not as a formula or an error. A date or time with a time zone, which XLSX does not accept, and a duration are saved as text, such as `2026-01-02 03:04:05-03:00`, and resuming returns them with the type of the field, with the UTC offset and without the zone name; in an `Any` field, or in a union with `str`, they come back as text, and so does a negative duration in any field, saved in ISO 8601 (`-PT3H`). XLSX does not accept control characters, such as `\x02` and `\x0b`: the file stores a space in place of each one, with one warning per run for each column, and an answer resumed from it carries the space, while the DataFrame returned by the run that received it keeps the original. An Excel cell holds at most 32,767 characters: the file cuts any longer text, with one warning per run for each column, and an answer resumed from it comes back cut; resuming rejects a list, dict or nested model whose JSON was cut, which in an `Any` field or a union with `str` comes back as the cut text. The DataFrame returned by the run stays whole; with answers or texts that long, use `.parquet` or `.csv`. XLSX stores numbers as doubles, and an integer above 2**53 comes back rounded, also with a warning; for ids that large, use CSV or parquet. The NaN of a `float` field, of a union with `float` or of an `Any` field is saved apart from the empty cell of a pending row and of a `None` answer: as the text `NaN` in CSV and XLSX, and as NaN, not null, in parquet, in a column that holds only floats and integers up to 2**53, which come back as floats. Resuming returns it as NaN; in a field that also accepts text, such as `Union[float, str]`, CSV and XLSX save in quotes the text `NaN` that the model returned, and it comes back as text. In parquet, a column that also received a bool, a text or an integer above 2**53 still has the NaN saved as null, which comes back as `None`. CSV and XLSX save as text the `Decimal` of a `Decimal` or `Optional[Decimal]` field, and resuming returns it with every digit and with the trailing zero: `1.10` comes back as `1.10`. The `Decimal` NaN of a field that accepts it, such as `Annotated[Decimal, Field(allow_inf_nan=True)]`, quiet or signaling, is saved as the text `NaN` or `sNaN`, in parquet with the other `Decimal` values of the column also as text, and resuming returns it as a `Decimal` NaN. In parquet, an integer above 2**63 - 1 next to a pending row and an integer above 2**53 next to a float in the same column are not saved, and the checkpoint save fails with a warning. If execution is interrupted, run the same call again with the same input: with `resume=True`, the default, and the file present, execution continues from the checkpoint. On every save, `<checkpoint>.dataframeit.json` is written next to it with the run's signature (prompt, provider, model, `model_kwargs` except credentials, `timeout`, `max_retries`, `retries`, `service_tier` and `prompt_cache_options`, schema, search, and the text and status columns), a hash of each row's text, and a hash of the checkpoint itself. The checkpoint is resumed only when all three match; with another configuration, another input, or a file that is not the one the signature describes, the run warns, starts over, and overwrites it. In a row already concluded, successfully or with an error, the model fields come from the checkpoint, over whatever the input carried in them. In all three formats, the `None` the run saved in a field that accepts `None` comes back as `None`, not as the field's default, as in `str | None = "x"` or `Optional[int] = 5`; the default only fills a field whose column is neither in the input nor in the checkpoint. A field with `exclude=True` is left out of `model_dump`, and the run does not write it: the checkpoint does not bring its column back, which comes back as `None` as in the run, and resuming does not check the field, even when it is required. A field that `model_dump` leaves out depending on the answer, through the field's `exclude_if` or a model `@model_serializer` that drops it from the dump, is not written either in the row where it is left out: its empty cell comes back as `None`, without the default or the empty string, and is not checked, even when the field is required; a cell with a value is checked like any other field's. In CSV and XLSX, the empty cell of such a field comes back as `None` also where the run saved `""`. A `@model_serializer` counts for a field it drops when every field is `None`; a field it drops only for some values is checked like the others. To keep an output corrected by hand as it is, pass it with the status column, and the checkpoint is not read again. In that input, the NaN of an `Any` field in a column with no `None`, such as that of a complete checkpoint read back with `read_df`, counts as the empty cell of a file and comes back as `None`, with a warning; through `checkpoint_path`, it comes back as NaN. A complete output is returned without it, and the column comes back with `output["_dataframeit_status"] = "processed"` (or the name passed in `status_column`). With `resume=False`, the file is ignored and overwritten.

In the signature, the schema is the model's JSON Schema. When the `json_schema_extra` of a field or of a model's `model_config`, nested ones included, holds a function, such as the condition from `field_condition`, or a set with a value that is not an integer, such as `{"in": {"pf", "mei"}}` in a `condition`, the attributes of each field take its place, with the set sorted and the function entered by its qualified name and its code: bytecode, constants and the names it reads. A `functools.partial` enters by the function it wraps and its fixed arguments; an object with `__call__`, by the code of `__call__` and the instance attributes, `__slots__` included, and, when it subclasses a built-in type such as `int` or `NamedTuple`, also by its value; a pandas `DataFrame` or `Series`, by the content of every cell, the index and the column names and dtypes; and a bound method, by the method's code and its owner: an object by its attributes, and the class of a `classmethod` by its name only. Editing the function, the `__call__`, the method or an argument of the `partial`, or changing an attribute of the object, changes the signature, and the run starts over. What the function reads from outside its own code does not enter: with another value in a global variable or in an enclosing scope, another default argument value or another body in a function it calls, the signature is the same, and resuming accepts the rows already concluded, in which the field was asked or skipped by the previous condition. To change the condition through one of these paths, pass `resume=False` or another `checkpoint_path`. The bytecode changes from one minor Python version to another, such as from 3.11 to 3.12, and the checkpoint of a model with a function is not resumed after that change. The same goes for a model that is signed by those attributes with no function at all, such as one with only a set of text in `json_schema_extra`, when one of its fields uses `Literal`, `Annotated` inside another type, `Union` or `Optional`: `Literal` and, from Python 3.13 on, `Annotated` are signed by the code of an internal `typing` function, and the union is signed by the name of its class, which is `UnionType` up to 3.13 and `Union` in 3.14. The cost of the signature, computed before the first row, grows exponentially when the condition is a callable object that holds references to several others, and they reference one another or are shared (when every object references all the others, 7 took 0.3 s and 8 took 2.4 s); in that case, write the condition as a dict or a plain function.

To inspect what has already been processed, `read_df` loads the file with lists, dicts and text in the model's types. That DataFrame also works as input for resuming, and then the file is not read again:

```python
from dataframeit import read_df

partial = read_df("checkpoint.csv", Model)
result = dataframeit(
    partial, Model, PROMPT,
    resume=True, batch_size=100, checkpoint_path="checkpoint.csv",
)
```

When the provider reports a failure that prevents any further row, such as an exhausted usage quota (`ProviderUsageLimitError`), a terminated `codex` runtime (`ProviderAbortError`) or a model that fails to build (`ProviderBuildError`), execution stops dispatching rows, saves the checkpoint, and warns how many rows were left without status. The control columns stay in the output. When running again with `resume=True` processes only the pending rows, and what happens with `reprocess_columns`, is covered in [Failures that stop the run](../reference/exceptions.md#failures-that-stop-the-run).

## Token Tracking

Monitor usage and costs with `track_tokens=True`:

```python
result = dataframeit(
    df,
    Model,
    PROMPT,
    track_tokens=True
)
```

At the end, DataFrameIt logs a summary (always in Portuguese) on the `dataframeit.stats` logger, at INFO level. Without logging configured, the summary goes to stderr; with logging configured, it goes through the application's handlers:

```
============================================================
ESTATISTICAS DE USO
============================================================
Modelo: gpt-6-luna
Total de tokens: 15,432
  - Input:  12,345 tokens
  - Output: 3,087 tokens
------------------------------------------------------------
METRICAS DE THROUGHPUT
------------------------------------------------------------
Tempo total: 45.2s
Workers paralelos: 5
Requisicoes: 100
  - RPM (req/min): 132.7
  - TPM (tokens/min): 20,478
============================================================
```

The throughput section appears only with `parallel_requests > 1`. Cache and reasoning lines appear when the provider reports those tokens. With web search, the summary gains a section on searches and credits; with `claude_code`, the cost reported by the SDK.

To silence the summary and keep the usage columns, raise the logger level:

```python
import logging

logging.getLogger("dataframeit.stats").setLevel(logging.WARNING)
```

### Added Columns

The result records usage per row; the [LLM Reference](../reference/llm-reference.md#automatically-added-columns) defines each column and how to interpret null or zero values in `_cached_input_tokens`.

### Calculating Costs

```python
result = dataframeit(df, Model, PROMPT, track_tokens=True)

# Example: gpt-6-luna prices
price_input = 0.10 / 1_000_000    # $0.10 per 1M tokens
price_output = 0.50 / 1_000_000   # $0.50 per 1M tokens

cost_input = result['_input_tokens'].sum() * price_input
cost_output = result['_output_tokens'].sum() * price_output
total_cost = cost_input + cost_output

print(f"Estimated cost: ${total_cost:.4f}")
```

## Prompt Caching

Every row repeats the same start of the request: the Pydantic model's schema and the part of the prompt before `{texto}`. API providers bill that prefix at a discount when it is already cached, and dataframeit builds the requests to take advantage of it:

| Provider | What dataframeit does |
|---|---|
| `anthropic` | Marks the end of the fixed part of the prompt with `cache_control`. The row's text goes in a following block, outside the cache. With web search, each agent step also marks the end of the conversation, and the next one reads the text and the previous searches from the cache; with a custom `base_url`, this second mark is not sent. |
| `openai` | From GPT-5.6 on, marks the end of the fixed part with `prompt_cache_breakpoint`. Without web search, it also sends `prompt_cache_options` with `mode: "explicit"`, and the row's text is not written to the cache; with search, OpenAI's default mode writes the conversation of each step, which the next one reads. On earlier models, prefix caching is automatic and writing has no extra cost. On all of them, it sends `prompt_cache_key`, the same for every row, which on models before GPT-5.6 helps the requests reach the same server. With a custom `base_url` (a server compatible with the OpenAI API, or Azure), none of this is sent on its own; see [Cache on Azure](providers.md#prompt-cache-and-usage). |
| `google_genai` | Gemini's implicit caching is automatic; the prefix is already identical across rows. |
| `claude_code` | Marks the end of the fixed part of the prompt with `cache_control`, up to before the last word that precedes `{texto}`. The CLI marks the schema and the end of the request, with a 5-minute lifetime, which takes precedence over `ENABLE_PROMPT_CACHING_1H`. `DISABLE_PROMPT_CACHING=1` in the environment turns both off. |

For caching to work, put `{texto}` at the **end** of the prompt, as dataframeit already does when the template has no `{texto}`. Whatever comes after `{texto}` changes with each row and is not read by another one. Short prefixes stay out too: each provider has a minimum size, usually between 512 and 4096 tokens, depending on the model.

On Anthropic, writing to the cache costs 1.25 times the input price, and reading, at most a tenth of it. With web search, the input costs slightly more when the agent does not search, or searches only once with a short text; otherwise, it costs less.

On OpenAI, from GPT-5.6 on, writing also costs 1.25 times the input price, and reading, 0.1 or 0.05 times, depending on the model. The minimum is 1,024 tokens, counting the schema and the fixed part: below it, a call without search pays the regular input price. The `prompt_cache_options` you pass in `model_kwargs` prevails, and the mark on the fixed part stays: `ttl: "12h"`, only on the Responses API (without web search, also pass `use_responses_api=True`), keeps the cache longer and writes at 2.5 times the price. With web search, do not use `mode: "explicit"`, which takes the conversation between steps out of the cache.

### Which cache option to use

GPT-5.6 and later, on Azure or on an OpenAI regional host, needs an option from you, `prompt_cache_options`, inside `model_kwargs`:

| Where the model runs | Without web search | With `use_search=True` |
|---|---|---|
| OpenAI (`api.openai.com`), any model | Nothing to pass | Nothing to pass |
| OpenAI on a regional host (`base_url` with `eu.api.openai.com`, for example), GPT-5.6 and later | `{'mode': 'explicit'}` | `{'mode': 'implicit'}` |
| Azure, GPT-5.6 and later, pay-as-you-go (including `service_tier='flex'`) | `{'mode': 'explicit'}` | `{'mode': 'implicit'}` |
| Azure, GPT-6 and later, provisioned (PTU) | `{'mode': 'explicit'}` | `{'mode': 'implicit'}` |
| Azure, GPT-5.6 provisioned (PTU) | Do not pass it | Do not pass it |
| Azure, models before GPT-5.6 | Do not pass it: error 400 on every row | Do not pass it: error 400 on every row |
| Other Foundry models (DeepSeek, Grok, Llama, Mistral) | Do not pass it | Do not pass it |
| `anthropic`, `google_genai`, `codex`, `claude_code`, `antigravity` | Do not pass it: the option is OpenAI's | Do not pass it: the option is OpenAI's |

On Azure, what counts is the model the deployment runs, not the deployment's name. If you do not know which one it is, do not pass the option: extraction works the same, it just costs more. The full example is in [Cache on Azure](providers.md#prompt-cache-and-usage).

To check, run about 5 rows with `parallel_requests=1`: with 1,024 tokens or more of schema and fixed part, `_cached_input_tokens` should be above zero from the second row on.

The `_cached_input_tokens` column (with `track_tokens=True`) shows how many input tokens came from the cache in each row. With the `codex` and `antigravity` providers, the runtime itself handles caching.

## Throughput Metrics

The throughput section of the summary above shows the effective requests and tokens per minute. Use these numbers to calibrate `parallel_requests` and `rate_limit_delay` to your account's limits.

## Optimized Configurations

### For Maximum Speed

```python
result = dataframeit(
    df,
    Model,
    PROMPT,
    parallel_requests=10,     # Many workers
    rate_limit_delay=0.0,     # No delay
    max_retries=5,            # Aggressive retry
    track_tokens=True
)
```

### For Stability

```python
result = dataframeit(
    df,
    Model,
    PROMPT,
    parallel_requests=3,      # Few workers
    rate_limit_delay=1.0,     # Conservative delay
    max_retries=3,
    base_delay=2.0,
    track_tokens=True
)
```

### For Economy

On Azure OpenAI, the [batch](azure-batch.md) costs half the price, with a 24-hour target.

```python
result = dataframeit(
    df,
    Model,
    PROMPT,
    parallel_requests=1,      # Sequential
    rate_limit_delay=1.5,     # High delay
    model='gpt-6-luna',       # Cheap model
    track_tokens=True
)
```
