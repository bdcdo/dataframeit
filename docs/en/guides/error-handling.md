# Error Handling

Configure retries and monitor processing errors. Configuration failures, such as a missing extra or an invalid parameter, raise an exception before the first call to the model, and one that only shows up while building the model or the search, such as a missing endpoint or credential, stops the run at the first row; see [Exceptions](../reference/exceptions.md). This page covers per-row failures, which do not stop the run.

## Status Columns

DataFrameIt automatically adds control columns:

| Column | Values | Description |
|--------|--------|-------------|
| `_dataframeit_status` | `'processed'`, `'error'`, `None` | Processing status; `None` is a row not yet processed |
| `_error_details` | string or `None` | Reason for the error; on a successful row that needed retries, `"Sucesso após N retry(s)"`; on a row with empty text, `"Texto ausente"` |

When no row fails and none records any detail, both columns are removed from the output. Check that the column exists before filtering on it.

## Checking Errors

```python
from dataframeit import dataframeit

result = dataframeit(df, Model, PROMPT)

if '_dataframeit_status' not in result.columns:
    print("No row failed.")
else:
    errors = result[result['_dataframeit_status'] == 'error']
    print(f"Total errors: {len(errors)}")
    for idx, row in errors.iterrows():
        print(f"Row {idx}: {row['_error_details']}")

    success = result[result['_dataframeit_status'] == 'processed']
    success.to_excel('clean_result.xlsx', index=False)
```

## Configuring Retry

DataFrameIt uses exponential backoff for automatic retry:

```python
result = dataframeit(
    df,
    Model,
    PROMPT,
    max_retries=5,        # Total attempts, counting the first one (default: 3)
    base_delay=2.0,       # Wait before the first retry (default: 1.0)
    max_delay=60.0        # Ceiling for the wait (default: 30.0)
)
```

**How backoff works** with the configuration above:

```
Attempt 1: fails → wait 2s
Attempt 2: fails → wait 4s
Attempt 3: fails → wait 8s
Attempt 4: fails → wait 16s
Attempt 5: fails → mark as error
```

The wait before attempt `n + 1` is `min(base_delay × 2^(n-1), max_delay)`, plus up to 10% random jitter so that parallel workers do not repeat the call at the same instant. When the error response asks for a longer wait, through the `retry-after` or `retry-after-ms` header (as in the 429 from OpenAI, Anthropic and Groq) or the `retryDelay` of `RetryInfo` (as in the 429 from Gemini and Vertex AI), the requested wait applies, also capped by `max_delay`. A permanent error ends the row immediately, without exhausting the attempts.

### Provider SDK retries

`max_retries` is the only retry layer: each attempt of a row makes a single API call. The SDKs of the LangChain providers have their own retry loop, and DataFrameIt turns it off in `openai`, `azure_openai`, `azure_ai`, `anthropic`, `anthropic_bedrock`, `bedrock_mantle_anthropic`, `groq`, `google_genai`, `bedrock`, `bedrock_converse`, `google_vertexai`, `google_anthropic_vertex` and `mistralai`. This way, an exhausted quota stops the run on the first error, and a row that fails on a rate limit reduces the workers right after its own attempts, without the SDK waits. With a provider that often answers 429 without asking for a wait, such as Bedrock, raise `max_retries` or `base_delay` so the row waits for the limit window to roll over. In `claude_code`, the CLI runs with `CLAUDE_CODE_MAX_RETRIES=0`, unless the variable has a non-empty value in the environment. With `use_search=True`, `max_retries` applies to each model call of the agent: a retry repeats only the call that failed, and the searches already made are not paid for again. A call that runs out of attempts ends the row, and the retries of every call in the row go into `_error_details`.

To give the retries back to the SDK, pass the integration's parameter in `model_kwargs`, which takes precedence: `max_retries` (in `google_genai`, `google_vertexai`, `google_anthropic_vertex` and `mistralai`, it is the total number of calls, counting the first one; in `google_genai` and `google_vertexai`, also through the `retries` alias) or, in `bedrock` and `bedrock_converse`, a botocore `config` with `retries`. Each DataFrameIt attempt then goes through the SDK loop. Changing `max_retries` or `retries` in `model_kwargs` does not prevent resuming a checkpoint.

`cohere` and the providers outside this list keep the SDK retries. The `codex` runtime and the `antigravity` CLI also retry internally.

## Error Types

### Transient Errors (automatic retry)

- **Rate limit (429)**: Too many requests
- **Timeout**: Server took too long
- **Connection error**: Network issues
- **5xx errors**: Server problems

### Response rejected by validation

- **Validation error**: the response fails the Pydantic model, including custom validators (`model_validator`, `field_validator`)
- **Parsing error**: the response is not valid JSON or did not come in the structured format

With LangChain providers, the next attempt sends the model the rejected response and the list of errors, each with the field path and the rejected value, asking it to answer again fixing those points. Repeating the same prompt tends to repeat the same error. When the response is not JSON, the request carries the parser's error text.

With `claude_code`, `codex` and `antigravity`, the next attempt sends the row's prompt followed by the rejected response, cut at 4,000 characters, and the same correction request. An empty response also counts as rejected. The attempt after a transient error repeats the last request. A rejected row spends the quota of up to `max_retries` calls.

In all three, a validation failure writes to `_error_details` the path and the rule of each error, without the rejected value; path and rule still carry response text when Pydantic puts it there, such as a custom validator's message and, with `claude_code` and `antigravity`, a dict key. A `claude_code` parsing failure only records that the response holds no valid JSON.

With OpenAI, the SDK validates the response inside the call and raises before returning the message; the rejected response and its tokens are read from the HTTP response attached to the error. When no raw response is available, the correction request goes with the prompt, carrying the rejected values. When a later attempt succeeds, tokens from the rejected ones are added to `_input_tokens` and `_output_tokens`, because they are billed too; if every attempt fails, the row gets status `error`, no token count, and `_error_details` names the field and the rule of each error. The tokens the rejected attempts reported still go into the `track_tokens` summary.

### Permanent Errors (no retry)

- **Authentication error (401/403)**: Invalid API key
- **Not found (404)**: model or endpoint unknown to the provider
- **Invalid request** (`BadRequestError`, `InvalidArgument`): a parameter the provider rejects
- **Prompt larger than the context window** (`ContextOverflowError`)
- **Local configuration incompatible with the provider**
- **Budget or turn limit of `claude_code` exhausted** (`max_budget_usd`, `max_turns`)
- **Search agent step limit**: the model kept searching after `max_search_calls` or kept answering outside the Pydantic model. The row fails with `ProviderOutputError`, without repeating the searches; increase `max_search_calls`, ask in the prompt for the agent to answer with what it found, or switch models

### Quota exhausted (stops the run)

OpenAI's `insufficient_quota`, which arrives as HTTP 429, the Tavily plan or pay-as-you-go limit (status 432 or 433) and the Exa credits or budget running out (status 402) are only solved by adding credit to the account. In the Bedrock providers (`bedrock`, `bedrock_converse`, `anthropic_bedrock` and `bedrock_mantle_anthropic`), the same holds for the account service quota (`ServiceQuotaExceededException`, HTTP 400), for which AWS says to resubmit the request later or ask for an increase in Service Quotas, and for the daily token quota (`ThrottlingException` with "per day" in the message), which comes back with the daily renewal or an increase in Service Quotas; the per-minute `ThrottlingException` is still retried and reduces the workers. They become `ProviderUsageLimitError`, without a new attempt: the run stops and leaves the remaining rows without status, for resuming. The run-interrupted warning says to resume once the quota is back, through credit, a plan change or the period renewal in the service account; for the web search quota, it also suggests `use_search=False` or another `search_provider`. See [Failures that stop the run](../reference/exceptions.md#failures-that-stop-the-run).

### Web search errors

A search provider failure arrives as `SearchToolError` (from `dataframeit.search`), with the client error's type and message in its text. The row failure warning points to the Tavily or Exa key and plan, not to the LLM provider's. Its attributes are in [Exceptions](../reference/exceptions.md#errors-during-processing).

## Incremental Processing

For large datasets, save checkpoints during the run and continue from where you left off:

```python
# Saves progress every 100 rows
result = dataframeit(
    df, Model, PROMPT,
    batch_size=100,
    checkpoint_path='partial.xlsx',
)

# If interrupted, load the checkpoint and continue
from dataframeit import read_df

df = read_df('partial.xlsx', Model)
result = dataframeit(df, Model, PROMPT, resume=True)
result.to_excel('complete.xlsx', index=False)
```

!!! tip "How it works"
    With `resume=True`, DataFrameIt processes only rows without `_dataframeit_status`. Rows with `'processed'` or `'error'` are left as they are; to retry errors, clear their status as shown in the section below.

## Reprocessing Errors

```python
from dataframeit import read_df

# Load result with errors
df = read_df('result.xlsx', Model)

# Clear status of error rows to reprocess
df.loc[df['_dataframeit_status'] == 'error', '_dataframeit_status'] = None
df.loc[df['_error_details'].notna(), '_error_details'] = None

# Reprocess only rows without status
result = dataframeit(df, Model, PROMPT, resume=True)
```

## Strategies to Reduce Errors

### 1. Use Rate Limiting

```python
# Prevents rate limit errors
result = dataframeit(
    df, Model, PROMPT,
    rate_limit_delay=1.0  # each worker pauses 1 second after each row
)
```

### 2. Simplify the Model

```python
# Very complex model may fail
class ComplexModel(BaseModel):
    field1: str
    field2: List[SubModel]
    field3: Dict[str, AnotherModel]  # Avoid if possible

# Simpler model = fewer errors
class SimpleModel(BaseModel):
    field1: str
    field2: List[str]
```

### 3. Improve the Prompt

```python
# Vague prompt
BAD_PROMPT = "Analyze the text."

# Clear prompt
GOOD_PROMPT = """
Analyze the text and extract:
1. Overall sentiment (positive, negative, or neutral)
2. Classification confidence (high, medium, or low)

If the text is ambiguous, classify as neutral with low confidence.
"""
```

### 4. Use More Capable Models

```python
# If errors persist, try a more capable model
result = dataframeit(
    df, Model, PROMPT,
    model='gpt-6-sol'  # More capable than gpt-6-luna
)
```
