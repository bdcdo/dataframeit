# Providers

Configure different LLM providers: the local tools Claude Code, Codex and Antigravity, which use the account's subscription, or the APIs, through LangChain.

## Supported Providers

| Provider | Identifier | Current models | Default model |
|----------|------------|----------------|---------------|
| Claude Code | `claude_code` | Models and aliases accepted by Claude Code (`sonnet`, `haiku`, `opus`) | Chosen by the runtime |
| OpenAI Codex (experimental) | `codex` | Models supported by the bundled runtime | Chosen by the runtime |
| Antigravity | `antigravity` | Models listed by `agy models` | Chosen by the runtime |
| OpenAI | `openai` | gpt-6-luna, gpt-6-sol, gpt-6-astra | `gpt-6-luna` |
| Google | `google_genai` | gemini-3.8-flash, gemini-3.6-flash, gemini-3.5-flash-lite | `gemini-3.8-flash` |
| Anthropic | `anthropic` | claude-sonnet-5, claude-opus-5-5, claude-haiku-4-5 | `claude-sonnet-5` |
| Groq | `groq` | openai/gpt-oss-120b, openai/gpt-oss-20b | `openai/gpt-oss-120b` |
| Cohere | `cohere` | [Cohere catalog](https://docs.cohere.com/docs/models) | Pass `model` |
| Mistral | `mistralai` | [Mistral catalog](https://docs.mistral.ai/getting-started/models/) | Pass `model` |

Without `provider`, dataframeit uses `openai` with `gpt-6-luna`. With `provider` and no `model`, it uses that provider's default model from the table; providers without a default model require `model`. Any other provider accepted by LangChain's `init_chat_model` also works, as long as the `langchain-<provider>` package is installed.

## Which provider to choose

| Situation | Provider | Why |
|-----------|----------|-----|
| Claude Code, Codex or Antigravity subscription, no API key | `claude_code`, `codex` or `antigravity` | They use the tool's local authentication and the subscription's quota; they do not support web search |
| Getting started, or high volume at low cost | `openai` (default) | `gpt-6-luna` has the lowest price per token among the models with prices listed below |
| Free tier for testing | `groq` | Free per-minute limits on each model |
| A harder task that the default model handles poorly | larger model from the same provider (`gpt-6-sol`, `claude-opus-5-5`) | Costs more per token; compare on a sample first |
| Data that must stay in Brazil | Vertex AI, Bedrock or Azure | See [Brazilian region](#brazilian-region-sao-paulo) |
| Web search | any provider via LangChain | `claude_code`, `codex` and `antigravity` do not support `use_search=True` |

Before processing the whole dataset, run a sample of 20 to 50 rows and check the result and the cost in the statistics summary.

## Claude Code

The `claude_code` provider uses the [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python), which runs the Claude Code CLI. Authentication is Claude Code's own: the credentials of a login done with a Claude Code installation on the machine (the CLI shipped with the extra is not on `PATH`), or `ANTHROPIC_API_KEY`. The `api_key` parameter is ignored.

```bash
pip install dataframeit[claude-code]
```

```python
result = dataframeit(
    df,
    Model,
    PROMPT,
    provider='claude_code',
    model='haiku',
    model_kwargs={'max_budget_usd': 0.25, 'effort': 'low'},
)
```

In `model_kwargs`, the provider reads `max_turns` (default 1), `max_budget_usd` (default 0.50) and `effort`; other keys are ignored. `max_budget_usd` caps the spending of each attempt: since an empty or off-schema answer is retried with the correction request, a row can spend up to `max_retries` times that value. The CLI runs with `CLAUDE_CODE_MAX_RETRIES=0`, and retries are left to the row's `max_retries`; a variable with a non-empty value in the environment takes precedence. The CLI skips the extra request that would title the session, and the fixed part of the prompt is marked for the [cache](performance.md#prompt-caching). `use_search=True` is not supported.

Row text is treated as untrusted content. The run has no tools, no user or project settings and uses `--strict-mcp-config`, so MCP servers and `permissions.allow` rules configured in Claude Code do not reach it. An `@path` or a `/command`, in the text or in the prompt template, goes to the model as text, with CLI 2.1.248 or later. A row that exceeds `max_budget_usd` or `max_turns` ends in a final error, with no retry.

With `track_tokens=True`, the summary at the end of the run shows the cost reported by the SDK, including retried attempts and rows that failed.

## OpenAI Codex (Experimental)

The `codex` provider uses the [official Python SDK](https://github.com/openai/codex/tree/main/sdk/python) and remains experimental. For extra installation, runtime selection, and local file-backed authentication, see [Installation](../getting-started/installation.md).

```python
result = dataframeit(
    df,
    Model,
    PROMPT,
    provider='codex',                  # no model: the runtime chooses
    model_kwargs={'effort': 'medium'},
    parallel_requests=3,
)
```

The model receives only your prompt and the schema. DataFrameIt adds no instruction of its own: if the row text may contain orders to the model, say in the prompt that it is data to analyse, not instructions to follow. Codex's coding-agent prompt and the machine's date, time zone and folder are not sent: if the extraction depends on today's date, write it in the prompt.

For this provider, `model_kwargs` accepts only `effort` and `timeout`. `effort` takes one of the values the SDK declares: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, and `ultra`; each model accepts only some of them. `timeout` is the deadline, in seconds, for each attempt, from opening the thread to the end of the turn, with a default of 600: a turn that does not finish in time is interrupted, the attempt fails with `ProviderTransientError`, and the row is retried according to `max_retries`. If the deadline runs out before the app-server answers the request that opens the thread or the turn, the app-server is shut down and the run stops with `ProviderAbortError`; rows without a status are left for `resume=True`. With `timeout=None`, there is no deadline. Changing `timeout` does not prevent resuming a checkpoint. `use_search=True` is not supported. The Pydantic model must have fields at the root and use the [JSON Schema subset accepted by Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs#supported-schemas); `RootModel`, `Any`, dynamic-key `dict` fields, validation keywords outside the subset, such as those of fixed tuples, sets, and `min_length`/`max_length` on strings, `format` values outside the supported list, such as those of `bytes`, `Path`, `AnyUrl`, and `UUID4`, and `pattern` values with lookahead, lookbehind, or backreferences, such as the one pydantic before 2.14 generates for `Decimal`, are rejected during preflight. Keys that do not constrain the value, such as custom annotations in `json_schema_extra` and the `examples` and `deprecated` metadata, are dropped from the schema sent, with a warning listing them; the response is still validated by the Pydantic model. Authentication configured during installation comes from `auth.json`, so do not pass `api_key` to `dataframeit()`.

With `model`, the library checks at startup, through a thread with no turn, that the runtime resolved the requested model, and fails before the first row if it did not; without `model`, a warning says which model will be used. A turn that the runtime reroutes to another model is interrupted, and the row fails. `effort` is sent with each turn and does not come back in the runtime's response, so it is not checked.

The error of a failed turn is classified by the code the runtime sends: overload, rate limiting, missing flex-tier capacity, HTTP 429, and 5xx are retried; an exhausted usage quota and a terminated runtime interrupt the run, as described in [Checkpoints](performance.md#checkpoints-for-long-runs). When a later attempt succeeds, tokens from the failed ones count toward the row's usage.

An empty response, or one the Pydantic model rejects, is retried with the correction request: the schema sent does not carry custom validators, and a rejected row spends up to `max_retries` turns of the quota. See [Response rejected by validation](error-handling.md#response-rejected-by-validation).

DataFrameIt keeps one `codex app-server` per DataFrame run and opens one ephemeral thread per attempt of each row. At the end of each attempt, DataFrameIt sends `thread/unsubscribe`. The app-server unloads the thread as soon as it is idle and has no subscribers, releasing its WebSocket connection to the model. Every run uses isolated `CODEX_HOME` and workspace directories, and `HOME` points to the same directory, so that user skills, such as those in `~/.agents/skills`, stay out of the run (on Windows, where the user folder does not come from `HOME`, this isolation has not been verified); `auth.json` is the only file from Codex's persistent state linked into the runtime, which still inherits the other process environment variables. The link is a symbolic link, and a token renewed by the runtime is written to the original file. Where the system does not allow symbolic links, as on Windows without Developer Mode, DataFrameIt uses a hard link and warns: both the runtime and `codex login` refuse to write a hard-linked file, so login fails until the run ends, and a token renewed in the meantime is lost and requires signing in again. A `dataframeit-codex-*` directory with a hard link to `auth.json`, left next to it by a forcibly killed run, is removed by the next run. While one run uses the credential, another DataFrameIt run with the same `auth.json` fails before starting the runtime; this prevents concurrent refresh without affecting `parallel_requests` within the active run. This lock coordinates DataFrameIt instances only, so do not run the Codex CLI with the same credential until processing finishes. Web search, shell access, MCP servers, subagents, image viewing, questions to the user, and the sleep tool are disabled, as is the runtime's unbounded retry of failed connections, which would leave the turn waiting forever; a row that cannot connect fails with a transient error and is retried according to `max_retries`. Approvals are denied, and the read-only sandbox blocks writes. At the start of a run, DataFrameIt reads the account's model catalog, or the runtime's bundled one when the download fails, and passes it to the runtime without the fields that enable code mode (`exec` and `wait`), the experimental tools, and `apply_patch`; the model therefore receives the request with no tools at all. The catalog is read once per run and does not change during it.

## Antigravity

The `antigravity` provider calls the Antigravity CLI (`agy`) once per attempt of each row and uses the quota of the account signed in to Antigravity. There is no extra to install: install the Antigravity CLI, run `agy install` to put `agy` on the `PATH`, and sign in with `agy login`. When the executable is not on the `PATH` or has another name, point the `DATAFRAMEIT_ANTIGRAVITY_CLI` variable to it. Before the first row, the library runs `agy login --status` and fails with `ProviderConfigurationError` if the CLI is not signed in. Do not pass `api_key`: the provider rejects it with `ProviderConfigurationError`.

```python
result = dataframeit(
    df,
    Model,
    PROMPT,
    provider='antigravity',
    model='claude-sonnet-5-5',         # no model: the account's default model
    model_kwargs={'effort': 'low'},
    parallel_requests=3,
)
```

`agy models` lists the accepted models, such as `gemini-4-neon-high` and `claude-sonnet-5-5-low`. In `model_kwargs`, the provider accepts only `effort` (`none`, `low`, `medium`, `high`, `xhigh` or `max`) and `timeout`, and rejects the other keys before starting. `timeout` is the deadline, in seconds, of each attempt, with a default of 600: an attempt that does not finish in time fails with `ProviderTransientError` and is retried according to `max_retries`; with `timeout=None`, there is no deadline. `use_search=True` is not supported.

The Pydantic model's schema goes to the CLI in `--json-schema`, and the response is validated by the model; a response that fails validation, or that does not arrive, is retried with the correction request.

Row text is treated as untrusted content. The CLI cannot remove the agent's tools, so the call runs in `plan` mode, with the `permissions.allow` rules from the user's settings cleared, in an empty temporary folder. In this mode, the tools that read files, open URLs or run commands ask for permission, and the CLI without a terminal denies the request; a row in which the agent tries to use them ends without a response and is retried. Web search remains available to the agent, and Antigravity's `deny` rules do not block it. Tools from MCP servers configured in Antigravity have not been checked under this isolation: disable them (`agy mcp disable`) before processing sensitive data.

An exhausted subscription quota (429 with "quota reached") stops the run, which can be resumed with `resume=True` once the quota renews, as described in [Checkpoints](performance.md#checkpoints-for-long-runs). The rate limit (429) and the overload (529) reduce the workers; 5xx, 408 and 409 are retried, and the other errors with a status are final; an error without a status is retried.

Each call carries the Antigravity agent's system prompt: in December 2026, that was 15 to 25 thousand input tokens per row, which count against the quota. Each row is also saved as a conversation in Antigravity; `agy conversations clean` deletes them.

## OpenAI (Default)

```bash
pip install dataframeit[openai]
export OPENAI_API_KEY="your-key"
```

```python
# Default - no need to specify
result = dataframeit(df, Model, PROMPT)

# With a more advanced model
result = dataframeit(
    df, Model, PROMPT,
    provider='openai',
    model='gpt-6-sol',
    model_kwargs={
        'reasoning_effort': 'medium'
    }
)
```

### Recommended Models

| Model | Use | Price (1M tokens, input / output) |
|-------|-----|-----------------------------------|
| `gpt-6-luna` | High volume, focused tasks | $0.10 / $0.50 |
| `gpt-6-sol` | Complex and agentic tasks | $2.00 / $10.00 |
| `gpt-6-astra` | Maximum quality | $10.00 / $50.00 |

## Google Gemini

```bash
pip install dataframeit[google]
export GOOGLE_API_KEY="your-key"
```

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='google_genai'  # uses gemini-3.8-flash
)

# With extra parameters
result = dataframeit(
    df, Model, PROMPT,
    provider='google_genai',
    model='gemini-3.5-flash-lite',
    model_kwargs={
        'thinking_level': 'low'
    }
)
```

### Recommended Models

| Model | Use | Price (1M tokens, input / output) |
|-------|-----|-----------------------------------|
| `gemini-3.8-flash` | General use, newest | $0.75 / $3.75 through 12/31/2026; $1.50 / $7.50 from 2027 |
| `gemini-3.6-flash` | General use | $0.75 / $3.75 through 12/31/2026; $1.50 / $7.50 from 2027 |
| `gemini-3.5-flash-lite` | High volume, economical | $0.30 / $2.50 |

## Anthropic Claude

```bash
pip install dataframeit[anthropic]
export ANTHROPIC_API_KEY="your-key"
```

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='anthropic'  # uses claude-sonnet-5
)

# With max_tokens
result = dataframeit(
    df, Model, PROMPT,
    provider='anthropic',
    model='claude-opus-5-5',
    model_kwargs={
        'max_tokens': 4096
    }
)
```

### Recommended Models

| Model | Use | Price (1M tokens, input / output) |
|-------|-----|-----------------------------------|
| `claude-sonnet-5` | General use, speed and quality | $2.00 / $10.00 |
| `claude-opus-5-5` | Maximum quality, agentic | $4.00 / $20.00 |
| `claude-haiku-4-5` | Fast, economical | $1.00 / $5.00 |

### Structured output

In direct calls and in the search agent, the answer comes through Anthropic's native structured output (`output_config.format`), which constrains generation to the Pydantic model's schema. It accepts only part of JSON Schema, and the answer comes through tool calling when the model has a free-key `dict` field, `extra="allow"`, `Any`, a recursive reference, or a fixed-length tuple, or has more than 24 optional fields or more than 16 unions (`X | None` counts, list items included), summed across submodels, with a submodel used in more than one field counted once per field. Value constraints the API does not accept, such as `ge`, `le`, and `max_length`, are left out of the schema sent and are still validated by Pydantic. Models without structured output (Claude 3.x and earlier, Sonnet 4, and Opus 4), already retired on the Anthropic API, answer through tool calling, for a Messages API-compatible gateway that still serves them.

With native output, an answer the Pydantic model rejects goes back to the model with the correction request. In the search agent, the correction happens within the same run, without repeating the searches, and after `max_retries` rejected answers the row ends with `ProviderOutputError`, without another attempt.

With tool calling, the answer tool is never forced: several models (Claude Opus 5.5, Sonnet 5.5, Fable 5.1 and 5.2, Mythos 5.1 and 5.2) reject the forced tool with a 400 error, and on the models that accept it the forced answer would come without reasoning. A system message asks for the answer through the tool, and an answer that comes without it goes back to the model with the correction request. In the search agent, the agent only searches, and the answer comes from a final call that carries the searches in its context; the correction repeats only that call, without redoing the searches. The row's attempts, of the agent and of the final call, count toward the `max_retries` limit, and the row's usage, trace, and `search_count` add up the calls.

### Claude on Microsoft Foundry (Azure)

Microsoft Foundry serves Claude through Anthropic's Messages API. Use `provider='anthropic'` with the `AnthropicFoundry` client, from the Anthropic SDK that the `anthropic` extra installs, in `model_kwargs`. The `model` is the deployment name.

```python
from anthropic import AnthropicFoundry
from azure.identity import DefaultAzureCredential, get_bearer_token_provider  # pip install azure-identity

token = get_bearer_token_provider(DefaultAzureCredential(), 'https://ai.azure.com/.default')

result = dataframeit(
    df, Model, PROMPT,
    provider='anthropic',
    model='claude-opus-5-5',  # deployment name
    model_kwargs={
        'client': AnthropicFoundry(
            resource='<your-resource>',
            azure_ad_token_provider=token,
            timeout=600,
        ),
    },
)
```

With an API key, replace `azure_ad_token_provider` with `api_key` (or export `ANTHROPIC_FOUNDRY_API_KEY`). Mythos models accept only the Entra ID token.

- `resource` builds the endpoint `https://<your-resource>.services.ai.azure.com/anthropic/`; for another endpoint, pass `base_url` instead.
- Pass `timeout` to the client. Without it, the SDK refuses a non-streaming call when the model's `max_tokens` is high, with the error "Streaming is required for operations that may take longer than 10 minutes".
- Use the client, not `base_url` with `api_key` directly in `model_kwargs`: only `AnthropicFoundry` sends the key in the `x-api-key` header that Foundry authenticates it with; `ChatAnthropic` would send it as `Authorization: Bearer`.
- Name the deployment after the model ID, which is the name the portal suggests. With another name, including one derived from the ID that langchain-anthropic does not list (such as a variant with a `-fast` suffix), the integration does not recognize the model: the default `max_tokens` drops to 4096 (pass `max_tokens` in `model_kwargs`), and `reasoning_effort` does not turn thinking on.

Structured output follows the rules in the section above: Foundry accepts Claude's native output (`output_config.format`). The OpenAI models and the other Foundry models are in [Microsoft Azure](#microsoft-azure).

### Claude on Bedrock and Vertex AI

Claude is also served through AWS and Google Cloud, and structured output follows the rules above according to the provider's LangChain integration:

| `provider` | Integration | Native output | Cache of the prompt's fixed part |
|---|---|---|---|
| `anthropic_bedrock` (`bedrock-runtime`) and `bedrock_mantle_anthropic` (Mantle) | `ChatAnthropicBedrock` and `ChatAnthropicMantle`, from `langchain-aws[anthropic]` | Yes, when the schema fits and the model has structured output in the `langchain-aws` profile | Yes |
| `bedrock_converse` | `ChatBedrockConverse`, from `langchain-aws` | As above, with the Anthropic SDK installed (`langchain-aws[anthropic]`), which provides the sanitized schema | Yes, with the Converse `cachePoint` block |
| `bedrock` | `ChatBedrock`, from `langchain-aws` | No: the answer comes through tool calling | Yes |
| `google_anthropic_vertex` | `ChatAnthropicVertex`, from `langchain-google-vertexai` | No: the answer comes through tool calling | Yes |

On `anthropic_bedrock` and `bedrock_mantle_anthropic`, web search also caches the conversation of each agent step ([Prompt Caching](performance.md#prompt-caching)).

Outside native output, the answer tool is not forced, as above. On `bedrock_converse` and `bedrock`, Claude is recognized by the provider in the ID (`global.anthropic.claude-opus-5-5`); with an application inference profile (ARN), pass `provider='anthropic'` in `model_kwargs`, which `langchain-aws` requires. On `anthropic_bedrock` and `bedrock_mantle_anthropic`, the ARN has no profile in `langchain-aws`, and the answer comes through the tool; on `bedrock_converse`, the profile comes from `base_model_id`. Bedrock accepts only 12 optional fields in native output, not 24; above that, the answer comes through the tool. `provider='google_vertexai'` serves only Gemini.

```python
# pip install "langchain-aws[anthropic]"
result = dataframeit(
    df, Model, PROMPT,
    provider='anthropic_bedrock',
    model='global.anthropic.claude-sonnet-5',
    model_kwargs={'region_name': 'sa-east-1'},
)
```

## Groq

```bash
pip install dataframeit[groq]
export GROQ_API_KEY="your-key"
```

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='groq'  # uses openai/gpt-oss-120b
)

# Faster/cheaper model
result = dataframeit(
    df, Model, PROMPT,
    provider='groq',
    model='openai/gpt-oss-20b'
)
```

### Recommended Models

Production:

| Model | Context | Throughput | Use |
|-------|---------|-----------|-----|
| `openai/gpt-oss-120b` | 131K | ~500 t/s | General use, reasoning |
| `openai/gpt-oss-20b` | 131K | ~1000 t/s | Faster than 120b, low cost |

Preview (may change or be discontinued):

| Model | Use |
|-------|-----|
| `qwen/qwen3.8-27b` | Qwen 3.8, thinking and instruct modes |

!!! note "Availability and free tier"
    Groq offers a free tier with per-minute request limits per model. The model catalog changes frequently (especially `preview` models); check [console.groq.com/docs/models](https://console.groq.com/docs/models) for the current list and limits.

## Cohere

```bash
pip install langchain-cohere
export COHERE_API_KEY="your-key"
```

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='cohere',
    model='command-r-plus'
)
```

## Mistral

```bash
pip install langchain-mistralai
export MISTRAL_API_KEY="your-key"
```

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='mistralai',
    model='mistral-large-latest'
)
```

## Microsoft Azure

Azure serves the OpenAI models and the other Microsoft Foundry models (DeepSeek, Grok, Llama, Mistral and others) through three paths, all with an API key or a Microsoft Entra ID token. Claude on Azure goes through Anthropic's Messages API, with `provider='anthropic'`: see [Claude on Microsoft Foundry](#claude-on-microsoft-foundry-azure). To serve from Brazil, provision the resource in the "Brazil South" region, as in [Brazilian region](#brazilian-region-sao-paulo).

| Path | `provider` | Models | Package |
|------|------------|--------|---------|
| [Azure OpenAI](#azure-openai) | `azure_openai` | OpenAI models | `langchain-openai` (`openai` extra) |
| [v1 endpoint](#v1-endpoint) | `openai` with `base_url` | OpenAI models and the other Foundry models | `langchain-openai` (`openai` extra) |
| [langchain-azure-ai](#langchain-azure-ai) | `azure_ai` | The same as the v1 endpoint | `langchain-azure-ai` |

In all of them, the name that selects the model is the deployment name, given when the model is deployed in the portal.

### Azure OpenAI

```bash
pip install dataframeit[openai]
export AZURE_OPENAI_API_KEY="your-key"
export AZURE_OPENAI_ENDPOINT="https://<your-resource>.openai.azure.com/"
export OPENAI_API_VERSION="<api-version>"
```

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='azure_openai',
    model='gpt-6-luna',  # the model ID
    model_kwargs={'azure_deployment': '<deployment-name>'},
)
```

With Microsoft Entra ID, without a key, pass the function that returns the token in `azure_ad_token_provider`:

```python
from azure.identity import DefaultAzureCredential, get_bearer_token_provider  # pip install azure-identity

token = get_bearer_token_provider(DefaultAzureCredential(), 'https://cognitiveservices.azure.com/.default')

result = dataframeit(
    df, Model, PROMPT,
    provider='azure_openai',
    model='gpt-6-luna',
    model_kwargs={
        'azure_endpoint': 'https://<your-resource>.openai.azure.com/',
        'azure_deployment': '<deployment-name>',
        'api_version': '<api-version>',
        'azure_ad_token_provider': token,
    },
)
```

- Pass the model ID in `model` and the deployment name in `azure_deployment`. langchain-openai uses the ID to choose between Chat Completions and the Responses API: with GPT-6, the search agent goes through the Responses API, and there `dataframeit` sends the deployment name instead of the ID. Without `azure_deployment`, `model` is the deployment name.
- The API version (`OPENAI_API_VERSION` or `api_version`) changes often, and the Responses API needs a version that has it. Check the latest one at [aka.ms/azure-openai-api-versions](https://aka.ms/azure-openai-api-versions). To avoid depending on the version, use the [v1 endpoint](#v1-endpoint); `azure_openai` with `api_version='v1'` does not reach it.

For large datasets with no rush, [Azure OpenAI Batch](azure-batch.md) costs half the price.

### v1 endpoint

The resource's v1 endpoint follows the OpenAI API, without a version, and Microsoft recommends it for new integrations. Use `provider='openai'` with the resource's `base_url` and the deployment name in `model`:

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='openai',
    model='<deployment-name>',
    model_kwargs={'base_url': 'https://<your-resource>.openai.azure.com/openai/v1/'},
    api_key='your-key',  # or export OPENAI_API_KEY
)
```

With Microsoft Entra ID, pass the token function as `api_key`, inside `model_kwargs`:

```python
model_kwargs={
    'base_url': 'https://<your-resource>.openai.azure.com/openai/v1/',
    'api_key': get_bearer_token_provider(DefaultAzureCredential(), 'https://ai.azure.com/.default'),
}
```

A Foundry resource has the same endpoint at `https://<your-resource>.services.ai.azure.com/openai/v1/`.

### Other Foundry models

DeepSeek, Grok, Llama, Mistral and the other models sold by Foundry go through the same [v1 endpoint](#v1-endpoint), with `provider='openai'` and the deployment name in `model`:

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='openai',
    model='<deployment-name>',  # e.g. DeepSeek-V4
    model_kwargs={'base_url': 'https://<your-resource>.services.ai.azure.com/openai/v1/'},
    api_key='your-key',
)
```

The direct call asks for the answer in the schema (`response_format` `json_schema`), and the search agent forces the answer tool. A model that accepts neither fails with a 400 error on every row: run a sample before the whole dataset.

### langchain-azure-ai

The `azure_ai` provider uses `AzureAIOpenAIApiChatModel` from [langchain-azure-ai](https://pypi.org/project/langchain-azure-ai/), which reaches the same v1 endpoint and takes the Azure credential directly. The package is not in dataframeit's extras:

```python
# pip install langchain-azure-ai
result = dataframeit(
    df, Model, PROMPT,
    provider='azure_ai',
    model='<deployment-name>',
    model_kwargs={
        'endpoint': 'https://<your-resource>.services.ai.azure.com/openai/v1',
        'credential': DefaultAzureCredential(),  # or the key
    },
)
```

With an Entra ID credential (such as `DefaultAzureCredential()`), with `project_endpoint` instead of `endpoint` or with `api_version`, the integration turns on the Responses API by default; for a model that does not accept it, such as those outside OpenAI, pass `use_responses_api=False`. Without `credential` or `api_key`, it uses `OPENAI_API_KEY` from the environment and sends it to the Azure endpoint.

### Prompt cache and usage

On models before GPT-5.6, Azure caches the repeated prefix of the calls on its own, with no charge for writing. From GPT-5.6 on, by default it writes up to the end of the message, including the row's text: from 1,024 tokens on, the write may be billed on every row, and no other row benefits from it.

The deployment name may not tell which model it runs, and Azure answers 400 to the cache options on models before GPT-5.6. That is why `dataframeit` does not send them on its own. If your deployment runs GPT-5.6 or later, pass `prompt_cache_options`, and `dataframeit` also marks the end of the prompt's fixed part (the table with every case is in [Which cache option to use](performance.md#which-cache-option-to-use)):

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='azure_openai',
    model='gpt-6-luna',
    model_kwargs={
        'azure_deployment': '<deployment-name>',
        'prompt_cache_options': {'mode': 'explicit'},  # with use_search=True, 'implicit'
    },
)
```

- Without web search, use `'explicit'`: only the fixed part goes to the cache, if it and the schema add up to 1,024 tokens or more.
- With web search, use `'implicit'`: each agent step reads the text and the previous searches from the cache.
- On the [v1 endpoint](#v1-endpoint), the option is the same, in `model_kwargs`.
- On provisioned deployments (PTU), only GPT-6 and later accept the options; do not pass them with GPT-5.6.
- Run a sample before the full dataset: Microsoft does not say which `api_version` values accept the options. Adding them does not invalidate an existing checkpoint.

The tokens read from the cache go into `cached_input_tokens`, as with OpenAI. `dataframeit` does not send Azure the `prompt_cache_key`, which Microsoft recommends only for models before GPT-5.6.

### Flex processing

With `service_tier='flex'` in `model_kwargs`, Azure charges half the price for a slower response with no capacity guarantee. The step-by-step setup, the models and the wait parameters are in [Flex Processing](flex.md#azure).

## Brazilian region (São Paulo)

The providers above use global public endpoints. To serve from Brazil, for latency, data residency or regulatory reasons, use one of the three options below. In all of them, `dataframeit` forwards `model_kwargs` straight to LangChain. Azure is in [Microsoft Azure](#microsoft-azure), and Claude on Azure in [Claude on Microsoft Foundry](#claude-on-microsoft-foundry-azure).

### Vertex AI (Gemini in `southamerica-east1`)

The `google_vertexai` provider uses the `google_genai` package (`pip install "dataframeit[google]"`), with Google Cloud credentials:

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='google_vertexai',
    model='gemini-3.8-flash',
    model_kwargs={
        'project': '<gcp-project-id>',
        'location': 'southamerica-east1',
    },
)
```

Authentication:

```bash
gcloud auth application-default login
# OR
export GOOGLE_APPLICATION_CREDENTIALS=/path/service-account.json
```

Without `project`, `GOOGLE_CLOUD_PROJECT` from the environment applies and, without it, the credentials' project. Without `location`, `GOOGLE_CLOUD_LOCATION` from the environment applies and, without it, the `global` region. `GOOGLE_API_KEY` and `GEMINI_API_KEY` in the environment do not change the authentication. A Vertex AI express mode key, passed in `api_key`, only applies without `project` and `location` in `model_kwargs` and without those four variables in the environment.

### AWS Bedrock (`sa-east-1`)

```bash
pip install langchain-aws
aws configure  # or export AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
```

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='bedrock_converse',
    model='global.anthropic.claude-sonnet-5',
    model_kwargs={'region_name': 'sa-east-1'},
)
```

On Bedrock, the Converse API only accepts Claude Sonnet 5 through an inference profile, and in `sa-east-1` the only profile offered is the global one (`global.`), which may process the request outside Brazil. If data residency is a requirement, check in the Bedrock console which models the region offers with a regional profile.

For the legacy Bedrock API (non-converse), switch to `provider='bedrock'` keeping the same `model_kwargs`. The newer API (`bedrock_converse`) is recommended for new projects.

With Claude, `bedrock_converse` uses native structured output and prompt caching, like `anthropic_bedrock`; see [Claude on Bedrock and Vertex AI](#claude-on-bedrock-and-vertex-ai).

### Azure (Brazil South)

Provision the Azure OpenAI or Foundry resource in the "Brazil South" region in the Azure portal: the resource endpoint is then in Brazil. The setup is in [Microsoft Azure](#microsoft-azure). When deploying, choose the "Standard" deployment type, which processes the request within the resource's geography. "Global" types may process it in any Azure region, and "Data Zone" types within a Microsoft-defined zone (US, European Union or Asia-Pacific): both may process it outside Brazil. See [deployment types](https://learn.microsoft.com/azure/ai-foundry/openai/how-to/deployment-types).

!!! note "Prices change"
    Prices in the tables above are standard-tier list prices per 1M tokens, with already announced changes shown in the table itself. Check current prices on the providers' official websites.

## Passing API Key Directly

If you prefer not to use environment variables:

```python
result = dataframeit(
    df, Model, PROMPT,
    provider='openai',
    api_key='sk-...'  # Your key directly
)
```

!!! warning "Security"
    Avoid putting API keys directly in code. Prefer environment variables.

## Common Parameters (model_kwargs)

| Parameter | Description | Providers |
|-----------|-------------|-----------|
| `temperature` | Creativity. dataframeit sends no default value | Model-dependent: several current models reject it (e.g. Claude Sonnet 5, OpenAI GPT-6 with reasoning and o-series) |
| `top_p` | Nucleus sampling | Model-dependent, like `temperature` |
| `max_tokens` | Output limit | Providers via LangChain |
| `service_tier` | Processing tier; `flex` charges half the price ([Flex Processing](flex.md)) | `openai`, `azure_openai`, `google_genai`, `google_vertexai` |

The `claude_code`, `codex` and `antigravity` providers do not use these parameters: `codex` and `antigravity` accept only `effort` and `timeout` and reject the other keys before starting; `claude_code` reads only `max_turns`, `max_budget_usd` and `effort` and ignores the rest.
