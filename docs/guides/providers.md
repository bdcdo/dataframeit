# Provedores

Configure diferentes provedores de LLM: as ferramentas locais Claude Code, Codex e Antigravity, que usam a assinatura da conta, ou as APIs, via LangChain.

## Provedores Suportados

| Provider | Identificador | Modelos atuais | Modelo padrão |
|----------|---------------|----------------|---------------|
| Claude Code | `claude_code` | Modelos e aliases aceitos pelo Claude Code (`sonnet`, `haiku`, `opus`) | Escolhido pelo runtime |
| OpenAI Codex (experimental) | `codex` | Modelos suportados pelo runtime empacotado | Escolhido pelo runtime |
| Antigravity | `antigravity` | Modelos listados por `agy models` | Escolhido pelo runtime |
| OpenAI | `openai` | gpt-6-luna, gpt-6-sol, gpt-6-astra | `gpt-6-luna` |
| Google | `google_genai` | gemini-3.8-flash, gemini-3.6-flash, gemini-3.5-flash-lite | `gemini-3.8-flash` |
| Anthropic | `anthropic` | claude-sonnet-5, claude-opus-5-5, claude-haiku-4-5 | `claude-sonnet-5` |
| Groq | `groq` | openai/gpt-oss-120b, openai/gpt-oss-20b | `openai/gpt-oss-120b` |
| Cohere | `cohere` | [Catálogo da Cohere](https://docs.cohere.com/docs/models) | Informe `model` |
| Mistral | `mistralai` | [Catálogo da Mistral](https://docs.mistral.ai/getting-started/models/) | Informe `model` |

Sem `provider`, o dataframeit usa `openai` com `gpt-6-luna`. Com `provider` e sem `model`, usa o modelo padrão do provider da tabela; para providers sem modelo padrão, `model` é obrigatório. Qualquer outro provider aceito pelo `init_chat_model` do LangChain também funciona, desde que o pacote `langchain-<provider>` esteja instalado.

## Qual provedor escolher

| Situação | Provedor | Por quê |
|----------|----------|---------|
| Assinatura do Claude Code, do Codex ou do Antigravity, sem chave de API | `claude_code`, `codex` ou `antigravity` | Usam a autenticação local da ferramenta e a cota da assinatura; não suportam busca web |
| Começar, ou volume alto com custo baixo | `openai` (padrão) | O `gpt-6-luna` tem o menor preço por token entre os modelos com preço listado abaixo |
| Free tier para testar | `groq` | Limites gratuitos por minuto em cada modelo |
| Tarefa mais difícil que o modelo padrão resolve mal | modelo maior do mesmo provider (`gpt-6-sol`, `claude-opus-5-5`) | Custa mais por token; compare numa amostra antes |
| Dados que precisam ficar no Brasil | Vertex AI, Bedrock ou Azure | Ver [Servidor no Brasil](#servidor-no-brasil-sao-paulo) |
| Busca web | qualquer provider via LangChain | `claude_code`, `codex` e `antigravity` não suportam `use_search=True` |

Antes de processar o dataset inteiro, rode uma amostra de 20 a 50 linhas e confira o resultado e o custo no resumo de estatísticas.

## Claude Code

O provider `claude_code` usa o [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python), que executa o Claude Code CLI. A autenticação é a do próprio Claude Code: as credenciais de um login feito numa instalação do Claude Code na máquina (o CLI que o extra traz não fica no `PATH`), ou `ANTHROPIC_API_KEY`. O parâmetro `api_key` é ignorado.

```bash
pip install dataframeit[claude-code]
```

```python
resultado = dataframeit(
    df,
    Model,
    PROMPT,
    provider='claude_code',
    model='haiku',
    model_kwargs={'max_budget_usd': 0.25, 'effort': 'low'},
)
```

Em `model_kwargs`, o provider lê `max_turns` (padrão 1), `max_budget_usd` (padrão 0.50) e `effort`; outras chaves são ignoradas. `max_budget_usd` é o teto de gasto de cada tentativa: como uma resposta vazia ou fora do schema é tentada de novo, com o pedido de correção, uma linha pode gastar até `max_retries` vezes esse valor. O CLI roda com `CLAUDE_CODE_MAX_RETRIES=0`, e a nova tentativa fica com o `max_retries` da linha; a variável com valor no ambiente prevalece. O CLI não faz o pedido extra que daria título à sessão, e a parte fixa do prompt vai marcada para o [cache](performance.md#cache-de-prompt). `use_search=True` não é suportado.

O texto das linhas é tratado como conteúdo não confiável. A execução roda sem ferramentas, sem os settings de usuário e de projeto e com `--strict-mcp-config`, de modo que servidores MCP e regras `permissions.allow` configurados no Claude Code não chegam a ela. Um `@caminho` ou um `/comando`, no texto ou no template do prompt, vai ao modelo como texto, com o CLI 2.1.248 ou posterior. Uma linha que estoura `max_budget_usd` ou `max_turns` termina em erro definitivo, sem nova tentativa.

Com `track_tokens=True`, o resumo ao fim da execução mostra o custo informado pelo SDK, somando as tentativas re-tentadas e as linhas que falharam.

## OpenAI Codex (Experimental)

O provider `codex` usa o [SDK Python oficial](https://github.com/openai/codex/tree/main/sdk/python) e permanece experimental. Para instalar o extra, entender qual runtime é executado e configurar a autenticação local em arquivo, consulte [Instalação](../getting-started/installation.md).

```python
resultado = dataframeit(
    df,
    Model,
    PROMPT,
    provider='codex',                  # sem model: o runtime escolhe
    model_kwargs={'effort': 'medium'},
    parallel_requests=3,
)
```

O modelo recebe só o seu prompt e o schema. O DataFrameIt não acrescenta instrução própria: se o texto das linhas pode trazer ordens ao modelo, escreva no prompt que ele é dado a analisar, e não instrução a seguir. O prompt de agente de programação do Codex, a data, o fuso e a pasta da máquina não vão: se a extração depende da data de hoje, escreva-a no prompt.

Para esse provider, `model_kwargs` aceita somente `effort` e `timeout`. O `effort` recebe um dos valores que o SDK declara: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` e `ultra`; cada modelo aceita só parte deles. O `timeout` é o prazo, em segundos, de cada tentativa, da abertura da thread ao fim do turno, com padrão de 600: o turno que não termina no prazo é interrompido, a tentativa falha com `ProviderTransientError` e a linha é repetida conforme `max_retries`. Se o prazo acaba antes de o app-server responder à abertura da thread ou do turno, o app-server é encerrado e a execução para com `ProviderAbortError`; as linhas sem status ficam para `resume=True`. Com `timeout=None`, não há prazo. Trocar o `timeout` não impede retomar um checkpoint. `use_search=True` não é suportado. O modelo Pydantic deve ter campos no nível raiz e usar o [subconjunto de JSON Schema aceito por Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs#supported-schemas); `RootModel`, `Any`, campos `dict` com chaves dinâmicas, keywords de validação fora do subconjunto, como as de tuplas fixas, `set` e `min_length`/`max_length` em texto, `format` fora da lista suportada, como os de `bytes`, `Path`, `AnyUrl` e `UUID4`, e `pattern` com lookahead, lookbehind ou referência a grupo, como o que o pydantic anterior à 2.14 gera para `Decimal`, são rejeitados no preflight. Chaves que não restringem o valor, como as anotações próprias em `json_schema_extra` e os metadados `examples` e `deprecated`, são descartadas do schema enviado, com um aviso que as lista; a resposta continua validada pelo modelo Pydantic. A autenticação configurada durante a instalação vem de `auth.json`, portanto não passe `api_key` ao `dataframeit()`.

Com `model`, a biblioteca confere na abertura, por uma thread sem turno, que o runtime resolveu o modelo pedido, e falha antes da primeira linha se não resolveu; sem `model`, um aviso diz qual modelo será usado. Um turno que o runtime reroteia para outro modelo é interrompido, e a linha falha. O `effort` vai em cada turno e não volta na resposta do runtime, então não é conferido.

O erro de um turno que falha é classificado pelo código que o runtime envia: sobrecarga, limite de requisições, falta de capacidade no tier flex, HTTP 429 e 5xx são repetidos; a cota de uso esgotada e o runtime encerrado interrompem a execução, como descrito em [Checkpoints](performance.md#checkpoints-em-execucoes-longas). Quando uma tentativa seguinte dá certo, os tokens das que falharam entram no uso da linha.

A resposta vazia ou que o modelo Pydantic recusa é tentada de novo, com o pedido de correção: o schema enviado não leva os validadores próprios, e uma linha recusada gasta até `max_retries` turnos da cota. Ver [Resposta recusada pela validação](error-handling.md#resposta-recusada-pela-validacao).

O DataFrameIt mantém um `codex app-server` por execução do DataFrame e abre uma thread efêmera por tentativa de cada linha. Ao fim de cada tentativa, o DataFrameIt envia `thread/unsubscribe`. O app-server descarrega a thread assim que ela fica inativa e sem assinantes, liberando a conexão WebSocket com o modelo. Cada execução usa `CODEX_HOME` e workspace isolados, e `HOME` aponta para o mesmo diretório, para que skills do usuário, como as de `~/.agents/skills`, não entrem na execução (no Windows, onde a pasta do usuário não vem de `HOME`, esse isolamento não foi verificado); `auth.json` é o único arquivo do estado persistente do Codex vinculado ao runtime, que ainda herda as outras variáveis de ambiente do processo. O vínculo é um link simbólico, e o token que o runtime renova é gravado no arquivo original. Onde o sistema não permite o link simbólico, como no Windows sem o Modo de Desenvolvedor, o DataFrameIt usa um hard link e avisa: o runtime e o `codex login` se recusam a gravar um arquivo com hard link, portanto o login falha até a execução terminar, e um token renovado nesse período se perde e exige novo login. A pasta `dataframeit-codex-*` com hard link para o `auth.json`, deixada ao lado dele por uma execução morta à força, é removida pela execução seguinte. Enquanto uma execução usa a credencial, outra execução do DataFrameIt com o mesmo `auth.json` falha antes de iniciar o runtime; isso impede refresh concorrente sem afetar `parallel_requests` dentro da execução ativa. Esse lock coordena somente instâncias do DataFrameIt, portanto não execute o Codex CLI com a mesma credencial até o processamento terminar. Busca web, shell, servidores MCP, sub-agentes, visualização de imagens, perguntas ao usuário e a ferramenta de pausa ficam desativados, assim como a repetição sem limite da conexão que falha, que deixaria o turno esperando para sempre; a linha sem conexão falha com erro transitório e é repetida conforme `max_retries`. Aprovações são negadas e o sandbox somente leitura bloqueia escrita. No início da execução, o DataFrameIt lê o catálogo de modelos da conta, ou o embutido no runtime quando o download falha, e o passa ao runtime sem os campos que ligam o code mode (`exec` e `wait`), as ferramentas experimentais e o `apply_patch`; assim o modelo recebe o request sem nenhuma ferramenta. O catálogo é lido uma vez por execução e não muda durante ela.

## Antigravity

O provider `antigravity` chama o CLI do Antigravity (`agy`) uma vez por tentativa de cada linha e usa a cota da conta logada no Antigravity. Não há extra para instalar: instale o CLI do Antigravity, rode `agy install` para pôr o `agy` no `PATH` e faça o login com `agy login`. Com o executável fora do `PATH` ou com outro nome, aponte a variável `DATAFRAMEIT_ANTIGRAVITY_CLI` para ele. Antes da primeira linha, a biblioteca roda `agy login --status` e falha com `ProviderConfigurationError` se o CLI não tem login. Não passe `api_key`: o provider a recusa com `ProviderConfigurationError`.

```python
resultado = dataframeit(
    df,
    Model,
    PROMPT,
    provider='antigravity',
    model='claude-sonnet-5-5',         # sem model: o modelo padrão da conta
    model_kwargs={'effort': 'low'},
    parallel_requests=3,
)
```

`agy models` lista os modelos aceitos, como `gemini-4-neon-high` e `claude-sonnet-5-5-low`. Em `model_kwargs`, o provider aceita somente `effort` (`none`, `low`, `medium`, `high`, `xhigh` ou `max`) e `timeout`, e recusa as outras chaves antes de começar. O `timeout` é o prazo, em segundos, de cada tentativa, com padrão de 600: a tentativa que não termina no prazo falha com `ProviderTransientError` e é repetida conforme `max_retries`; com `timeout=None`, não há prazo. `use_search=True` não é suportado.

O schema do modelo Pydantic vai ao CLI em `--json-schema`, e a resposta é validada pelo modelo; a que não passa, ou que não vem, é tentada de novo, com o pedido de correção.

O texto das linhas é tratado como conteúdo não confiável. O CLI não permite tirar as ferramentas do agente, e por isso a chamada roda no modo `plan`, com as regras `permissions.allow` das configurações do usuário anuladas, numa pasta temporária vazia. Nesse modo, as ferramentas que leem arquivos, abrem URLs ou rodam comandos pedem permissão, e o CLI sem terminal nega o pedido; a linha em que o agente tenta usá-las termina sem resposta e é tentada de novo. A busca na web continua disponível ao agente, e as regras `deny` do Antigravity não a bloqueiam. Ferramentas de servidores MCP configurados no Antigravity não foram verificadas nesse isolamento: desative-os (`agy mcp disable`) antes de processar dados sensíveis.

A cota da assinatura esgotada (429 com "quota reached") interrompe a execução, que pode ser retomada com `resume=True` quando a cota renovar, como descrito em [Checkpoints](performance.md#checkpoints-em-execucoes-longas). O rate limit (429) e a sobrecarga (529) reduzem os workers; os 5xx, o 408 e o 409 são repetidos, e os outros erros com status são definitivos; o erro sem status é repetido.

Cada chamada leva o prompt de sistema do agente do Antigravity: em dezembro de 2026, foram de 15 a 25 mil tokens de entrada por linha, que contam na cota. Cada linha também fica salva como conversa no Antigravity; `agy conversations clean` as apaga.

## OpenAI (Padrão)

```bash
pip install dataframeit[openai]
export OPENAI_API_KEY="sua-chave"
```

```python
# Padrão - não precisa especificar
resultado = dataframeit(df, Model, PROMPT)

# Com modelo mais avançado
resultado = dataframeit(
    df, Model, PROMPT,
    provider='openai',
    model='gpt-6-sol',
    model_kwargs={
        'reasoning_effort': 'medium'
    }
)
```

### Modelos Recomendados

| Modelo | Uso | Preço (1M tokens, input / output) |
|--------|-----|-----------------------------------|
| `gpt-6-luna` | Alto volume, tarefas focadas | $0.10 / $0.50 |
| `gpt-6-sol` | Tarefas complexas e agênticas | $2.00 / $10.00 |
| `gpt-6-astra` | Máxima qualidade | $10.00 / $50.00 |

## Google Gemini

```bash
pip install dataframeit[google]
export GOOGLE_API_KEY="sua-chave"
```

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='google_genai'  # usa gemini-3.8-flash
)

# Com parâmetros extras
resultado = dataframeit(
    df, Model, PROMPT,
    provider='google_genai',
    model='gemini-3.5-flash-lite',
    model_kwargs={
        'thinking_level': 'low'
    }
)
```

### Modelos Recomendados

| Modelo | Uso | Preço (1M tokens, input / output) |
|--------|-----|-----------------------------------|
| `gemini-3.8-flash` | Uso geral, mais recente | $0.75 / $3.75 até 31/12/2026; $1.50 / $7.50 a partir de 2027 |
| `gemini-3.6-flash` | Uso geral | $0.75 / $3.75 até 31/12/2026; $1.50 / $7.50 a partir de 2027 |
| `gemini-3.5-flash-lite` | Alto volume, econômico | $0.30 / $2.50 |

## Anthropic Claude

```bash
pip install dataframeit[anthropic]
export ANTHROPIC_API_KEY="sua-chave"
```

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='anthropic'  # usa claude-sonnet-5
)

# Com max_tokens
resultado = dataframeit(
    df, Model, PROMPT,
    provider='anthropic',
    model='claude-opus-5-5',
    model_kwargs={
        'max_tokens': 4096
    }
)
```

### Modelos Recomendados

| Modelo | Uso | Preço (1M tokens, input / output) |
|--------|-----|-----------------------------------|
| `claude-sonnet-5` | Uso geral, velocidade e qualidade | $2.00 / $10.00 |
| `claude-opus-5-5` | Máxima qualidade, agêntico | $4.00 / $20.00 |
| `claude-haiku-4-5` | Rápido, econômico | $1.00 / $5.00 |

### Saída estruturada

Na chamada direta e no agente de busca, a resposta vem pela saída estruturada nativa da Anthropic (`output_config.format`), que restringe a geração ao schema do modelo Pydantic. Ela aceita só parte do JSON Schema, e a resposta vem por tool calling quando o modelo tem campo `dict` de chaves livres, `extra="allow"`, `Any`, referência recursiva ou tupla de tamanho fixo, ou passa de 24 campos opcionais ou de 16 uniões (`X | None` conta, inclusive em item de lista), somados os submodelos, e o submodelo usado em mais de um campo conta uma vez por campo. Restrições de valor que a API não aceita, como `ge`, `le` e `max_length`, saem do schema enviado e continuam validadas pelo Pydantic. Os modelos sem a saída estruturada (Claude 3.x e anteriores, Sonnet 4 e Opus 4), já aposentados na API da Anthropic, respondem por tool calling, para o caso de um gateway compatível com a Messages API que ainda os sirva.

Na saída nativa, a resposta que o modelo Pydantic recusa volta ao modelo com o pedido de correção. No agente de busca, a correção acontece dentro da mesma execução, sem repetir as buscas, e depois de `max_retries` respostas recusadas a linha termina com `ProviderOutputError`, sem nova tentativa.

Com tool calling, a ferramenta da resposta não é forçada em nenhum modelo: vários (Claude Opus 5.5, Sonnet 5.5, Fable 5.1 e 5.2, Mythos 5.1 e 5.2) recusam a ferramenta forçada com erro 400, e nos que a aceitam a resposta forçada sairia sem raciocínio. Uma mensagem de sistema pede a resposta pela ferramenta, e a resposta que vem sem ela volta ao modelo com o pedido de correção. No agente de busca, o agente só busca, e a resposta sai de uma chamada final que leva as buscas no contexto; a correção repete só essa chamada, sem refazer as buscas. As tentativas da linha, do agente e da chamada final, somam no teto de `max_retries`, e o uso, o trace e o `search_count` da linha somam as chamadas.

### Claude no Microsoft Foundry (Azure)

O Microsoft Foundry serve o Claude pela Messages API da Anthropic. Use `provider='anthropic'` com o cliente `AnthropicFoundry`, do SDK da Anthropic que o extra `anthropic` instala, em `model_kwargs`. O `model` é o nome do deployment.

```python
from anthropic import AnthropicFoundry
from azure.identity import DefaultAzureCredential, get_bearer_token_provider  # pip install azure-identity

token = get_bearer_token_provider(DefaultAzureCredential(), 'https://ai.azure.com/.default')

resultado = dataframeit(
    df, Model, PROMPT,
    provider='anthropic',
    model='claude-opus-5-5',  # nome do deployment
    model_kwargs={
        'client': AnthropicFoundry(
            resource='<seu-recurso>',
            azure_ad_token_provider=token,
            timeout=600,
        ),
    },
)
```

Com chave de API, troque `azure_ad_token_provider` por `api_key` (ou exporte `ANTHROPIC_FOUNDRY_API_KEY`). Os modelos Mythos aceitam só o token do Entra ID.

- `resource` monta o endpoint `https://<seu-recurso>.services.ai.azure.com/anthropic/`; para outro endpoint, passe `base_url` no lugar dele.
- Passe `timeout` ao cliente. Sem ele, o SDK recusa a chamada sem streaming quando o `max_tokens` do modelo é alto, com o erro "Streaming is required for operations that may take longer than 10 minutes".
- Use o cliente, e não `base_url` com `api_key` direto em `model_kwargs`: só o `AnthropicFoundry` manda a chave no cabeçalho `x-api-key`, com que o Foundry a autentica; o `ChatAnthropic` a mandaria como `Authorization: Bearer`.
- Dê ao deployment o ID do modelo, que é o nome que o portal sugere. Com outro nome, inclusive um derivado do ID que o langchain-anthropic não lista (como uma variante com sufixo `-fast`), a integração não reconhece o modelo: o `max_tokens` padrão cai para 4096 (passe `max_tokens` em `model_kwargs`), e o `reasoning_effort` não liga o thinking.

A saída estruturada segue as regras da seção acima: o Foundry aceita a saída nativa (`output_config.format`) do Claude. Os modelos da OpenAI e os outros modelos do Foundry estão em [Microsoft Azure](#microsoft-azure).

### Claude no Bedrock e no Vertex AI

O Claude também chega pela AWS e pelo Google Cloud, e a saída estruturada segue as regras acima conforme a integração LangChain do provider:

| `provider` | Integração | Saída nativa | Cache da parte fixa do prompt |
|---|---|---|---|
| `anthropic_bedrock` (`bedrock-runtime`) e `bedrock_mantle_anthropic` (Mantle) | `ChatAnthropicBedrock` e `ChatAnthropicMantle`, do `langchain-aws[anthropic]` | Sim, quando o schema cabe e o modelo tem a saída estruturada no perfil do `langchain-aws` | Sim |
| `bedrock_converse` | `ChatBedrockConverse`, do `langchain-aws` | Como acima, com o SDK da Anthropic instalado (`langchain-aws[anthropic]`), de onde vem o schema saneado | Sim, com o bloco `cachePoint` do Converse |
| `bedrock` | `ChatBedrock`, do `langchain-aws` | Não: a resposta vem por tool calling | Sim |
| `google_anthropic_vertex` | `ChatAnthropicVertex`, do `langchain-google-vertexai` | Não: a resposta vem por tool calling | Sim |

No `anthropic_bedrock` e no `bedrock_mantle_anthropic`, a busca web também guarda no cache a conversa de cada passo do agente ([Cache de Prompt](performance.md#cache-de-prompt)).

Fora da saída nativa, a ferramenta da resposta não é forçada, como acima. No `bedrock_converse` e no `bedrock`, o Claude é reconhecido pelo fornecedor do ID (`global.anthropic.claude-opus-5-5`); com um perfil de inferência de aplicação (ARN), passe `provider='anthropic'` em `model_kwargs`, que o `langchain-aws` exige. No `anthropic_bedrock` e no `bedrock_mantle_anthropic`, o ARN não tem perfil no `langchain-aws`, e a resposta vem pela ferramenta; no `bedrock_converse`, o perfil vem do `base_model_id`. O Bedrock aceita na saída nativa só 12 campos opcionais, e não 24; acima disso, a resposta vem pela ferramenta. O `provider='google_vertexai'` serve só o Gemini.

```python
# pip install "langchain-aws[anthropic]"
resultado = dataframeit(
    df, Model, PROMPT,
    provider='anthropic_bedrock',
    model='global.anthropic.claude-sonnet-5',
    model_kwargs={'region_name': 'sa-east-1'},
)
```

## Groq

```bash
pip install dataframeit[groq]
export GROQ_API_KEY="sua-chave"
```

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='groq'  # usa openai/gpt-oss-120b
)

# Modelo mais rápido/econômico
resultado = dataframeit(
    df, Model, PROMPT,
    provider='groq',
    model='openai/gpt-oss-20b'
)
```

### Modelos Recomendados

Produção:

| Modelo | Contexto | Throughput | Uso |
|--------|----------|-----------|-----|
| `openai/gpt-oss-120b` | 131K | ~500 t/s | Uso geral, raciocínio |
| `openai/gpt-oss-20b` | 131K | ~1000 t/s | Mais rápido que o 120b, custo baixo |

Preview (podem mudar ou ser descontinuados):

| Modelo | Uso |
|--------|-----|
| `qwen/qwen3.8-27b` | Qwen 3.8, modos thinking e instruct |

!!! note "Disponibilidade e free tier"
    O Groq oferece free tier com limites de requisições por minuto por modelo. A lista de modelos muda com frequência (especialmente os `preview`); verifique [console.groq.com/docs/models](https://console.groq.com/docs/models) para o catálogo atual e limites.

## Cohere

```bash
pip install langchain-cohere
export COHERE_API_KEY="sua-chave"
```

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='cohere',
    model='command-r-plus'
)
```

## Mistral

```bash
pip install langchain-mistralai
export MISTRAL_API_KEY="sua-chave"
```

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='mistralai',
    model='mistral-large-latest'
)
```

## Microsoft Azure

O Azure serve os modelos da OpenAI e os outros modelos do Microsoft Foundry (DeepSeek, Grok, Llama, Mistral e outros) por três caminhos, todos com chave de API ou com o token do Microsoft Entra ID. O Claude no Azure vai pela Messages API da Anthropic, com `provider='anthropic'`: veja [Claude no Microsoft Foundry](#claude-no-microsoft-foundry-azure). Para servir do Brasil, provisione o recurso na região "Brazil South", como em [Servidor no Brasil](#servidor-no-brasil-sao-paulo).

| Caminho | `provider` | Modelos | Pacote |
|---------|------------|---------|--------|
| [Azure OpenAI](#azure-openai) | `azure_openai` | Modelos da OpenAI | `langchain-openai` (extra `openai`) |
| [Endpoint v1](#endpoint-v1) | `openai` com `base_url` | Modelos da OpenAI e os outros modelos do Foundry | `langchain-openai` (extra `openai`) |
| [langchain-azure-ai](#langchain-azure-ai) | `azure_ai` | Os mesmos do endpoint v1 | `langchain-azure-ai` |

Em todos eles, o nome que escolhe o modelo é o do deployment, dado ao implantar o modelo no portal.

### Azure OpenAI

```bash
pip install dataframeit[openai]
export AZURE_OPENAI_API_KEY="sua-chave"
export AZURE_OPENAI_ENDPOINT="https://<seu-recurso>.openai.azure.com/"
export OPENAI_API_VERSION="<versão-da-api>"
```

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='azure_openai',
    model='gpt-6-luna',  # o ID do modelo
    model_kwargs={'azure_deployment': '<nome-do-deployment>'},
)
```

Com o Microsoft Entra ID, sem chave, passe a função que devolve o token em `azure_ad_token_provider`:

```python
from azure.identity import DefaultAzureCredential, get_bearer_token_provider  # pip install azure-identity

token = get_bearer_token_provider(DefaultAzureCredential(), 'https://cognitiveservices.azure.com/.default')

resultado = dataframeit(
    df, Model, PROMPT,
    provider='azure_openai',
    model='gpt-6-luna',
    model_kwargs={
        'azure_endpoint': 'https://<seu-recurso>.openai.azure.com/',
        'azure_deployment': '<nome-do-deployment>',
        'api_version': '<versão-da-api>',
        'azure_ad_token_provider': token,
    },
)
```

- Passe em `model` o ID do modelo e em `azure_deployment` o nome do deployment. O langchain-openai escolhe pelo ID entre a Chat Completions e a Responses API: com o GPT-6, o agente de busca vai pela Responses API, e nela o `dataframeit` manda o nome do deployment no lugar do ID. Sem `azure_deployment`, o `model` é o nome do deployment.
- A versão da API (`OPENAI_API_VERSION` ou `api_version`) muda com frequência, e a Responses API pede uma versão que a tenha. Confira a mais recente em [aka.ms/azure-openai-api-versions](https://aka.ms/azure-openai-api-versions). Para não depender da versão, use o [endpoint v1](#endpoint-v1); o `azure_openai` com `api_version='v1'` não chega a ele.

Para bases grandes sem pressa, o [lote do Azure OpenAI](azure-batch.md) custa metade do preço.

### Endpoint v1

O endpoint v1 do recurso segue a API da OpenAI, sem versão, e a Microsoft o recomenda para integrações novas. Use `provider='openai'` com a `base_url` do recurso e, em `model`, o nome do deployment:

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='openai',
    model='<nome-do-deployment>',
    model_kwargs={'base_url': 'https://<seu-recurso>.openai.azure.com/openai/v1/'},
    api_key='sua-chave',  # ou exporte OPENAI_API_KEY
)
```

Com o Microsoft Entra ID, passe a função do token em `api_key`, dentro de `model_kwargs`:

```python
model_kwargs={
    'base_url': 'https://<seu-recurso>.openai.azure.com/openai/v1/',
    'api_key': get_bearer_token_provider(DefaultAzureCredential(), 'https://ai.azure.com/.default'),
}
```

O recurso do Foundry tem o mesmo endpoint em `https://<seu-recurso>.services.ai.azure.com/openai/v1/`.

### Outros modelos do Foundry

DeepSeek, Grok, Llama, Mistral e os outros modelos que o Foundry vende vão pelo mesmo [endpoint v1](#endpoint-v1), com `provider='openai'` e o nome do deployment em `model`:

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='openai',
    model='<nome-do-deployment>',  # ex.: DeepSeek-V4
    model_kwargs={'base_url': 'https://<seu-recurso>.services.ai.azure.com/openai/v1/'},
    api_key='sua-chave',
)
```

A chamada direta pede a resposta no schema (`response_format` `json_schema`), e o agente de busca força a ferramenta da resposta. O modelo que não aceita um dos dois falha com erro 400 em toda linha: rode uma amostra antes do dataset inteiro.

### langchain-azure-ai

O provider `azure_ai` usa o `AzureAIOpenAIApiChatModel` do [langchain-azure-ai](https://pypi.org/project/langchain-azure-ai/), que chega ao mesmo endpoint v1 e recebe a credencial do Azure direto. O pacote não vem nos extras do dataframeit:

```python
# pip install langchain-azure-ai
resultado = dataframeit(
    df, Model, PROMPT,
    provider='azure_ai',
    model='<nome-do-deployment>',
    model_kwargs={
        'endpoint': 'https://<seu-recurso>.services.ai.azure.com/openai/v1',
        'credential': DefaultAzureCredential(),  # ou a chave
    },
)
```

Com uma credencial do Entra ID (como a `DefaultAzureCredential()`), com `project_endpoint` no lugar de `endpoint` ou com `api_version`, a integração liga a Responses API por padrão; para um modelo que não a aceita, como os de fora da OpenAI, passe `use_responses_api=False`. Sem `credential` nem `api_key`, ela usa a `OPENAI_API_KEY` do ambiente e a manda ao endpoint do Azure.

### Cache de prompt e uso

Nos modelos anteriores ao GPT-5.6, o Azure guarda sozinho o prefixo repetido das chamadas, sem cobrar a gravação. Do GPT-5.6 em diante, ele grava por padrão até o fim da mensagem, com o texto da linha: a partir de 1.024 tokens, a gravação pode ser cobrada em toda linha, e nenhuma outra a aproveita.

O nome do deployment pode não dizer o modelo, e o Azure responde 400 às opções de cache nos modelos anteriores ao GPT-5.6. Por isso o `dataframeit` não as manda sozinho. Se o seu deployment é do GPT-5.6 em diante, passe `prompt_cache_options`, e o `dataframeit` marca também o fim da parte fixa do prompt (a tabela com todos os casos está em [Qual opção de cache usar](performance.md#qual-opcao-de-cache-usar)):

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='azure_openai',
    model='gpt-6-luna',
    model_kwargs={
        'azure_deployment': '<nome-do-deployment>',
        'prompt_cache_options': {'mode': 'explicit'},  # com use_search=True, 'implicit'
    },
)
```

- Sem busca web, use `'explicit'`: só a parte fixa vai para o cache, se ela e o schema somarem 1.024 tokens ou mais.
- Com busca web, use `'implicit'`: cada passo do agente lê do cache o texto e as buscas anteriores.
- No [endpoint v1](#endpoint-v1), a opção é a mesma, em `model_kwargs`.
- Em deployment provisionado (PTU), só o GPT-6 em diante aceita as opções; não as passe com o GPT-5.6.
- Rode uma amostra antes do dataset inteiro: a Microsoft não diz quais versões de `api_version` aceitam as opções. Acrescentá-las não invalida um checkpoint já gravado.

Os tokens lidos do cache entram em `cached_input_tokens`, como na OpenAI. O `dataframeit` não manda ao Azure o `prompt_cache_key`, que a Microsoft recomenda só para os modelos anteriores ao GPT-5.6.

### Processamento Flex

Com `service_tier='flex'` em `model_kwargs`, o Azure cobra metade do preço por uma resposta mais lenta e sem garantia de capacidade. O passo a passo, os modelos e os parâmetros de espera estão em [Processamento Flex](flex.md#azure).

## Servidor no Brasil (São Paulo)

Os providers acima usam endpoints públicos globais. Para servir do Brasil, por latência, residência de dados ou exigência regulatória, use um dos três caminhos abaixo. Em todos eles, o `dataframeit` repassa o que vier em `model_kwargs` direto para o LangChain. O Azure está em [Microsoft Azure](#microsoft-azure), e o Claude no Azure, em [Claude no Microsoft Foundry](#claude-no-microsoft-foundry-azure).

### Vertex AI (Gemini em `southamerica-east1`)

O provider `google_vertexai` usa o pacote do `google_genai` (`pip install "dataframeit[google]"`), com as credenciais do Google Cloud:

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='google_vertexai',
    model='gemini-3.8-flash',
    model_kwargs={
        'project': '<id-do-projeto-gcp>',
        'location': 'southamerica-east1',
    },
)
```

Autenticação:

```bash
gcloud auth application-default login
# OU
export GOOGLE_APPLICATION_CREDENTIALS=/caminho/service-account.json
```

Sem `project`, vale a `GOOGLE_CLOUD_PROJECT` do ambiente e, sem ela, o projeto das credenciais. Sem `location`, vale a `GOOGLE_CLOUD_LOCATION` do ambiente e, sem ela, a região `global`. A `GOOGLE_API_KEY` e a `GEMINI_API_KEY` do ambiente não mudam a autenticação. A chave do modo express do Vertex AI, passada em `api_key`, só vale sem `project` e `location` em `model_kwargs` e sem essas quatro variáveis no ambiente.

### AWS Bedrock (`sa-east-1`)

```bash
pip install langchain-aws
aws configure  # ou exporte AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
```

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='bedrock_converse',
    model='global.anthropic.claude-sonnet-5',
    model_kwargs={'region_name': 'sa-east-1'},
)
```

No Bedrock, a Converse API só aceita o Claude Sonnet 5 por perfil de inferência, e em `sa-east-1` o único perfil oferecido é o global (`global.`), que pode processar a requisição fora do Brasil. Se residência de dados for exigência, confira no console Bedrock quais modelos a região oferece com perfil regional.

Para a API Bedrock legada (não-converse), troque por `provider='bedrock'` mantendo o mesmo `model_kwargs`. A nova API (`bedrock_converse`) é recomendada para novos projetos.

Com o Claude, o `bedrock_converse` usa a saída estruturada nativa e o cache de prompt, como o `anthropic_bedrock`; ver [Claude no Bedrock e no Vertex AI](#claude-no-bedrock-e-no-vertex-ai).

### Azure (Brazil South)

Provisione o recurso do Azure OpenAI ou do Foundry na região "Brazil South" no portal Azure: o endpoint do recurso já fica no Brasil. A configuração está em [Microsoft Azure](#microsoft-azure). Na implantação, escolha o tipo de deployment "Standard", que processa a requisição dentro da geografia do recurso. Os tipos "Global" podem processá-la em qualquer região do Azure, e os "Data Zone", dentro de uma zona definida pela Microsoft (EUA, União Europeia ou Ásia-Pacífico): os dois podem processá-la fora do Brasil. Confira em [tipos de deployment](https://learn.microsoft.com/azure/ai-foundry/openai/how-to/deployment-types).

!!! note "Preços mudam"
    Os preços das tabelas acima são os de tabela padrão, por 1M tokens, com as mudanças já anunciadas indicadas na própria tabela. Verifique os valores atuais nos sites oficiais dos providers.

## Passando API Key Diretamente

Se preferir não usar variáveis de ambiente:

```python
resultado = dataframeit(
    df, Model, PROMPT,
    provider='openai',
    api_key='sk-...'  # Sua chave diretamente
)
```

!!! warning "Segurança"
    Evite colocar API keys diretamente no código. Prefira variáveis de ambiente.

## Parâmetros Comuns (model_kwargs)

| Parâmetro | Descrição | Providers |
|-----------|-----------|-----------|
| `temperature` | Criatividade. O dataframeit não envia valor padrão | Depende do modelo: vários atuais rejeitam (ex.: Claude Sonnet 5, OpenAI GPT-6 com raciocínio e série o) |
| `top_p` | Nucleus sampling | Depende do modelo, como `temperature` |
| `max_tokens` | Limite de saída | Providers via LangChain |
| `service_tier` | Tier de processamento; `flex` cobra metade do preço ([Processamento Flex](flex.md)) | `openai`, `azure_openai`, `google_genai`, `google_vertexai` |

Os providers `claude_code`, `codex` e `antigravity` não usam esses parâmetros: o `codex` e o `antigravity` aceitam só `effort` e `timeout` e recusam as outras chaves antes de começar; o `claude_code` lê só `max_turns`, `max_budget_usd` e `effort` e ignora o resto.
