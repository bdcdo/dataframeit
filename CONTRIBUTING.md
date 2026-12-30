# Contribuindo com o DataFrameIt

Obrigado pelo interesse. Este guia cobre o ambiente, o fluxo de PR e as convenções do projeto.

## Ambiente

O projeto usa [uv](https://docs.astral.sh/uv/). Os testes e o build da documentação rodam com os mesmos extras que o CI usa:

```bash
git clone https://github.com/bdcdo/dataframeit.git
cd dataframeit

uv run --extra dev pytest -n auto             # suíte de testes, um worker por CPU
uv run --extra dev --extra all --extra search-all --extra polars --extra excel --extra codex pytest --count=2 --repeat-scope=session  # suíte duas vezes no mesmo processo, sem pular teste
uv run --extra dev ruff check src tests example  # lint
uv run --extra docs mkdocs serve              # documentação em http://127.0.0.1:8000
```

O `uv run` instala as versões do `uv.lock`, as mesmas do CI. Quem muda uma dependência no `pyproject.toml` roda `uv lock` e manda o lock no mesmo PR, porque o CI reprova o lock desatualizado.

Os testes não chamam nenhum provider de verdade e não precisam de chave de API. Alguns testes só rodam com o extra correspondente instalado, como `--extra codex` ou `--extra search-all`; sem ele, são pulados.

O CI roda a suíte em paralelo, com o [pytest-xdist](https://pytest-xdist.readthedocs.io/) (`-n auto`): cada worker é um processo, e os testes se dividem entre eles numa ordem que muda de uma execução a outra. Por isso, um teste não depende de outro ter rodado antes nem do estado que outro deixou, e não disputa recurso com os outros processos: nada de arquivo com nome fixo (grave no `tmp_path`), porta fixa (use a porta 0, que o sistema escolhe) nem variável de ambiente ou diretório de trabalho mudados sem `monkeypatch`. O job `repeat` reprova o teste que deixa estado para trás: três passadas em paralelo põem cada teste, no mesmo processo, depois de cada um dos outros e dele mesmo, com a suíte na ordem dos arquivos, na ordem inversa, e cada arquivo duas vezes seguidas no mesmo worker. A falha de uma passada se reproduz com o comando dela, no passo do job em `tests.yml`. O defeito que precisa ao mesmo tempo do estado de um arquivo anterior e de um seguinte, ou do próprio arquivo e de outro, só aparece com a suíte duas vezes em série, o comando com `--count=2` acima. Sem `-n`, a suíte roda num processo só, como na depuração com `--pdb`.

A cobertura de ramos exigida, 100%, é a soma de duas execuções, como no CI: o ramo de `codex.py` que trata o SDK ausente só roda sem o extra `codex`, e o código que usa o SDK só roda com ele. O `--exact` tira do ambiente os pacotes dos extras não pedidos, que o `uv run` deixaria instalados. O relatório confronta as linhas gravadas com o fonte no disco quando é gerado, e um arquivo de `src/` editado durante a execução sai com linhas executadas dadas como não cobertas.

```bash
COVERAGE_FILE=.coverage.unit uv run --exact --extra dev --extra all --extra search-all pytest -n auto --cov --cov-report= --cov-fail-under=0
COVERAGE_FILE=.coverage.codex uv run --exact --extra dev --extra codex pytest -n auto --cov --cov-report= --cov-fail-under=0
uv run --extra dev coverage combine .coverage.unit .coverage.codex
uv run --extra dev coverage report  # exige 100%
```

O grupo `claude-cloud` (`uv run --extra dev --extra search --group claude-cloud pytest tests/test_claude_em_outros_providers.py`) deixa no `.venv` o botocore e o langchain-aws, que os extras do job `quality` não instalam. Com eles no ambiente, o `ty` local aceita um `from botocore... import` num teste, e o `quality` o reprova. Antes do `ty`, refaça o ambiente com os extras do `quality` (`uv sync --extra dev --extra all --extra search-all --extra polars --extra excel --extra codex`), e importe módulo opcional em teste por `pytest.importorskip`.

### Tempo da suíte no CI

Os jobs `unit`, `repeat`, `codex-provider` e `lowest-direct` do `tests.yml` passam `--durations=20 --durations-min=1.0` ao pytest, para que todo teste de 1 s ou mais apareça no fim do log do CI. Tempos de referência do passo de testes em `ubuntu-latest` (e `windows-latest` no `codex-windows`):

| Job | Passo de testes (referência) |
|---|---|
| `quality` | ~15–20 s (job inteiro) |
| `unit` (3.11 / 3.13 / 3.14) | ~45–70 s |
| `codex-provider` (3.11 / 3.13 / 3.14) | ~35–55 s |
| `repeat` (`ordem` / `inversa` / `por-arquivo`) | ~80–115 s |
| `lowest-direct` (base / com extras) | ~20–45 s |
| `claude-cloud` (`--count=2`) | ~40–50 s |
| `coverage` | ~15–20 s (job inteiro) |
| `codex-windows` | ~55–65 s (dois passos) |

Regras para manter o `repeat` e o CI curtos:

- Teste novo que leve mais de 2 s no CI precisa de justificativa no docstring do teste ou no PR (por exemplo, um prazo real do runtime ou do SDK que não pode ser reduzido).
- O teste que espera um processo que nunca vai responder usa um prazo curto só para ele, e os que esperam uma resposta ficam com um prazo folgado, como a `lenta` e as demais linhas de `tests/test_recursos_por_tentativa.py`.
- Varreduras sobre listas de modelos ou cenários que sobem subprocesso entram por `@pytest.mark.parametrize`, para o `pytest-xdist` dividi-las entre workers, e não num laço dentro de um único teste.
- Quando vários testes no mesmo módulo precisam rodar código puro em subprocessos Python com sementes ou ambientes distintos (sem mutar estado global do interpretador), reutilize processos por fixture de módulo encerrada no teardown, em vez de abrir um interpretador por teste.
- Em servidor HTTP local (`BaseHTTPRequestHandler`), passe `poll_interval=0.01` em `serve_forever` para evitar esperas de 0,5 s no `shutdown()`; ao testar o provider `openai` embutido do Codex, use `HTTP/1.1` com `500` no prewarm e `426` no turno para cair de imediato no `POST` HTTP sem retries de WebSocket; ao testar recusa imediata de conexão, feche o socket da porta antes da chamada (`bind` aberto sem `listen` causa timeout no macOS).
- Em testes unitários do Codex com `_open_client` mockado que não verificam a leitura do catálogo, substitua `_write_model_catalog` em vez de executar o binário `codex debug models` em cada caso.

### Pre-commit

Os hooks do [pre-commit](https://pre-commit.com/), definidos em `.pre-commit-config.yaml`, rodam a cada commit que toca `src/`, `tests/` ou `example/`. Eles fazem as conferências do job `quality` do CI, menos o `zizmor`. O `ruff format` reformata os arquivos e interrompe o commit; basta adicionar os arquivos reformatados e repetir. O hook `pytest-rapido` roda a suíte sem os testes lentos, listados no `.pre-commit-config.yaml`, e dispara também com `docs/` e os READMEs, cujos exemplos os testes rodam; a suíte completa fica com o CI e com os comandos `pytest` acima. A instalação é uma vez por clone:

```bash
uv run --extra dev pre-commit install
uv run --extra dev pre-commit run --all-files  # todos os hooks nos arquivos que os disparam
```

### Teste de mutação

O [mutmut](https://mutmut.readthedocs.io/) altera o código dos módulos listados em `only_mutate`, no `[tool.mutmut]` do `pyproject.toml`, e confere se algum teste falha com cada alteração. O workflow `mutation.yml` o roda toda segunda-feira e sob demanda, fora do CI do PR, porque leva minutos por módulo, e reprova quando algum mutante sobrevive. Antes dos testes, o `ty` confere os mutantes (`type_check_command`) e conta como detectado o que quebra um tipo, como o `None` no lugar do `False` num argumento `bool`. O sobrevivente que muda o resultado vira teste; o que não muda, como a troca de `strict=False` do `zip` pelo default, que é o mesmo, ganha um `# pragma: no mutate` na linha, com o motivo num comentário.

```bash
uv run --extra dev --extra all --extra search-all --extra polars --extra excel --extra codex --with mutmut==3.8.1 mutmut run
uv run --extra dev --with mutmut==3.8.1 mutmut results  # mutantes não mortos
uv run --extra dev --with mutmut==3.8.1 mutmut show <nome-do-mutante>  # a alteração
```

No macOS, rode com `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES`: sem ela, os processos que o mutmut cria por `fork` travam ou abortam, e os mutantes saem como timeout. O mutmut envolve cada função mutada num trampolim, que acrescenta quadros à pilha; por isso `_user_stacklevel`, que conta os quadros até `dataframeit()`, e a própria `dataframeit()`, cujo quadro ele procura, ficam fora da mutação, e os avisos dos módulos mutados usam `_user_stacklevel()` no lugar de um `stacklevel` fixo.

## Fluxo

1. Abra uma issue antes de uma mudança grande, para combinar o desenho.
2. Crie uma branch a partir da `main` com o prefixo do tipo de mudança: `feature/`, `fix/`, `docs/` ou `refactor/`.
3. Escreva o teste junto com a mudança. Uma correção de bug vem com o teste que falhava antes dela. Um aviso que escapa do teste o reprova: o aviso esperado fica num `pytest.warns` com `match`.
4. Abra o PR contra a `main`. O CI roda lint, a auditoria dos workflows pelo `zizmor`, testes em Python 3.11, 3.13 e 3.14, as três passadas do job `repeat`, que reprovam o teste que depende do estado deixado por outro, os testes com as versões mínimas das dependências e o build da documentação. Fora o job das versões mínimas, o CI instala as versões do `uv.lock`. Toda segunda-feira, fora do CI do PR, o workflow `upgrade.yml` roda o `ty` e a suíte com as versões mais novas que o `pyproject.toml` aceita.

## Convenções

As regras de versionamento, de `CHANGELOG.md` e de escrita de documentação estão em [`CLAUDE.md`](CLAUDE.md), que vale para pessoas e para assistentes de código. Em resumo:

- Toda mudança de código entra no `CHANGELOG.md`, na seção `[Unreleased]`, no formato Keep a Changelog.
- A documentação descreve o estado atual. O histórico fica no `CHANGELOG.md` e no git, sem notas do tipo "desde a versão X".
- O número de versão só muda na preparação de um release.

Os workflows de `.github/workflows/` fixam cada action pelo SHA do commit, com a versão em comentário (`uses: dono/action@<sha> # v1.2.3`), e o `actions/checkout` leva `persist-credentials: false`. O passo `zizmor` do job `quality`, em `tests.yml`, reprova a action referida por tag ou branch no lugar do SHA, o `actions/checkout` sem a chave `persist-credentials` e a permissão de escrita no nível do workflow. O `zizmor --offline` não confere o comentário de versão e aceita `persist-credentials: true`, e essas duas partes da convenção ficam a cargo da revisão do PR. O mesmo comando do passo roda na máquina local.

Código, teste ou guia que depende de um campo ou função de uma integração (por exemplo, o `client` do `ChatAnthropic`) é conferido também no piso do `pyproject.toml` antes do push, porque o job `lowest-direct` instala o piso: `uv run --no-sync --with "langchain-anthropic==<piso>" pytest <arquivo de teste>` roda em segundos sobre o ambiente do projeto, sem mexer no `.venv`. Se o piso não tem o recurso, o PR sobe o piso e roda `uv lock`.

A documentação tem duas árvores com o mesmo conteúdo: `docs/` em português, que é o idioma padrão do site, e `docs/en/` em inglês. Uma mudança numa página vale para as duas.

## Áreas

### Camadas dos módulos

Todo import entre módulos de `src/dataframeit` aponta para uma camada abaixo. De baixo para cima:

1. Base: exceções e texto de erro (`_exceptions.py`), pool de threads e espera em fatias (`_worker_pool.py`), regravação do checkpoint CSV (`_checkpoint_csv.py`) e XLSX (`_checkpoint_xlsx.py`) e conversões, tipos e leitura de arquivo (`utils.py`).
2. Provedores de busca (`search/`).
3. Mensagens, dependências e tentativas (`errors.py`).
4. Chamada ao LLM (`llm.py`) e condições dos campos (`conditional.py`).
5. Agente de busca e backends (`agent.py`, `codex.py`, `claude_code.py`, `antigravity.py`) e assinatura do checkpoint (`_checkpoint_signature.py`).
6. Execução das linhas, checkpoint e retomada (`core.py`).
7. Lote do Azure OpenAI (`batch.py`).
8. API pública (`__init__.py`).

A lista exata fica em `_CAMADAS`, no `tests/test_camadas.py`.

Estado-alvo:

- Um módulo importa só das camadas abaixo da sua e, na própria camada, sem ciclo. O import dentro de função conta como o do topo; o que fica sob `TYPE_CHECKING` não roda e não conta.
- Módulo novo declara a camada em `_CAMADAS` antes de ser escrito. O nome de que duas camadas precisam desce para a mais baixa delas, em vez de um import dentro de função que esconda o ciclo.
- O import dentro de função serve só a extra opcional ou a custo de import, como os backends em `_provider_backend` (`core.py`), com o motivo no comentário do `noqa`.
- Dentro do pacote, cada nome vem do módulo que o define, e os da busca, do `search/__init__.py`, que registra os provedores. O `errors.py` reexporta só as exceções, que são públicas também em `dataframeit.errors`.

Definição de pronto:

- [x] O grafo de imports do pacote não tem ciclo nem import para camada de cima, e todo módulo tem camada declarada (`test_imports_do_pacote_seguem_as_camadas`).
- [x] A guarda reprova a inversão no topo e dentro de função, o ciclo na mesma camada, o módulo sem camada e a camada de um módulo que não existe (`test_a_guarda_acha_cada_problema`).

Limites conhecidos:

- A guarda lê os comandos `import` pelo `ast`. O módulo do pacote carregado por `importlib.import_module` ou `__import__` não aparece nela, e o pacote não tem nenhum.

### Saída estruturada da Anthropic

Com o Claude, a resposta estruturada sai da integração LangChain do provider por dois caminhos de `src/dataframeit`: a chamada direta (`build_structured_llm` e `call_langchain`, em `llm.py`), da extração sem busca, e o agente de busca (`build_search_agent` e `call_agent`, em `agent.py`), da extração com busca em todos os modos (por linha, por campo, por grupo, aninhado e por item). Os providers `claude_code` e `antigravity` não passam por aqui: o schema vai no prompt ou na linha de comando do CLI. O Claude no Microsoft Foundry (Azure) passa: é `provider="anthropic"` com o cliente `AnthropicFoundry` em `model_kwargs["client"]` (campo do `ChatAnthropic` desde o langchain-anthropic 1.7.13), e o `model` é o nome do deployment.

O Claude chega também por outros providers, e a regra vale pela classe do modelo LangChain, e não pelo nome do provider (`_is_claude`, em `llm.py`):

| `provider` | Classe | Reconhecido como Claude | Saída nativa | Cache da parte fixa |
|---|---|---|---|---|
| `anthropic` | `ChatAnthropic` | Qualquer modelo | Fora dos modelos aposentados sem a saída estruturada (`_WITHOUT_NATIVE_OUTPUT`) | `cache_control` |
| `anthropic_bedrock`, `bedrock_mantle_anthropic` | `ChatAnthropicBedrock`, `ChatAnthropicMantle` (derivam do `ChatAnthropic`) | Qualquer modelo | Com `structured_output` no perfil que o langchain-aws dá ao ID (`_native_output_supported`) | `cache_control` |
| `google_anthropic_vertex` | `ChatAnthropicVertex` | Qualquer modelo | Não | `cache_control` |
| `bedrock_converse` | `ChatBedrockConverse` | Fornecedor `anthropic`, que o langchain-aws tira do ID ou recebe em `provider` (obrigatório com ARN) | Com `structured_output` no perfil do ID ou do `base_model_id` e com o `transform_schema` do SDK da Anthropic instalado, pelo `outputConfig` de `native_output_settings` | Bloco `cachePoint` |
| `bedrock` | `ChatBedrock` | Como no Converse | Não | `cache_control`; `cachePoint` com `beta_use_converse_api` |

O `google_vertexai` (`ChatGoogleGenerativeAI` com `vertexai=True`) serve só o Gemini. Nos modelos que não são o Claude, vale o padrão de cada integração.

Estado-alvo:

- Nas classes que derivam do `ChatAnthropic` e no `ChatBedrockConverse`, o schema que cabe na saída nativa (`native_structured_output`) vai por `output_config.format` (no Converse, `outputConfig.textFormat`), sem ferramenta da resposta, nos modelos que a aceitam. O schema enviado é o que o SDK da Anthropic saneia (`transform_schema`), sem as restrições de valor que a API recusa, e o Pydantic continua a validá-las. No Bedrock, cabem só 12 campos opcionais; na API da Anthropic e no Foundry, 24.
- A parte fixa do prompt vai marcada para o cache em toda classe da tabela de providers, com o marcador de cada API (`prompt_cache_marker`): o `cache_control` no bloco, na Messages API e no InvokeModel, ou o bloco `cachePoint`, no Converse.
- Fora da saída nativa, a ferramenta da resposta do Claude nunca é forçada (`forces_tool_choice` é falso para o Claude em qualquer das classes da tabela acima), na chamada direta e no agente. Vários modelos recusam a ferramenta forçada com erro 400, e nos que a aceitam a resposta forçada sai sem raciocínio, inclusive nos que pensam por padrão. A regra não depende de lista de modelos, do perfil do modelo na integração nem do thinking no corpo da chamada.
- A chamada direta monta a ferramenta sem `tool_choice` (`_unforced_tool_output`), com uma mensagem de sistema que a nomeia, como a Anthropic recomenda para `tool_choice` `auto`. O agente só busca, e a resposta sai de uma chamada final, que usa o mesmo modelo. A resposta sem a ferramenta volta ao modelo com o pedido de correção.

| Schema | Chamada direta | Agente de busca |
|---|---|---|
| Cabe na saída nativa, em classe e modelo que a aceitam (ver a tabela de providers) | Saída nativa | Saída nativa (`ProviderStrategy`; no Converse, com o `outputConfig` saneado nos `model_settings` da chamada) |
| Fora da saída nativa, ou o Claude pelo `bedrock` ou pelo Vertex AI | Ferramenta sem forçar, nomeada na mensagem de sistema | Chamada final |

Definição de pronto:

- [x] Nenhum corpo de chamada do Claude leva `tool_choice` `any` ou `tool`, em nenhum modelo, provider nem configuração de thinking ou esforço, na chamada direta e no agente.
- [x] A chamada direta e a chamada final do agente levam a mensagem de sistema que nomeia a ferramenta da resposta, uma vez por tentativa, salvo com `system` em `model_kwargs` (ver os limites).
- [x] O Claude pelo `anthropic_bedrock`, `bedrock_mantle_anthropic`, `bedrock_converse`, `bedrock` e `google_anthropic_vertex` segue a mesma regra, com a saída nativa e o cache nas classes indicadas na tabela de providers (testes sem rede em `tests/test_claude_em_outros_providers.py`, no job `claude-cloud` e no `upgrade.yml`, com o grupo de dependências `claude-cloud`).
- [x] O Converse manda na chamada direta e no agente o schema saneado, sem `minimum` nem `maxLength`, valida a resposta pelo Pydantic e pede a correção da recusada; sem o SDK da Anthropic, responde pela ferramenta sem forçar.
- [x] O teto de campos opcionais é 12 no Bedrock e 24 na API da Anthropic.
- [x] Os modelos sem a saída estruturada (Claude 1, Instant, 2 e 3.x, Sonnet 4 e Opus 4) respondem pela ferramenta no `ChatAnthropic`, e os que a têm e o nome desconhecido, como o deployment do Foundry, pela saída nativa.
- [x] O corpo do Converse leva o `cachePoint` depois da parte fixa, e o do `ChatBedrock`, o `cache_control` (com `beta_use_converse_api`, o `cachePoint`); os modelos do Bedrock que não são o Claude não recebem marcador.
- [x] No `upgrade.yml`, os testes do Bedrock e do Vertex AI e a suíte principal rodam mesmo quando o passo anterior falha, desde que o lock novo tenha sido gerado.
- [x] O pedido pelo `AnthropicFoundry`, com o token do Entra ID, sai para o endpoint `/anthropic/v1/messages` do recurso com a saída nativa ou a ferramenta sem forçar, e a resposta é lida (teste sem rede, com o transporte do cliente interceptado).
- [x] A chamada direta e o agente decidem pela mesma função, `forces_tool_choice`.
- [x] A resposta que vem sem a ferramenta volta ao modelo com o texto dela e o pedido de correção, nos dois caminhos, e conta no teto de `max_retries`.
- [x] Os testes de `tests/test_saida_estruturada_anthropic.py` montam o corpo real do langchain-anthropic, sem rede, para a matriz de modelos e configurações, na chamada direta e no agente, e reprovam a volta da ferramenta forçada. O `upgrade.yml` os roda com a versão mais nova da integração.

Limites conhecidos:

- Sem `tool_choice`, nada garante que o modelo chame a ferramenta. A resposta em texto custa uma rodada de correção (a entrada de novo e a saída) e, no limite de `max_retries`, a linha. Nenhuma chamada real mediu a taxa de respostas sem a ferramenta.
- Os modelos que pensam por padrão (Sonnet 5, Opus 5, Haiku 5.5) raciocinam antes de chamar a ferramenta, e os tokens do raciocínio entram na saída cobrada da linha.
- No agente de busca, o schema fora da saída nativa paga uma chamada a mais por linha, a final. O prefixo dela (a ferramenta do esquema, a mensagem de sistema e a parte fixa do template) vem do cache entre as linhas, mas o histórico das buscas entra como entrada nova, porque a chamada final leva outro conjunto de ferramentas que as do agente.
- Um `system` em `model_kwargs` vai no corpo no lugar da mensagem de sistema que nomeia a ferramenta: o langchain-anthropic monta o corpo com os `model_kwargs` por cima. A resposta continua pela ferramenta sem forçar, sem a instrução.
- O schema fora da saída nativa também não tem `strict: true` na ferramenta, que segue os mesmos limites de JSON Schema: o formato só é garantido pela validação do Pydantic e pelo pedido de correção.
- No Foundry, o caminho com o `AnthropicFoundry` foi conferido só sem rede, com o corpo e os cabeçalhos do SDK. Nenhuma chamada real confirmou o Foundry: que ele aceita a saída nativa vem da documentação da Microsoft, e que ele recusa a chave em `Authorization: Bearer` (o `ChatAnthropic` com `base_url` e `api_key`) vem do SDK da Anthropic, que a manda em `x-api-key` para o Foundry.
- O Claude pelo Bedrock e pelo Vertex AI foi conferido só sem rede, com o corpo que o langchain-aws 1.10.3 e o langchain-google-vertexai 3.3.0 montam. Que a saída nativa e o cache por marcador valem no `bedrock-runtime`, no Converse e no Mantle vem da documentação da Anthropic (páginas do Claude no Amazon Bedrock e de structured outputs) e da AWS (páginas de structured outputs e de prompt caching do Bedrock), sem chamada real. O teto de 12 campos opcionais vem da página de structured outputs da AWS, que não separa os modelos; a da Anthropic dá 24.
- Os modelos sem a saída estruturada vêm das páginas de structured outputs e de deprecações da Anthropic (consultadas em 15/12/2026) e do anúncio da saída estruturada, que estreou em beta em novembro de 2025 no Sonnet 4.5 e no Opus 4.1: todo modelo servido na API e no Foundry a aceita, e os que não a aceitam estão aposentados e respondem 404. A lista de `_WITHOUT_NATIVE_OUTPUT` só muda o caso de um gateway compatível com a Messages API que ainda sirva um deles. Um modelo novo sem a saída estruturada, ou um gateway que dê outro nome a um modelo antigo, receberia o `output_config.format` e falharia com 400 em toda linha.
- O `google_anthropic_vertex` e o `bedrock` respondem por tool calling também quando o schema cabe na saída nativa: o `ChatAnthropicVertex` e o `ChatBedrock` não têm o método `json_schema`.
- O Converse com a saída nativa depende do SDK da Anthropic (`transform_schema`), que o `langchain-aws[anthropic]` instala; sem ele, a resposta vem pela ferramenta, sem forçar.
- O marcador de cache vai a todo Claude do Bedrock, como no `anthropic_bedrock` e no `bedrock_mantle_anthropic`. Os perfis do langchain-aws marcam o cache explícito em todo Claude que listam, e a AWS diz que o checkpoint abaixo do mínimo de tokens não falha; não há confirmação do que responde um modelo antigo, fora dos perfis, que o Bedrock ainda sirva sem o cache de prompt. A primeira chamada com um schema novo compila a gramática, o que a AWS diz levar até cerca de 90 segundos, e o cliente do boto3 desiste da leitura em 60 segundos por padrão; a tentativa seguinte da linha encontra a gramática no cache da AWS. O tempo de leitura sobe com `timeout` (em segundos) em `model_kwargs`.
- O ARN de um perfil de inferência no `anthropic_bedrock` e no `bedrock_mantle_anthropic` não tem perfil no langchain-aws: a resposta vem pela ferramenta, sem forçar. No `bedrock_converse`, o perfil vem do `base_model_id`. O modelo que o perfil do langchain-aws não lista, como o Mythos 5.1, também fica sem a saída nativa.
- O provider `azure_ai` do `init_chat_model` (langchain-azure-ai) vai pela API compatível com a da OpenAI do Foundry, e não pela Messages API. A classe do langchain-azure-ai para o Claude (`AzureAIAnthropicChatModel`) não tem provider no `init_chat_model`, e o dataframeit não a cria. Ela deriva do `ChatAnthropic` (langchain-azure-ai 1.4.3), e seguiria a regra pela classe; o que ela acrescenta é o `credential` do `azure-identity` e o `project_endpoint`, e o mesmo endpoint, com chave ou token do Entra ID, já chega pelo `provider="anthropic"` com o cliente `AnthropicFoundry`.

### Lote do Azure OpenAI

`submit_batch` e `BatchJob.collect` (`batch.py`) rodam o próprio `dataframeit()` com um `BatchHook` (`core.py`), que troca só a origem da resposta. O cliente HTTP do modelo LangChain é substituído, por `model_kwargs["http_client"]`, por um que não vai à rede: no envio, ele guarda o corpo que o SDK montou; no recolhimento, devolve a resposta que o lote trouxe para a linha. Arquivos e lotes vão pelo `root_client` do mesmo modelo, com a credencial da execução.

Regras que a mudança no módulo precisa manter:

- Nunca pagar duas vezes. O estado `<checkpoint>.batch.json` é criado com `open("x")`, com o `input_file_id`, antes do `batches.create`, que vai com `max_retries=0`. O Azure não documenta chave de idempotência: a criação sem confirmação (rede, 408, 409, 5xx) é procurada em `batches.list` pelo `input_file_id`, e sem achar o envio para. Só o 4xx definitivo apaga o estado.
- O estado some depois que o checkpoint com as respostas está gravado. Enquanto existe, o `dataframeit()` recusa o checkpoint.
- O recolhimento não grava por cima de resposta que não reconhece: com linha pendente que o lote não levou (`rows` no estado), ou sem lote e com o checkpoint de outra execução, ele levanta.
- A credencial (`_ACCESS_KWARGS`) fica fora da assinatura do lote e do cliente que não vai à rede.
- Nenhuma chamada fora do lote: `max_retries=1`, e a resposta recusada vira erro da linha.
- O modelo não é conferido por lista no código.

Limites conhecidos:

- Nenhuma chamada real confirmou o lote. Os testes (`tests/test_batch.py`) usam os pedidos do SDK contra um servidor falso escrito a partir da [documentação da Microsoft](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/batch).
- Os arquivos sobem sem `expires_after`, que a documentação só mostra no endpoint v1, e ficam no Azure até serem apagados.
- A API direta da OpenAI é recusada por falta de teste.

### Azure (exceto o Claude)

O Azure serve os modelos da OpenAI e os outros modelos do Microsoft Foundry por três caminhos, todos pelas integrações da OpenAI do LangChain: `provider="azure_openai"` (o `AzureChatOpenAI` do langchain-openai), `provider="openai"` com a `base_url` do endpoint v1 do recurso e `provider="azure_ai"` (o `AzureAIOpenAIApiChatModel` do langchain-azure-ai, um `ChatOpenAI` no mesmo endpoint v1). O `dataframeit` repassa o `model_kwargs` ao `init_chat_model`, e o código próprio da Azure é só `_with_azure_deployment_as_model`, em `llm.py`, e, em `errors.py`, as entradas `azure_openai` e `azure_ai` de `_PROVIDER_OVERRIDES` e as caixas do Azure (`_azure_path`, que reconhece o endpoint v1 pelo host do pedido, e `_AZURE_PERMISSION`). O Claude no Foundry vai pela Messages API e está na seção acima.

Estado-alvo:

- A chamada direta e o agente de busca funcionam nos três caminhos, com chave de API e com o token do Microsoft Entra ID, e leem a resposta estruturada e o uso (tokens, tokens lidos do cache, de raciocínio e buscas).
- Na Responses API do Azure OpenAI, o `model` do corpo leva o nome do deployment, e o `model` da configuração continua com o ID do modelo, de que dependem o perfil e a escolha entre Chat Completions e Responses API no langchain-openai.
- Nenhum pedido ao Azure leva o `prompt_cache_key`, e o `prompt_cache_breakpoint` da parte fixa só vai com o `prompt_cache_options` do usuário (ver os limites).
- A mensagem de pacote ausente e a de autenticação nomeiam o pacote e a credencial de cada provider.
- A assinatura da retomada não muda de um processo a outro com o token do Entra ID em `model_kwargs`.

| Caminho | Configuração | Chamada direta | Agente de busca | Credencial |
|---|---|---|---|---|
| Azure OpenAI | `azure_openai`, `azure_endpoint`, `azure_deployment`, `api_version` | Chat Completions em `/openai/deployments/<deployment>/chat/completions?api-version=...`, com `response_format` `json_schema` | Chat Completions, ou Responses API (`/openai/responses?api-version=...`) quando o langchain-openai a escolhe (GPT-6 com ferramentas, desde a 1.8) ou com `use_responses_api=True`; ferramenta da resposta forçada (`ToolStrategy`, `tool_choice` `required`) | Chave em `api-key`; `azure_ad_token_provider` em `Authorization: Bearer` |
| Azure OpenAI, Responses API pedida | O mesmo, com `use_responses_api=True` | Responses API, com `text.format` `json_schema` e o deployment no `model` | Responses API, com o deployment no `model` | Como acima |
| Endpoint v1 | `openai`, `base_url` `https://<recurso>.openai.azure.com/openai/v1/` ou `https://<recurso>.services.ai.azure.com/openai/v1/`, `model` = deployment | Chat Completions ou Responses API em `<base_url>chat/completions` ou `<base_url>responses`, sem `api-version` | O mesmo, com a ferramenta da resposta forçada | Chave ou função do token em `api_key`, em `Authorization: Bearer` |
| Outros modelos do Foundry (DeepSeek, Grok, Llama, Mistral) | Endpoint v1 com `provider="openai"`, ou `azure_ai` com `endpoint` e a chave | Chat Completions, com `response_format` `json_schema` | Chat Completions, com a ferramenta da resposta forçada | `Authorization: Bearer` |

Definição de pronto:

- [x] A chamada direta com `azure_openai`, com chave e com o token do Entra ID, sai para o deployment com o cabeçalho de cada credencial e o `json_schema`, e a resposta e o uso são lidos.
- [x] O agente de busca com `azure_openai` pela Responses API leva o deployment no `model`, e a resposta do `ToolStrategy`, o uso e o `search_count` são lidos; a chamada direta com `use_responses_api=True` também leva o deployment.
- [x] O endpoint v1 com `provider="openai"`, nos dois hosts, com chave e com a função do token em `api_key`, funciona na chamada direta e no agente, pela Chat Completions e pela Responses API.
- [x] O modelo do Foundry fora da OpenAI, com o nome do deployment, funciona na chamada direta e no agente pela Chat Completions.
- [x] O `azure_ai` com `endpoint` e chave funciona na chamada direta e no agente (teste com `pytest.importorskip`, que roda onde o langchain-azure-ai está instalado: `uv run --no-sync --with langchain-azure-ai pytest tests/test_azure.py`).
- [x] Nenhum pedido ao Azure leva parâmetro de cache por conta própria; com o `prompt_cache_options` do usuário, a parte fixa sai com o `prompt_cache_breakpoint`, na Chat Completions e na Responses API, na chamada direta e no agente.
- [x] A mensagem do `azure_ai` sem credencial pede o `endpoint` e a `credential`, e a de pacote ausente nomeia o `langchain-azure-ai`.
- [x] A mensagem de autenticação do `azure_openai` e do endpoint v1 cobre a chave e o token do Entra ID; a de permissão aponta o papel da identidade e as regras de rede; o endpoint e a `api_version` ausentes e o deployment não encontrado têm mensagem própria, que diz o que passar.
- [x] A assinatura da retomada é a mesma em dois processos com o token do Entra ID em `model_kwargs`, no `azure_openai` e no endpoint v1.
- [x] Os testes de `tests/test_azure.py` montam os pedidos do SDK da OpenAI sem rede, com o transporte do `http_client` interceptado, e passam no piso do langchain-openai (1.5).

Limites conhecidos:

- Nenhuma chamada real confirmou o Azure. O que os testes não cobrem vem da documentação da Microsoft: na Responses API, o `model` é o nome do deployment; o endpoint v1 dispensa o `api-version` e aceita a chave em `Authorization: Bearer`, como o cliente `OpenAI` a manda; e o token do Entra ID, com o escopo `https://ai.azure.com/.default`, vai no `api_key` do cliente `OpenAI`. A Microsoft mostra esse escopo só no endpoint v1; o guia usa no `azure_openai` o escopo de sempre do `AzureOpenAI`, `https://cognitiveservices.azure.com/.default`, sem confirmação de que o outro também serve.
- O cache do GPT-5.6 em diante no Azure depende do usuário. No modo padrão (`implicit`), a [documentação da Microsoft](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/prompt-caching) põe o breakpoint na última mensagem, que leva o texto da linha, e os modelos anteriores respondem 400 a `prompt_cache_options` e `prompt_cache_breakpoint`. O nome do deployment não prova o modelo, e em PTU só o GPT-6 em diante os aceita: o `dataframeit` só marca a parte fixa quando o usuário passa `prompt_cache_options` (`_takes_cache_breakpoints`, em `llm.py`). Na API da OpenAI, o ID diz o modelo, e a marca e o modo `explicit` da chamada direta vão sozinhos. Nenhuma chamada real mediu a economia, e a Microsoft não diz quais versões de `api_version` aceitam as opções. O `prompt_cache_options` fica fora da assinatura do checkpoint (`_UNSIGNED_MODEL_KWARGS`), porque não muda a resposta.
- O `prompt_cache_key` não vai ao Azure. A Microsoft o recomenda para os modelos anteriores ao GPT-5.6 e, nos posteriores, só o mostra em exemplos. Os tokens lidos do cache contam em `cached_input_tokens`. Quem quiser a chave a passa em `model_kwargs={"model_kwargs": {"prompt_cache_key": "..."}}`.
- O `azure_openai` com `api_version="v1"` não chega ao endpoint v1: o `AzureOpenAI` do SDK monta `/openai/deployments/<model>/...?api-version=v1`. A v1 vai pelo `provider="openai"` com a `base_url`.
- A escolha entre Chat Completions e Responses API é do langchain-openai, pelo nome do modelo e pelos parâmetros (`use_responses_api`, `reasoning`, `include` e outros). Com o endpoint v1, o modelo fora da OpenAI que não aceita a Responses API responde 400 "Model not supported" quando a integração a escolhe; `use_responses_api=False` força a Chat Completions.
- Não há confirmação de que cada modelo do Foundry fora da OpenAI aceita o `response_format` `json_schema` da chamada direta e a ferramenta forçada (`tool_choice` `required`) do agente. O modelo que os recusa falha com erro 400 em toda linha.
- O langchain-azure-ai não está nos extras, e o teste do `azure_ai` é pulado no CI. O caminho com credencial do Entra ID, com `project_endpoint` (que precisa do `azure-ai-projects`) ou com `api_version`, em que a integração monta os próprios clientes, ignora o `http_client` e liga a Responses API por padrão, não tem teste.
- O `azure_ai` é um `ChatOpenAI`: sem `credential` nem `api_key`, lê a `OPENAI_API_KEY` e a manda ao endpoint do Azure, que responde 401. A mensagem de autenticação avisa.
- As causas que as caixas do 401, do 403 e do 404 do Azure apontam vêm da [solução de problemas do Entra ID no Azure OpenAI](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/managed-identity) e da mensagem que o Azure devolve no bloqueio pelas regras de rede ("Access denied due to Virtual Network/Firewall rules"). O papel nomeado é o do Azure OpenAI (Cognitive Services OpenAI User); o recurso do Foundry pode pedir outro para os modelos de fora da OpenAI. O endpoint v1 é reconhecido pelo host do pedido (`*.openai.azure.com`, `*.services.ai.azure.com`, `*.cognitiveservices.azure.com`, `*.cognitive.microsoft.com`), só na nuvem comercial: o erro que não traz o pedido, como o da chave ausente ou o da credencial do Entra ID que não obteve o token, e o das nuvens soberanas saem nas caixas da OpenAI.

### Mensagens de erro

As caixas que o usuário vê no erro de uma linha (`get_friendly_error_message`), no pacote ausente (`_get_missing_package_message`) e na chave de busca ausente (`_get_missing_search_api_key_message`) ficam em `src/dataframeit/errors.py`. A caixa é escolhida pela classe da exceção e pelo status HTTP estruturado (`_own_http_status`, que diz onde cada SDK o guarda); o texto só decide quando não há status, e nunca no `ProviderError`, cuja mensagem pode trazer texto do modelo. No `ValidationError` do Pydantic, o texto lido é o caminho e a regra de cada erro, sem os parâmetros recebidos que ele repete, e a linha "Detalhes" da caixa mostra o mesmo (`shown_error_text`), com o nome do modelo no erro do validador do modelo inteiro. Todo texto de exceção gravado (o `_error_details`, que vai à saída e ao checkpoint) ou exibido (aviso, log, `on_row_done`, mensagem de outra exceção) passa por `shown_error_text`, ou por `error_text`, os dois em `_exceptions.py`; o segundo junta o tipo e não levanta quando o `__str__` da exceção levanta.

Estado-alvo:

- Toda caixa sai de `_framed_box(title, rows)`, que limpa cada linha (`_box_text`) e quebra a que não cabe, com o recuo dela. O código não tem borda desenhada à mão nem largura fixa em f-string.
- O que muda de um provider para outro fica nos dados de `_PROVIDER_OVERRIDES`: o nome, o pacote, a variável da chave, a dica de autenticação por SDK (`auth_hint`) e a caixa do 403 (`permission`, um `_Permission` com o título, as causas e os passos). Os providers que decidem o acesso pela IAM da nuvem (os do Bedrock e os do Vertex AI) apontam a permissão da identidade e a liberação do modelo, e não o plano; os que se autenticam pelo login local do CLI (`claude_code`, `codex` e `antigravity`) apontam a conta, o plano e o administrador da organização, com o login de cada CLI, e não a chave. O Azure tem o 403 em `_AZURE_PERMISSION` e as caixas do 401 e do 404 em funções, porque o endpoint v1 não é um provider de `_PROVIDER_OVERRIDES`: ele vai pelo `openai` e é reconhecido pelo host do pedido.
- O `export` e o comando do PowerShell da chave saem de `_key_env_rows`, e o `dataframeit(..., api_key=...)` de `_API_KEY_ARGUMENT`.
- A cota da conta esgotada, que não volta durante a execução, vira `ProviderUsageLimitError` num lugar só, `_usage_limit_error`, que lê o código estruturado na exceção ou numa causa explícita: o `insufficient_quota` da OpenAI e, nos quatro providers do Bedrock, o código e a mensagem da AWS (`_aws_error`, do `ClientError` do botocore ou, no SDK da Anthropic, do cabeçalho `x-amzn-errortype` e do corpo). O texto só entra onde o código não basta: a cota diária de tokens da AWS chega como o mesmo `ThrottlingException` 429 do limite por minuto, e só o "per day" da mensagem a distingue. O limite por minuto continua com nova tentativa e reduz os workers.

Definição de pronto:

- [x] Nenhuma caixa monta a moldura fora de `_framed_box`.
- [x] O 403 do `bedrock`, `bedrock_converse`, `anthropic_bedrock`, `bedrock_mantle_anthropic`, `google_vertexai` e `google_anthropic_vertex` aponta a permissão IAM, com a mensagem do erro, que nomeia a identidade e a ação negadas. O 403 do token de sessão vencido ou desconhecido e da chave secreta errada da AWS aponta as credenciais (`_INVALID_KEY_MARKERS`).
- [x] O `tests/test_caixas_de_erro.py` percorre todos os providers de `_PROVIDER_OVERRIDES`, um nome desconhecido comprido e um com quebra de linha, cada categoria (401, 403, 404, 429, 504, conexão, genérica, cota, busca) e mensagens com CJK, acento decomposto e 500 caracteres, e confere 80 colunas exibidas em toda linha. Caixa nova entra nessa varredura.
- [x] O `api_key` repetido nos parâmetros de um `ValidationError` não escolhe a caixa de chave nem aparece na caixa.
- [x] Nenhum texto gravado ou exibido traz o `input_value` de um `ValidationError`: o `ValidationError` levantado na chamada não leva o `api_key` ao `_error_details`, ao aviso nem ao `on_row_done`, e o `tests/test_texto_do_erro_sem_input_value.py` reprova, em `src/`, a exceção posta num f-string, num `str()` ou `repr()` ou num log sem `shown_error_text` ou `error_text`. As decisões de repetir a linha e de reduzir os workers também não leem o `input_value`.
- [x] O 403 do `claude_code`, do `codex` e do `antigravity` sai na caixa de permissão de cada CLI, e não na da chave de API.
- [x] Os testes das caixas medem a largura exibida, e não `len()`, com os auxiliares de `tests/auxiliares_de_caixa.py`.
- [x] O status HTTP de todo SDK dos providers é lido da exceção, e não do texto: openai, anthropic, groq, mistral, cohere, ollama, azure-core, google.genai, google.api_core, httpx, requests e o `ClientError` do botocore.
- [x] No `bedrock`, `bedrock_converse`, `anthropic_bedrock` e `bedrock_mantle_anthropic`, o `ServiceQuotaExceededException` e o `ThrottlingException` da cota diária de tokens interrompem a execução, sem nova tentativa, e deixam as linhas seguintes sem status para o `resume`; o `ThrottlingException` do limite por minuto continua com nova tentativa.

Limites conhecidos:

- As causas do 403 vêm da documentação da AWS ([acesso aos modelos do Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html) e [erro do InvokeModel](https://repost.aws/knowledge-center/bedrock-invokemodel-api-error)) e do Google ([erros da API](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/api-errors) e [modelos de parceiros](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/use-partner-models)), sem chamada real. O Google documenta o modelo de parceiro não ativado só como pré-requisito, sem dizer com que status a chamada falha.
- As causas do 403 do `claude_code` vêm da documentação do Claude Code ([403 depois do login](https://code.claude.com/docs/en/troubleshoot-install#403-forbidden-after-login) e [referência de erros](https://code.claude.com/docs/en/errors)), as do `codex`, da do Codex ([autenticação](https://learn.chatgpt.com/docs/auth) e [papéis e permissões do workspace](https://learn.chatgpt.com/docs/enterprise/roles-and-workspace-permissions)) e da [página de erros da API da OpenAI](https://developers.openai.com/api/docs/guides/error-codes), e as do `antigravity`, da do Antigravity ([FAQ](https://antigravity.google/docs/faq) e [instalação](https://antigravity.google/docs/install)), sem chamada real. A do Codex e a do Antigravity tratam o acesso negado como conta, plano ou liberação do administrador, sem dizer com que status a chamada falha.
- A cota da conta na AWS vem do modelo de serviço do `bedrock-runtime` no botocore (o `ServiceQuotaExceededException`, 400, do InvokeModel e do InvokeModelWithResponseStream, e o `ThrottlingException`, 429) e da documentação de [quotas do Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/quotas-token-burndown.html), que descreve a cota diária de tokens ("Cross-Model Max Tokens Per Day", por conta e região) sem dizer que erro ela devolve. O texto "Too many tokens per day" do `ThrottlingException` vem só de relatos de usuários no re:Post da AWS e de runbooks de terceiros, sem chamada real; se a AWS mudar o texto, a cota diária volta a ser tratada como o limite por minuto. O `ServiceQuotaExceededException` interrompe com qualquer mensagem: o modelo de serviço diz que o pedido excede a cota de serviço da conta e que pode ser reenviado mais tarde, sem dizer qual cota. O endpoint `bedrock-mantle` não documenta cota diária nem o formato do erro (um relato no re:Post fala de "too many tokens per day" nele); o código só é lido se a resposta trouxer o `x-amzn-errortype`, e a mensagem, do `message` no topo do corpo ou em `error`.

### Política de tentativas

A nova tentativa de uma linha que falhou fica em `retry_with_backoff` (`src/dataframeit/errors.py`), que `call_langchain` (`llm.py`), `call_agent` (`agent.py`) e os backends `claude_code`, `codex` e `antigravity` chamam com o `max_retries` do `dataframeit()` (total de tentativas da linha, contando a primeira; padrão 3). É ela que converte a cota esgotada em `ProviderUsageLimitError`, conta as tentativas no `_error_details` e, quando a linha falha por rate limit, reduz os workers. Os SDKs dos providers têm laço de tentativas próprio, que roda dentro de cada tentativa do dataframeit.

Levantamento do laço de cada SDK no código instalado: nas versões do `uv.lock` (langchain-openai 1.8.11 com openai 3.69, langchain-anthropic 1.9.1 com anthropic 2.20, langchain-groq 1.2.1 com groq 1.7, langchain-google-genai 4.6 com google-genai 3.9, langchain-aws 1.10.3 com botocore 1.45 e langchain-google-vertexai 3.3, do `ChatAnthropicVertex`) e, fora do lock, langchain-mistralai 1.2.1, langchain-cohere 0.6 com cohere 5.21 e langchain-azure-ai 1.4.3:

| Provider | Classe e SDK | Chamadas por tentativa do dataframeit, no padrão | Erros repetidos pelo SDK | Como limitar a 1 chamada |
|---|---|---|---|---|
| `openai`, `azure_openai`, `azure_ai` | `ChatOpenAI`, `AzureChatOpenAI`, `AzureAIOpenAIApiChatModel` (SDK openai) | 3 (`max_retries` do SDK, 2) | 408, 409, 429 (inclusive o `insufficient_quota`), 5xx, conexão e timeout; respeita `retry-after` até 60 s e o cabeçalho `x-should-retry` | `max_retries=0` |
| `anthropic`, `anthropic_bedrock`, `bedrock_mantle_anthropic` | `ChatAnthropic` e derivados (SDK anthropic: `Anthropic`, `AnthropicBedrock`, `AnthropicBedrockMantle`) | 3 (`max_retries` da classe, 2) | 408, 409, 429, 5xx (inclusive o 529), conexão e timeout | `max_retries=0` |
| `groq` | `ChatGroq` (SDK groq) | 3 | Os mesmos do SDK anthropic | `max_retries=0` |
| `google_genai`, `google_vertexai` | `ChatGoogleGenerativeAI` (google-genai; no `google_vertexai`, com `vertexai=True`) | 6 (`max_retries=6` vira `HttpRetryOptions(attempts=6)`) | 408, 429, 500, 502, 503, 504, 529 e falhas de transporte | `max_retries=1` (é o total de chamadas; o google-genai trata 0 como 1) |
| `bedrock`, `bedrock_converse` | `ChatBedrock`, `ChatBedrockConverse` (botocore) | 3 (modo `standard`, o padrão do botocore: 2 novas tentativas; a mensagem do erro traz "reached max retries: 2") | `ThrottlingException` e `ModelNotReadyException` (429), 500, 502, 503, 504, códigos de timeout, credencial vencida e conexão. O `ServiceQuotaExceededException` (400) não | `max_retries=0`, que o langchain-aws põe em `Config(retries={"max_attempts": 0})`, mesclado sobre o `config` do usuário |
| `google_anthropic_vertex` | `ChatAnthropicVertex` (tenacity; o cliente `AnthropicVertex` já vem com `max_retries=0`) | 3 (`max_retries=3`, total de chamadas), com espera de 4 a 10 s | Todo `APIError` do SDK anthropic, inclusive 400, 401 e 403 | `max_retries=0` |
| `mistralai` | `ChatMistralAI` (tenacity sobre httpx) | 5 (`max_retries=5`, total de chamadas) | Só `httpx.RequestError` e `httpx.StreamError` (conexão); o 429 e o 5xx sobem na hora | `max_retries=1` |
| `cohere` | `ChatCohere` (SDK cohere) | 3 (padrão do `request_options` do SDK) | 408, 409, 429, 5xx | Sem parâmetro na classe: o `max_retries` da classe vale só para o LLM de texto, e o `ChatCohere` não passa `request_options` |

Nos providers com laço próprio, o runtime também repete, sem controle pelo LangChain: o CLI do Claude Code (`claude_code`) repete o pedido à API até `CLAUDE_CODE_MAX_RETRIES` vezes (10 por padrão, segundo a [documentação das variáveis de ambiente](https://code.claude.com/docs/en/env-vars)); o runtime do Codex (`codex`) tem `request_max_retries` (4) e `stream_max_retries` (5) por provider de modelo, segundo a [referência de configuração](https://learn.chatgpt.com/docs/config-file/config-reference), e o dataframeit já desliga a repetição sem limite da conexão (`features.unbounded_connection_retries=false`); o CLI do Antigravity não documenta tentativas.

Com esses padrões, sem a configuração do dataframeit, uma linha em throttling no Bedrock faria até 9 chamadas (3 × 3), no Gemini e no Vertex AI até 18 (3 × 6), e no Claude pelo Vertex AI um 403 ou um 400 faria 3 chamadas, com esperas de 4 a 10 s, antes de o dataframeit ver o erro. A cota diária da AWS, que chega como `ThrottlingException` 429, passaria pelas 2 esperas do botocore antes de interromper a execução, e a redução de workers por 429 só aconteceria depois das esperas do SDK.

Estado-alvo:

- O `max_retries` do dataframeit é a única camada de nova tentativa entre o dataframeit e a API. `_create_langchain_llm` (`llm.py`) monta cada provider da tabela, menos o `cohere`, com o `max_retries` de `_SDK_SINGLE_ATTEMPT`, que deixa o SDK em uma chamada por tentativa. O valor muda de sentido entre as classes: 0 no SDK da OpenAI, da Anthropic, do Groq, no botocore e no tenacity do `ChatAnthropicVertex`, 1 no google-genai e no Mistral.
- O `google_vertexai` é o `ChatGoogleGenerativeAI` com `vertexai=True` (`_vertex_ai_backend`, em `llm.py`), e não o `ChatVertexAI` do langchain-google-vertexai, depreciado. Sem `location` nem chave de API em `model_kwargs` e sem `GOOGLE_CLOUD_LOCATION` no ambiente, vai `location="global"`: com a região explícita, o google-genai autentica pelo ADC, e não pela `GOOGLE_API_KEY` do ambiente, que ele usaria no modo express do Vertex AI.
- O parâmetro que o usuário passa em `model_kwargs` prevalece (`_sdk_single_attempt`): `max_retries`, o alias `retries` do `google_genai` e do `google_vertexai` e, no `bedrock` e no `bedrock_converse`, o `config` do botocore que já traz `retries`. No Bedrock com `config` sem `retries` e sem `timeout`, as tentativas entram nesse `config` (`config.merge`), e não pelo `max_retries`: o langchain-aws mescla o `max_retries` num `Config` com `connect_timeout` e `read_timeout` None, que apagam os prazos do `config` do usuário. Com `timeout`, vai o `max_retries`, porque o langchain-aws mescla os prazos num `Config` com `retries` None, que apagaria as tentativas do `config`.
- O `max_retries` e o `retries` de `model_kwargs` ficam fora da assinatura do checkpoint (`_UNSIGNED_MODEL_KWARGS`, em `_checkpoint_signature.py`), como o `timeout`: quem devolve as tentativas ao SDK numa execução em throttling retoma o checkpoint.
- A espera entre as tentativas do dataframeit usa o `retry-after-ms` ou o `retry-after` (em segundos ou data HTTP) da resposta, na exceção ou numa causa explícita, quando ele é maior que o backoff, limitado por `max_delay` (`_retry_after_seconds`, em `errors.py`), como os SDKs da OpenAI, da Anthropic e do Groq faziam. Sem os cabeçalhos, usa o `retryDelay` do `google.rpc.RetryInfo` do corpo JSON do erro (`_retry_info_delay`), com que o Gemini e o Vertex AI pedem a espera no 429: nos `details` do erro do google-genai e no `body` do SDK da Anthropic (o Claude no Vertex AI).
- `is_rate_limit_error` e `is_recoverable_error` respondem `False` para a cota esgotada crua que `_usage_limit_error` reconhece (o `insufficient_quota` da OpenAI e, nos providers do Bedrock, o `ServiceQuotaExceededException` e a cota diária de tokens), antes de olhar o status e a classe do langchain-core (`_chain_usage_limit_reason`, que `_usage_limit_error` também usa). Os classificadores respondem certo sozinhos, para qualquer chamador; `retry_with_backoff` continua a converter a cota em `ProviderUsageLimitError` antes de classificar, porque é a conversão que interrompe a execução.
- No `claude_code`, o CLI roda com `CLAUDE_CODE_MAX_RETRIES=0` no `env` do `ClaudeAgentOptions`, salvo se a variável tem valor no ambiente.
- No agente de busca, a nova tentativa repete só a chamada ao modelo que falhou (`_model_call_retry`, em `agent.py`, o middleware mais próximo do modelo), com a espera de `retry_with_backoff`: repetir a execução inteira pagaria as buscas de novo. A chamada que esgota as tentativas sai embrulhada em `_ModelCallError`, que atravessa o laço de `call_agent` sem nova execução do agente, e `_retry_agent` levanta no lugar dela o erro da chamada. A resposta fora do schema não é repetida pelo middleware: vai à correção de `_native_output_correction`. O estouro do limite de passos (`GraphRecursionError`) vira `ProviderOutputError` em `_run_agent`, sem nova execução do agente.
- A tentativa depois de uma resposta recusada leva o pedido de correção em todo provider, com um texto só (`_rejected_output`, em `llm.py`). Nos providers do LangChain, ele vai como conversa (`_messages`); no `claude_code`, no `codex` e no `antigravity`, que mandam um texto só, vai no fim do prompt da linha, depois da resposta recusada (`_reject_response` e `_corrected_prompt`). A tentativa depois de um erro transitório repete o último pedido, com a correção se ele a levava. A resposta recusada é conteúdo não confiável, como o texto da linha, e as travas de ferramenta de cada backend valem em toda tentativa.
- O turno do `codex` que termina interrompido, sem que o backend o tenha pedido, é `ProviderOutputError`, sem nova tentativa: não há resposta a corrigir nem sinal de falha passageira.

Definição de pronto:

- [x] Cada provider da tabela, menos o `cohere`, tem teste sem rede que devolve o 429 (no Mistral, a falha de conexão) abaixo do laço do SDK e confere uma chamada só: no transporte do httpx e do httpx2 (`tests/test_politica_de_tentativas.py`, também no piso das dependências, job `lowest-direct`) e no `Endpoint._send` do botocore (`tests/test_claude_em_outros_providers.py`, job `claude-cloud`).
- [x] Teste por provider de que o `max_retries` (o `retries` no `google_genai`) passado em `model_kwargs` prevalece, e, no Bedrock, de que o `config` com `retries` prevalece, o `config` sem `retries` mantém os prazos e o `config` com `timeout` fica em uma chamada. Teste de que o `max_retries` e o `retries` não mudam a assinatura do checkpoint.
- [x] O teste de guarda (`test_todo_provider_do_langchain_tem_politica_de_tentativas`) percorre os providers do LangChain em `_PROVIDER_OVERRIDES`, em `DEFAULT_MODELS` e na tabela de providers suportados de `docs/guides/providers.md` e reprova o provider que não está em `_SDK_SINGLE_ATTEMPT` nem em `SEM_CONTROLE`, com o motivo. Outro teste reprova o provider de `_SDK_SINGLE_ATTEMPT` sem o teste da camada do SDK.
- [x] `is_rate_limit_error` e `is_recoverable_error` dão `False` para o `insufficient_quota` cru e embrulhado no `ModelRateLimitError`, o `ServiceQuotaExceededException` cru e o `ThrottlingException` "per day" cru, do botocore e do SDK da Anthropic; o limite por minuto continua rate limit.
- [x] A espera usa o `retry-after-ms` e o `retry-after`, em segundos e em data HTTP, limitados por `max_delay`, e ignora valor inválido, não finito e data sem fuso.
- [x] A espera usa o `retryDelay` do `RetryInfo` no 429 do `google_genai`, do `google_vertexai` e do `google_anthropic_vertex`, com a exceção que o SDK levanta da resposta simulada, limitado por `max_delay`; o `retry-after` prevalece, e o valor fora do formato da `Duration` em JSON e o 429 sem corpo JSON ficam com o backoff.
- [x] O `google_vertexai` monta o `ChatGoogleGenerativeAI` com `vertexai=True`, autentica pelo ADC com a `GOOGLE_API_KEY` no ambiente, respeita a `location` e a `GOOGLE_CLOUD_LOCATION` e usa o modo express com a chave em `api_key`; o 403 dele sai na caixa da permissão do Vertex AI.
- [x] O extra `google` pede o langchain-google-genai 4.6 ou posterior, sobre o google-genai: antes do 4.0, o cliente gRPC repetia o 503 por até 600 s, fora do `max_retries`. O `google_vertexai` recusa a versão anterior instalada fora do extra (`validate_provider_dependencies`, com o `min_version` de `_PROVIDER_OVERRIDES`), que mandaria o pedido à API do Gemini.
- [x] No agente de busca, o 429 depois de uma busca repete só a chamada ao modelo, e a chamada que esgota as tentativas encerra a linha com o erro dela, sem repetir as buscas (`tests/test_politica_de_tentativas.py`, com o `ChatAnthropic` e o transporte simulado).
- [x] Com um modelo que só busca e `max_retries=3`, o agente roda uma vez e faz `max_search_calls` buscas, por linha, por campo e por grupo, e o uso gasto fica no registro da falha (`tests/test_busca_web.py`).
- [x] No `claude_code`, no `codex` e no `antigravity`, o segundo pedido depois de uma recusa leva o prompt, a resposta recusada e os erros; depois de um erro transitório, é igual ao anterior; e o uso soma todas as tentativas (`tests/test_claude_code.py`, `tests/test_codex.py` e `tests/test_antigravity.py`).
- [x] O `claude_code` passa `CLAUDE_CODE_MAX_RETRIES=0` e respeita a variável já definida. Com o CLI 2.1.346 do SDK contra um servidor local que responde 429, a variável em 0 deu 1 pedido, e em 2, 3 pedidos.
- [x] A documentação de `max_retries` (`docs/guides/error-handling.md`, `docs/reference/api.md` e o `claude_code` em `docs/guides/providers.md`, em português e inglês) diz que ele é a única camada de tentativas e como devolver as tentativas ao SDK.

Limites conhecidos:

- O `cohere` continua com as 2 novas tentativas do SDK: o `ChatCohere` não expõe o parâmetro.
- Provider fora da tabela (os demais do `init_chat_model`, como `deepseek`, `xai` ou `ollama`) continua com as tentativas do SDK, porque o parâmetro e o sentido dele mudam de uma integração para outra. Quem quiser uma camada só passa o parâmetro da integração em `model_kwargs`.
- O cliente do SDK passado pronto em `model_kwargs` (o `client` do `ChatAnthropic`, como o `AnthropicFoundry`) é usado como veio, com as tentativas que ele tiver: passe `max_retries=0` ao criá-lo.
- No Bedrock, o `max_retries=0` do dataframeit vai no `Config` do cliente e passa por cima do `AWS_MAX_ATTEMPTS` e do `max_attempts` do `~/.aws/config`.
- O runtime do Codex e o CLI do Antigravity mantêm as tentativas internas: o Codex não documenta como mudar as do provider embutido `openai` pela linha de comando, e o Antigravity não as documenta. O padrão de 10 tentativas do Claude Code e os do Codex vêm da documentação.
- Com as tentativas do SDK desligadas, uma linha sob o limite por minuto, sem `retry-after` nem `RetryInfo` na resposta, faz as `max_retries` tentativas (3 por padrão) com o backoff de 1 s e 2 s, quando o SDK fazia até 9 (Bedrock) ou 18 (Gemini) chamadas ao longo de dezenas de segundos: mais linhas terminam em `'error'` no throttling, e o guia de erros manda aumentar `max_retries` ou `base_delay`. O Gemini nem sempre manda o `RetryInfo` no 429, e o corpo do 429 do Claude no Vertex AI não está documentado: a espera usa o `RetryInfo` se ele vier.
- No `google_vertexai` com chave de API (o modo express do Vertex AI), o langchain-google-genai não passa a chave ao cliente do google-genai: põe na `GOOGLE_API_KEY` do ambiente, só quando nem ela nem a `GEMINI_API_KEY` têm valor. Com uma delas no ambiente, vale a chave do ambiente. Com `project` ou `location` em `model_kwargs`, ou com a `GOOGLE_CLOUD_PROJECT` ou a `GOOGLE_CLOUD_LOCATION` no ambiente, o google-genai descarta a chave e usa o ADC.
- O langchain-mistralai e o langchain-azure-ai não estão nos extras, e os testes do `mistralai` e do `azure_ai` são pulados no CI. Rodam com `uv run --no-sync --with langchain-azure-ai --with langchain-mistralai pytest tests/test_politica_de_tentativas.py`.

### Interrupção (Ctrl-C)

O `KeyboardInterrupt` só chega ao thread principal e sai do passo em Python em que o interpretador o levanta. Se esse passo já tomou um lock que outro thread ainda vai pedir (o `Condition` de um `Future` ou de um `threading.Event`, o `_started` do `Thread.start`), o lock fica preso e o outro thread trava; se esse thread não é daemon, a saída do interpretador o espera para sempre. Os pontos em que o thread principal dispara ou espera trabalho de outro thread:

- O laço paralelo (`_process_rows_parallel`, `core.py`) e o `claude_code` chamado de dentro de um event loop ativo (`_run_coroutine`, `claude_code.py`) passam pelo `_WorkerPool` (`_worker_pool.py`): as threads abrem de uma vez em `start`, as tarefas entram por uma `queue.SimpleQueue` e saem, terminadas, por outra, e a espera é o `get` com prazo dessa fila. O laço paralelo abre um pool por execução, com uma thread por linha em voo; o `_run_coroutine` abre um pool de uma thread por query.
- O Codex abre, do thread que roda a linha, threads daemon para cancelar a inscrição e interromper o turno, e um `threading.Timer` daemon para o prazo da tentativa (`codex.py`). Com o backend aberto no thread principal, como no modo sequencial, as chamadas ao app-server rodam na thread de um `_WorkerPool` de um worker, e o thread principal as espera por `_interruptible` e `_wait_for`.

Estado-alvo:

- O thread principal só espera trabalho de outro thread em fatias de `_WAIT_SLICE_SECONDS`, por primitivas feitas em C (`SimpleQueue.get` com prazo, `Thread.join` com prazo) ou sem lock compartilhado com o worker. O polars instala um handler de SIGINT com `SA_RESTART`, e só a espera com prazo devolve o Ctrl-C ao interpretador.
- O despacho de uma tarefa não abre thread: o `Thread.start` de threads não daemon fica na abertura do pool, antes de qualquer tarefa.
- O fechamento do pool é uma atribuição só, e a thread ociosa sai também quando o thread principal termina: o pool que um Ctrl-C impediu de fechar não segura a saída do interpretador.
- A saída por exceção cancela as tarefas que nenhuma thread começou e espera as threads, e não os futuros: a linha que uma thread já começou termina e entra no checkpoint, mesmo que o Ctrl-C tenha saído do `submit` antes de o laço guardar o futuro, e o `on_row_done` em curso termina antes de a chamada voltar. A linha cancelada não é paga e fica sem status, para a retomada. Um segundo Ctrl-C corta essa espera.
- O laço do thread principal que espera ou processa linhas fica numa função em que nenhum `try` ou `with` envolve o laço (`_wait_for`, e o `run_rows` e o `wait_rows` dentro de `_process_rows` e `_process_rows_parallel`), e o `try` que fecha o pool e grava o checkpoint fica no chamador. No CPython 3.13 e 3.14, o compilador às vezes põe o salto de volta do laço fora da faixa da tabela de exceções que cobre o resto do laço; o `KeyboardInterrupt` que o interpretador levanta nesse salto sai da função sem passar pelo `except` nem pelo `finally` dela. Medido com `_thread.interrupt_main()`: no 3.13, o `while (f := ...) is None: pass` dentro de um `try` pulou o `finally` em 299 de 300 rodadas; no 3.14, o `while True` cujo último comando é um `if`, em 300 de 300; no 3.11, nenhuma vez. O bytecode do 3.12 tem o salto de fora nos mesmos laços, e o CI não roda essa versão. Numa função sem `try`, o salto não tem o que pular, e o `KeyboardInterrupt` sobe ao chamador pela chamada, que a tabela cobre. `test_salto_de_volta_dos_lacos_do_thread_principal_fica_no_try` confere no bytecode da versão que roda que nenhum salto de volta dessas funções sai do `try` do laço.
- Todo ponto novo em que o thread principal espera ou despacha trabalho de outro thread ganha o teste de `tests/auxiliares_de_interrupcao.py`, que levanta o `KeyboardInterrupt` em cada passo em Python da função vigiada (`ctrl_c_em_cada_passo_da_espera` para a espera, `ctrl_c_em_cada_passo_do_despacho` para o `submit`) e reprova o thread não daemon que fica preso, inclusive o lançado que nunca marcou o início.

Definição de pronto:

- [x] O laço paralelo e o `_run_coroutine` usam o `_WorkerPool`, sem `ThreadPoolExecutor`, sem busca de threads por nome e sem futuro duplicado por tarefa.
- [x] O Ctrl-C em qualquer passo da espera do laço paralelo e do `_run_coroutine` não prende thread (`test_ctrl_c_em_qualquer_passo_da_espera_das_linhas_nao_prende_o_worker`, `TestEventLoopAtivo::test_ctrl_c_em_qualquer_passo_da_espera_nao_prende_a_query`).
- [x] O Ctrl-C em qualquer passo do despacho de uma linha não prende thread (`test_ctrl_c_em_qualquer_passo_do_despacho_nao_prende_thread`).
- [x] O pool que não fechou sai com o thread principal (`test_pool_que_nao_fechou_sai_quando_o_thread_principal_termina`).
- [x] A falha ao abrir as threads interrompe a execução e deixa as linhas sem status, como a parada do provider (`test_falha_ao_abrir_as_threads_interrompe_e_grava_o_checkpoint`).
- [x] A redução de workers por rate limit continua lendo o teto a cada reposição, sem cancelar o que está em voo.
- [x] O turno do Codex no modo sequencial sai do thread principal e entra nesta regra (`TestCtrlCNaLinhaSequencial::test_ctrl_c_no_turno_sai_na_hora_e_interrompe_o_turno`, `test_ctrl_c_na_espera_do_wait_in_slices_fecha_o_pool`).
- [x] O Ctrl-C levantado no salto de volta de um laço do thread principal passa pelo fechamento do pool e pela gravação do checkpoint (`test_salto_de_volta_dos_lacos_do_thread_principal_fica_no_try`).

Limites conhecidos:

- O `Thread.start` da abertura do pool roda em Python no thread principal: toma o `_active_limbo_lock` do `threading`, global, e espera o `threading.Event` com que a thread nova marca o início. Um Ctrl-C que sai de um passo desses com um dos locks tomado deixa a thread nova presa antes de começar, que a saída do interpretador espera, ou trava o próximo `threading.enumerate()`. A janela abre uma vez por thread do pool: no laço paralelo, até `parallel_requests` vezes por execução, antes da primeira linha; no `_run_coroutine`, uma vez por query. Fechá-la pediria threads daemon, que a saída do interpretador mataria no meio de uma linha, ou mexer em atributos privados do `threading`. No `_run_coroutine`, um pool de vida longa trocaria a janela por query por uma só, mas serializaria as queries de chamadas concorrentes, cada uma com o próprio event loop.
- As threads daemon do Codex e o `threading.Timer` não seguram a saída do interpretador; o `Thread.start` delas tem a mesma janela, mas a thread que trava nele não roda linha nem é esperada.
- Injetar o `KeyboardInterrupt` por `sys.settrace` num callback de `weakref` faz o interpretador descartá-lo ("Exception ignored"). O auxiliar desliga o coletor de ciclos durante a execução vigiada para que nenhum callback desses rode dentro dos passos contados; o callback disparado pela contagem de referências não é coberto, e nenhum passo vigiado hoje o dispara.

### Recursos por tentativa

Cada linha passa por uma ou mais tentativas, e cada tentativa abre recursos no backend: o `antigravity` roda um processo do CLI numa pasta temporária; o `claude_code` roda o CLI do Claude Code pelo `claude-agent-sdk`, num event loop próprio; o `codex` abre uma thread efêmera no app-server, que conversa com o modelo por um WebSocket, e threads daemon para o prazo, a descarga e a interrupção do turno. O que vale para a execução inteira, como o app-server do Codex, o cliente do LangChain e as threads do laço paralelo, abre uma vez e fecha no fim.

Estado-alvo:

- O que uma tentativa abre (conexão, processo e os filhos dele, thread, item em fila ou cache) é liberado ao fim dela, por qualquer caminho: sucesso, resposta recusada, erro, nova tentativa, prazo estourado e Ctrl-C.
- O uso de recursos de uma execução depende de `parallel_requests`, e não do total de linhas.
- Fila ou cache de um SDK que guarda algo por tentativa sem que o backend o leia não acumula, como a fila de notificações sem turno do roteador do `openai-codex`, trocada na abertura do cliente por uma que não guarda nada (`_DiscardedNotifications`, `codex.py`).
- Backend novo, ou caminho novo de um backend, entra na guarda de `tests/auxiliares_de_recursos.py`: `confere_recursos_por_lote` roda 3 lotes iguais e, depois de cada um, mede as threads vivas, os descritores abertos, os processos descendentes ou que citam a pasta do teste, a memória alocada (`tracemalloc`, depois do `gc.collect()`) e as estruturas internas que o teste passar; o último lote não passa do primeiro além de uma folga constante.

Definição de pronto:

- [x] O Codex libera a conexão com o modelo de cada thread efêmera assim que ela fica inativa (`test_app_server_libera_os_websockets_entre_lotes`).
- [x] O Codex não acumula notificação, turno, pedido, conexão com o modelo, thread, descritor, processo ou memória entre lotes com sucesso, resposta recusada, turno que falha e prazo estourado (`test_app_server_nao_acumula_recursos_entre_lotes`).
- [x] O Claude Code e o Antigravity, com CLIs falsos de verdade, não acumulam recursos entre lotes com sucesso, resposta recusada, erro do CLI e, no Antigravity, prazo estourado (`test_claude_code_nao_acumula_recursos_entre_lotes`, `test_antigravity_nao_acumula_recursos_entre_lotes`).

Limites conhecidos:

- No prazo estourado do `antigravity`, o `subprocess.run` mata só o processo do CLI, e um neto que ele tenha aberto fica órfão; no Windows, onde o `subprocess.run` lê a saída de novo depois do `kill`, o neto que herdou o stdout ainda prende a tentativa até sair (`test_antigravity_no_prazo_estourado_deixa_os_netos_do_cli`, `xfail` estrito). Com o comando que o backend monta, o `agy` 1.6.3 roda o language server no próprio processo e, sem login, não abriu subprocesso; com login, os servidores MCP de plugins e da configuração do usuário são processos à parte, e isso não foi verificado. Matar o grupo de processos pediria `start_new_session` e `killpg` em POSIX e um job object no Windows. O mesmo vale para o `agy login --status` e para o `codex debug models`, mas cada um roda uma vez por execução.
- O aviso emitido na chamada do usuário a partir da thread de uma linha (`_warn_at_user`, `core.py`) entra no `__warningregistry__` do módulo que chamou `dataframeit()`, uma entrada por texto distinto. São de KB a poucos MB, e o registro é do usuário.
- A guarda não mede processos e descritores no Windows, onde não há `ps` nem `/dev/fd`; o job `codex-windows` roda o teste do Codex só com as threads, a memória e as estruturas do SDK.

### Checkpoint CSV

O CSV guarda só texto, e o que ele perde é o tipo: a retomada devolve ao tipo do campo o texto que reconhece (`_same_value`, `core.py`). O `CsvPatcher` (`_checkpoint_csv.py`) é o único ponto do pacote que grava CSV. Ele põe em texto a data com hora e a duração (`_times_as_text`), que o pandas formataria conforme as outras células da coluna, antes da conversão comum ao XLSX (`_structures_as_json`, `core.py`). As duas primeiras gravações da execução são inteiras, e as seguintes refazem só os blocos que mudaram.

Estado-alvo:

- A resposta gravada volta igual e no tipo do campo, sem outra chamada ao LLM. O que o texto não distingue volta em texto.
- O texto da data e da duração de uma resposta depende só da célula.
- A gravação por blocos dá o mesmo arquivo da inteira, que é o `to_csv` das células já convertidas.

Definição de pronto (testes em `tests/test_checkpoint_csv.py`):

- [x] A gravação por blocos, a inteira e o `to_csv` das células convertidas dão o mesmo arquivo (`test_gravacoes_seguidas_saem_iguais_a_do_pandas` e todo teste que grava pelo `_Gravador`).
- [x] A data com hora, também à meia-noite, com milissegundo exato, com fuso e ao lado de outra resolução, e a duração vão no texto que a retomada reconhece e voltam ao tipo do campo, inclusive com `strict=True` (`test_data_e_duracao_vao_em_texto_na_gravacao_inteira_e_na_por_blocos`, `test_retomada_devolve_a_resposta_sem_outra_chamada`).
- [x] Voltam como eram a data antiga, a hora com fuso, o inteiro acima de 2**53, o float, o retorno de carro, os caracteres de controle, o texto longo e o que parece fórmula ou erro do Excel, soltos ou em lista (`test_retomada_devolve_a_resposta_sem_outra_chamada`), e o texto de `_error_details` (`test_erro_com_caractere_de_controle_volta_como_era`).
- [x] As colunas de entrada de data, fuso, duração e categoria e os caracteres de controle na entrada e nos nomes de coluna não impedem a gravação nem a retomada (`test_colunas_de_entrada_nao_impedem_a_gravacao_nem_a_retomada`).
- [x] O arquivo com a data e a duração no formato do pandas continua retomável, e as duas voltam em texto (`test_arquivo_com_a_data_no_formato_do_pandas_e_retomado`).
- [x] A gravação que não chega ao fim não estraga a seguinte (`test_gravacao_que_nao_chegou_ao_fim_e_seguida_de_uma_inteira`).

Limites conhecidos, cada um com teste:

- Voltam em texto, sem aviso: a data e a duração num campo `Any` ou numa união com `str`; a data à meia-noite em `Union[date, datetime]`, a data sem hora em `Union[datetime, date]` e a hora em `Union[timedelta, time]`; o número e o bool ao lado de uma data ou duração em união sem `str`, como `Union[int, date]`; a duração negativa que não é de dias inteiros, em ISO 8601 (`-PT3H`), e dentro de lista ou dict, na forma do Python (`-1 day, 21:00:00`); a data com nanossegundo do pandas; e o `bytes`. A duração com nanossegundo do pandas volta arredondada ao microssegundo (`test_limite_do_valor_que_volta_diferente`).
- São recusados na retomada, além do que volta em texto num campo com `strict=True`, como a duração negativa: a data cujo fuso tem segundos no deslocamento, que o pydantic não lê; a duração negativa com horas, em qualquer campo, no arquivo com o formato do pandas (`test_limite_da_duracao_negativa_no_formato_do_pandas`); e o `Enum` cujo valor é uma data ou uma duração, no qual o pydantic só aceita o próprio objeto, e não o texto que um LLM devolve (`test_limite_do_valor_que_a_retomada_recusa`).
- O surrogate solto numa resposta ou numa mensagem de erro faz a gravação falhar, com aviso, porque o UTF-8 não o aceita (`test_texto_que_o_utf8_recusa_da_o_erro_da_gravacao_inteira`). O DataFrame devolvido traz todas as respostas.
- Com o pandas anterior ao 3.1, o leitor corta o texto no caractere nulo (`\x00`) e pode trocar o último dígito do float de 17 dígitos, sem aviso (`test_limite_do_pandas_anterior_ao_3_1_na_leitura`), e o inteiro que não cabe num double, acima de cerca de 1,8e308, faz a gravação falhar, com aviso (`test_limite_do_pandas_anterior_ao_3_1_no_inteiro_que_nao_cabe_num_double`).
- Com dois nomes de coluna iguais na entrada, nenhuma gravação é feita, com aviso, como nos outros formatos (`test_limite_do_nome_de_coluna_repetido`).
- O leitor tira a marca de ordem de bytes (`U+FEFF`) do começo do arquivo: a primeira coluna da entrada com ela no nome e o resto igual ao nome de um campo toma o lugar da resposta na retomada (`test_limite_da_primeira_coluna_com_a_marca_de_ordem_de_bytes`).
- Com uma célula de `time` ou de objeto que o pandas não conhece, o arquivo é gravado inteiro a cada vez, sem reaproveitar blocos (`test_retomada_devolve_a_resposta_sem_outra_chamada`, `test_hora_na_resposta_mantem_a_gravacao_do_pandas`).

### Checkpoint XLSX

O checkpoint existe para não perder resposta paga, e o XLSX é o formato que mais altera o que recebe: recusa fuso e caracteres de controle, corta o texto longo e guarda número como double. O `XlsxPatcher` (`_checkpoint_xlsx.py`) é o único ponto do pacote que grava XLSX. Ele leva cada célula ao que o formato aceita antes e depois da conversão comum ao CSV (`_structures_as_json`, `core.py`), que serializa as estruturas e põe entre aspas o texto que o leitor trocaria. A primeira gravação da execução é inteira, e as seguintes refazem só os blocos que mudaram.

Estado-alvo:

- Nenhum valor de uma célula impede a gravação das outras. O valor que o formato recusa ou devolve trocado vai como texto, na forma que o JSON do checkpoint também usa, e a retomada o devolve ao tipo do campo.
- O que o arquivo não tem como guardar é avisado, uma vez por execução para cada coluna e tipo de perda (`Losses`), com o formato que guarda o valor. O DataFrame devolvido fica como o modelo respondeu.
- A gravação por blocos dá o mesmo XML da inteira.

Definição de pronto (testes em `tests/test_checkpoint_xlsx.py`):

- [x] A gravação por blocos e a inteira dão os mesmos arquivos do zip (`test_gravacoes_seguidas_tem_o_xml_da_gravacao_inteira` e todo teste que grava pelo `_Gravador`).
- [x] A data e a hora com fuso, a duração, as datas de 30 e 31/12/1899 e o texto igual a um código de erro do Excel vão como texto e voltam ao tipo do campo, sem outra chamada ao LLM (`test_valor_guardado_em_texto_na_gravacao_inteira_e_na_por_blocos`, `test_retomada_devolve_a_resposta_sem_outra_chamada`).
- [x] A coluna de entrada com fuso ou duração não impede a gravação (`test_colunas_de_entrada_com_fuso_e_duracao_nao_impedem_a_gravacao`), e a de datas guarda em texto as da origem do XLSX (`test_coluna_de_datas_com_a_origem_do_xlsx_a_guarda_em_texto`).
- [x] O retorno de carro volta como era (`test_retomada_devolve_a_resposta_sem_outra_chamada`).
- [x] O caractere que o XML não aceita vira espaço, com aviso, na entrada, na resposta, em `_error_details`, nos nomes de coluna e no objeto que vira texto (`test_caractere_que_o_xlsx_nao_aceita_vira_espaco`, `test_erro_com_caractere_de_controle_chega_ao_arquivo`, `test_objeto_que_vira_texto_perde_so_o_caractere_de_controle`).
- [x] O texto acima de 32.767 caracteres é cortado com um aviso por coluna (`test_texto_longo_e_cortado_com_um_aviso_so`, `test_coluna_cortada_depois_do_primeiro_aviso_tambem_e_avisada`, `test_texto_longo_cortado_por_blocos_e_igual_ao_da_gravacao_inteira`).
- [x] O inteiro que o arquivo arredonda é avisado, e o que ele guarda exato, não (`test_inteiro_acima_do_double_volta_arredondado_com_aviso`, `test_inteiro_arredondado_em_coluna_de_entrada_tambem_e_acusado`, `test_inteiro_grande_que_o_arquivo_guarda_exato_nao_avisa`).
- [x] A gravação que falha não estraga a seguinte (`test_gravacao_que_falha_nao_estraga_a_seguinte`).

Limites conhecidos, cada um com teste:

- O texto cortado volta cortado, e a retomada recusa a lista, o dict ou o modelo aninhado cujo JSON foi cortado (`test_estrutura_cortada_e_recusada_na_retomada`), que no campo `Any` ou de união com `str` volta em texto; o texto gravado entre aspas que foi cortado volta com a de abertura (`test_limite_do_corte_em_campo_any`). Dividir o texto em várias células mudaria o formato do arquivo.
- O hash da entrada é o do texto inteiro: o DataFrame original retoma o checkpoint, e o relido do arquivo, com o texto cortado, é outra entrada (`test_texto_longo_da_entrada_retoma_do_original_e_nao_do_relido`).
- O `Literal`, o `Enum` e o `pattern` que não aceitam o espaço posto no lugar do caractere são recusados na retomada (`test_limite_do_campo_que_recusa_o_espaco`).
- Os nomes de coluna que só diferem no caractere trocado ficam iguais no arquivo, e a retomada pode trocar ou perder a resposta deles (`test_limite_dos_nomes_que_so_diferem_no_caractere_trocado`).
- No campo `Any`, ou de união, com caractere ilegal no próprio nome, o texto gravado entre aspas volta com elas (`test_limite_do_campo_de_nome_trocado_que_volta_com_as_aspas`).
- O surrogate solto dentro de lista ou dict faz a gravação falhar no pandas 3, com aviso, antes de chegar ao XLSX (`test_limite_do_surrogate_solto_dentro_de_lista`).
- Voltam diferentes, sem aviso: a data com fuso e a duração num campo `Any` ou numa união com `str`, a data com fuso à meia-noite em `Union[date, datetime]` e a duração negativa, em texto; o microssegundo da data sem fuso, arredondado ao milissegundo; o float com mais de 16 dígitos significativos, arredondado; e o `bytes`, em texto (`test_limite_do_valor_que_volta_diferente`).
- A data cujo fuso tem segundos no deslocamento, como a do `ZoneInfo` numa data antiga, é recusada na retomada, porque o pydantic não lê esse texto (`test_limite_do_fuso_com_segundos`).
- O `Enum` cujo valor é uma data com fuso faz a gravação falhar, com aviso; em texto, o pydantic não o devolveria ao membro (`test_limite_do_enum_de_data_com_fuso`).
- O inteiro que não cabe num double, acima de cerca de 1,8e308, faz a gravação falhar, com aviso (`test_gravacao_que_falha_nao_estraga_a_seguinte`).
- A planilha guarda 1.048.576 linhas, com o cabeçalho; acima disso, toda gravação falha, com aviso (`test_limite_de_linhas_da_planilha`).

### Suíte de testes

Os testes ficam em `tests/`, com as fixtures comuns em `tests/conftest.py` e os auxiliares compartilhados em módulos `tests/auxiliares_de_*.py` (`auxiliares_de_busca.py`, `auxiliares_de_caixa.py`, `auxiliares_de_execucao.py`, `auxiliares_de_interrupcao.py` e `auxiliares_de_recursos.py`). A fixture `autouse` `_sem_validacao_de_dependencias` do `conftest.py` desliga o preflight de dependências (`validate_provider_dependencies` e `validate_search_dependencies`) em `core.dataframeit`: os testes das próprias validações chamam as funções de `dataframeit.errors` direto, e os que conferem a chamada pelo core instalam o próprio mock sobre o da fixture.

Estado-alvo:

- Nenhum teste tem par com os mesmos ramos e asserções iguais ou mais fortes; casos de mesma forma entram num `@pytest.mark.parametrize` com `pytest.param(..., id=...)`.
- Auxiliar usado em mais de um arquivo mora num só lugar: fixtures em `tests/conftest.py`, funções e classes em `tests/auxiliares_de_*.py`, sem cópia entre arquivos.
- Dentro de um arquivo, `LLMConfig` e `SearchConfig` dos testes com agente ou modelo falsos saem de `config_de_teste` e `config_de_busca` (`tests/auxiliares_de_busca.py`), e a resposta padrão do agente falso sai de `resposta_do_agente`, em vez de blocos repetidos.
- Os testes de uma mesma função de `src/` ficam num só arquivo, com a mesma tabela de entradas e as mesmas asserções para todos os casos da tabela (por exemplo, `validate_search_dependencies` em `tests/test_search_providers.py`, cobrindo Tavily e Exa com as mesmas checagens).
- A guarda automática em `tests/test_auxiliares_sem_copia.py` percorre o AST de `tests/` e reprova: (a) função ou classe auxiliar de nível de módulo, com 3 linhas ou mais (excluindo modelos de schema como `BaseModel`, `TypedDict`, `Enum` e `NamedTuple`), cujo corpo seja idêntico ao de outra em outro arquivo; (b) `patch("dataframeit.core.validate_provider_dependencies")` ou `patch("dataframeit.core.validate_search_dependencies")` sem `as`, já cobertos pela fixture do `conftest.py`.

Definição de pronto:

- [x] A fixture `_sem_validacao_de_dependencias` do `conftest.py` desliga o preflight no core e nenhum teste repete `patch("dataframeit.core.validate_*_dependencies")` sem `as` (`test_nenhum_teste_repete_patch_de_validate_dependencies_ja_coberto_pelo_conftest`).
- [x] Os auxiliares compartilhados moram em `tests/auxiliares_de_busca.py`, `tests/auxiliares_de_caixa.py`, `tests/auxiliares_de_execucao.py`, `tests/auxiliares_de_interrupcao.py` e `tests/auxiliares_de_recursos.py`, sem cópias idênticas de auxiliares de nível de módulo entre arquivos (`test_nenhum_auxiliar_de_nivel_de_modulo_tem_copia_identica_em_outro_arquivo`).
- [x] As configurações `LLMConfig`/`SearchConfig` e as respostas do agente falso dos testes de busca saem de `config_de_teste`, `config_de_busca` e `resposta_do_agente`.
- [x] Os testes de `validate_search_dependencies` ficam todos em `tests/test_search_providers.py`, com uma tabela única (`_PROVEDORES_DE_BUSCA`) e as mesmas asserções para Tavily e Exa (pacote ausente, chave ausente com título e variável, caminho feliz).
- [x] O `vulture` não acusa código sem uso em `src/`, e nenhuma função ou classe dos módulos `tests/auxiliares_de_*.py` fica sem uso.

Limites conhecidos:

- A guarda automática cobra só cópia exata em nível de módulo (3 linhas ou mais) entre arquivos diferentes. Cópias quase iguais, auxiliares aninhados dentro de testes e duplicação de casos de teste continuam sob revisão de PR: aumentar a sensibilidade na guarda geraria falsos positivos em dublês pequenos e validadores de Pydantic específicos de cada teste.
- Modelos de dados curtos (`BaseModel`, `TypedDict`, `Enum`, `NamedTuple`) repetidos entre arquivos de teste ficam locais a cada arquivo para preservar a leitura autocontida de cada teste e evitar acoplamento entre suítes.
- Os `_config` específicos dos testes de providers com transporte ou runtime próprios (como `test_azure.py`, `test_antigravity.py`, `test_cache_de_prompt.py`, `test_claude_code.py`, `test_claude_em_outros_providers.py`, `test_codex*.py`, `test_politica_de_tentativas.py` e `test_saida_estruturada_anthropic.py`) variam provider, credenciais e cliente de propósito e permanecem locais.
- Os testes de `validate_provider_dependencies` continuam distribuídos por área (geral em `test_erros_de_provider.py`, versão mínima em `test_caixas_de_erro.py`, backends próprios em `test_claude_code.py`, `test_codex.py`, `test_antigravity.py` e `test_claude_em_outros_providers.py`), porque cada um depende das fixtures e mocks do respectivo backend.

## Exemplos

Os notebooks de `example/` são versionados sem saídas. O teste `tests/test_exemplos.py` confere que eles usam só parâmetros que existem em `dataframeit()`. O `ruff check` confere os exemplos só com as regras de correção, listadas em `example/ruff.toml`, sem as de estilo de biblioteca, como docstring e anotação de tipo.
