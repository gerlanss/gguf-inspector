# gguf-inspector

**[☕ Apoie no Ko-fi](https://ko-fi.com/otimitare)**

GGUF inspector — read GGUF model metadata without a GPU: architecture, quantization, context length, tokens and tensors. Inspector de metadados de arquivos GGUF, sem GPU: arquitetura, quantização, contexto, tokens e tensores.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![stdlib only](https://img.shields.io/badge/deps-stdlib%20only-green)

Inspector de metadados de arquivos **GGUF**, sem GPU. Lê o cabeçalho de um
arquivo `.gguf` (magic, versão, contagem de tensores, metadados chave/valor
e o índice de tensores) e mostra um resumo legível — ou JSON.

> **Escopo:** só leitura de metadados. Não faz inferência, não estima VRAM
> e não executa o modelo.

## O que ele mostra

- **Arquivo:** nome e tamanho
- **Formato:** versão do GGUF (2 ou 3)
- **Modelo:** arquitetura (`general.architecture`), nome
  (`general.name`), quantização (`general.file_type`, ex.: `MOSTLY_Q4_0`)
  e versão da quantização, quando presentes no metadata
- **Contexto e estrutura:** `context_length`, `embedding_length`,
  `block_count` (camadas), `feed_forward_length`, `attention.head_count`,
  `attention.head_count_kv`, `rope.dimension_count`, `rope.freq_base`
  (todos no formato `<arquitetura>.<campo>`, ex.: `llama.context_length`)
- **Vocabulário / tokenizer:** modelo do tokenizer, quantidade de tokens
  (`tokenizer.ggml.tokens`), `bos_token_id` e `eos_token_id`
- **Tensores:** quantidade, tipos (ex.: `Q4_0 x12, F32 x3`), parâmetros
  totais (soma dos elementos de todos os tensores) e tamanho estimado dos
  dados dos tensores
- Com `--metadata`, lista também **todos** os pares chave/valor do metadata

Campos ausentes no metadata do arquivo aparecem como
"não informado no metadata" — o inspector nunca inventa valores.

## Instalação

Requisito: Python 3.10+ (testado com 3.12). Sem dependências externas —
só a biblioteca padrão.

```bash
cd ~/workspace/projects/gguf-inspector
# nada a instalar; opcional: verificar a sintaxe
python3 -m py_compile inspector.py
```

## Como rodar

```bash
# Resumo legível
python3 inspector.py modelo.gguf

# Saída em JSON
python3 inspector.py modelo.gguf --json

# Resumo + todos os metadados
python3 inspector.py modelo.gguf --metadata
```

Exemplo com o arquivo sintético incluído no projeto:

```bash
python3 inspector.py samples/sintetico.gguf
```

Exemplo de saída:

```
Arquivo: sintetico.gguf (987 B)
Formato: GGUF v3
Arquitetura: llama
Nome do modelo: Modelo Sintetico de Teste
Quantização (general.file_type): MOSTLY_Q4_0 (valor 2)
Versão da quantização: 2

Contexto e estrutura:
  context_length: 4096
  embedding_length: 2048
  block_count (camadas): 12
  feed_forward_length: 5504
  attention.head_count: 16
  attention.head_count_kv: 4
  rope.dimension_count: 128
  rope.freq_base: 10000.0

Vocabulário / tokenizer:
  modelo do tokenizer: llama
  tokens (tokenizer.ggml.tokens): 5
  bos_token_id: 1
  eos_token_id: 2

Tensores:
  quantidade: 2
  parâmetros totais (soma dos elementos): 12288
  tipos: F32 x1, Q4_0 x1
  tamanho estimado dos dados dos tensores: 13.62 KB
```

Erros (arquivo inexistente, magic inválido, arquivo truncado, versão não
suportada) imprimem uma mensagem em stderr e saem com código 2.

## Arquivos

| Arquivo | Papel |
|---|---|
| `inspector.py` | O inspector: parser GGUF + CLI (`--json`, `--metadata`) |
| `README.md` | Este arquivo |
| `make_sample.py` | Gera `samples/sintetico.gguf` |
| `samples/sintetico.gguf` | GGUF sintético mínimo (987 B), gerado para testes |
| `samples/stories260K.gguf` | GGUF real bem pequeno (~1,1 MB), TinyLlama stories260K, para teste |
| `tests/synthetic.py` | Construtor do GGUF sintético (bytes GGUF v3 válidos) |
| `tests/test_inspector.py` | Testes (sintético + real + erros) |

## Arquivo real (teste com GGUF de verdade)

O projeto inclui um modelo real minúsculo, baixado do Hugging Face
(repositório `ggml-org/models`, pasta `tinyllamas`):

- **Arquivo:** `samples/stories260K.gguf` — **1.185.376 bytes (~1,13 MB)**
- **Fonte:** https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf
- **O que é:** TinyLlama de ~260 mil parâmetros, modelo de teste do
  llama.cpp, em F32. Serve só para validar o parser contra um arquivo
  real — não é um modelo útil para uso.

Para baixar de novo (ou verificar a origem):

```bash
curl -L -o samples/stories260K.gguf \
  https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf
```

Antes de baixar, o tamanho foi conferido com `HEAD` (`Content-Length`):
os demais arquivos `tinyllamas` eram maiores (stories15M-Q4_0: ~19 MB;
stories15M-Q8_0: ~27 MB), então o stories260K foi o menor disponível.
**Nenhum modelo de vários GB foi baixado.**

Resultado do inspector nesse arquivo (2026-12-09):

```
Arquivo: stories260K.gguf (1.13 MB)
Formato: GGUF v3
Arquitetura: llama
Contexto: 2048 | embedding: 64 | camadas: 5
Tokens: 512 | tensores: 48 (todos F32) | parâmetros: 292800
```

Detalhe: esse modelo antigo **não tem** `general.file_type` no metadata,
e o inspector mostra isso como "não informado no metadata" — comportamento
esperado, não erro.

## Testes

```bash
python3 -m unittest discover -s tests -v
```

Os testes usam um GGUF sintético mínimo e válido (construído em
`tests/synthetic.py`, com magic `GGUF`, versão 3, 18 metadados e 2
tensores no índice) e verificam:

- todos os campos extraídos (arquitetura, nome, file_type, contexto,
  camadas, tokenizer, tokens, tensores, parâmetros, tamanho estimado);
- a saída legível e a saída `--json` via CLI;
- a flag `--metadata`;
- erros: arquivo inexistente, magic inválido, arquivo truncado e versão
  não suportada (código de saída 2 com mensagem clara);
- o arquivo real `samples/stories260K.gguf`, quando presente
  (o teste é pulado se o arquivo não estiver baixado).

**Resultado em 2026-12-09: 10 testes, todos passaram (10/10, OK).**

## Limitações

- **Não roda inferência.** O inspector só lê metadados e o índice de
  tensores; os pesos nunca são carregados nem executados.
- **Não precisa de GPU** — e nem usa: é Python puro, só biblioteca padrão.
- **Não estima VRAM.** Não há cálculo de memória de inferência: o único
  tamanho calculado é o dos dados dos tensores no arquivo, estimado a
  partir do tipo e das dimensões de cada tensor (só para tipos com
  tamanho de bloco conhecido; tipos desconhecidos ficam sem estimativa).
- **Parâmetros totais = soma dos elementos dos tensores** do índice.
  É o que o arquivo declara; pode diferir do número "de marketing" do
  modelo (ex.: o stories260K soma 292.800 elementos).
- **Lê no máximo 64 MB do início do arquivo** por padrão (o cabeçalho de
  qualquer modelo real cabe nisso); os pesos, que ficam depois, nunca são
  lidos. Arquivos com um cabeçalho maior que isso não são suportados.
- **Versões GGUF suportadas: 2 e 3.** Outras versões devolvem erro claro.
- **Arquivo sintético não é um modelo real:** `samples/sintetico.gguf`
  tem metadados e índice válidos, mas não tem dados de pesos — serve só
  para testar o parser.
- **Quantização mostrada é a declarada no metadata** (`general.file_type`)
  e/ou os tipos dos tensores do índice. Se o metadata não trouxer
  `general.file_type`, o inspector informa a ausência em vez de adivinhar.
