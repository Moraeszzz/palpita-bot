# 🤖 Bot Previsao.io — Sistema Completo de Trading Automatizado

Sistema de trading algorítmico com **aprendizado contínuo baseado em 30 dias de histórico**, integração com a [API Previsao.io](https://app.previsao.io) e bot Telegram multiusuário. Taxa zero em todas as ordens via API.

---

## 📁 Estrutura do Projeto

```
previsao_bot/
├── run_bot.py            # 🚀 Entry point (verificações + inicia bot)
├── bot.py                # Bot Telegram + jobs periódicos
├── trading_engine.py     # Motor de trading: escaneia mercados e executa ordens
├── learning_engine.py    # Motor de aprendizado: scores e features históricas
├── backtest.py           # Simulação histórica otimizada
├── simulator.py          # Gerador de dados sintéticos vetorizado (numpy)
├── rebuild_features.py   # Rebuild standalone de features históricas
├── api_client.py         # Cliente assíncrono da API Previsao.io
├── database.py           # Banco SQLite + CRUD completo
├── security.py           # Criptografia de chaves API (Fernet/AES-128)
├── strategies/
│   ├── __init__.py       # Roteador de estratégias por tipo
│   ├── rodovia.py        # Mean-reverting por padrão horário
│   ├── rua.py            # Mean-reverting + anomalia
│   └── bitcoin.py        # Detecção de regime (EMA) + RSI + Bollinger
├── utils/
│   ├── __init__.py
│   ├── formatters.py     # Formatação de mensagens Telegram
│   └── validators.py     # Validação de inputs
├── tests/
│   ├── conftest.py
│   └── test_all.py       # 70 testes unitários e de integração
├── requirements.txt
├── pytest.ini
└── .env.example
```

---

## 🚀 Instalação e Execução

### 1. Pré-requisitos
- Python 3.11+
- Bot Telegram criado via [@BotFather](https://t.me/BotFather)
- Conta Previsao.io com API Key (`pk_...`) e Secret Key (`sk_...`)

### 2. Instalar dependências

```bash
cd previsao_bot
pip install -r requirements.txt
```

### 3. Configurar o token do bot

```bash
cp .env.example .env
# Edite .env e coloque seu BOT_TOKEN
```

Ou diretamente:
```bash
export BOT_TOKEN="7xxxxxxx:AAxxxxxxxxxxxxxxxxxxxxxx"
```

### 4. Iniciar

```bash
python run_bot.py
```

Na **primeira execução**, o sistema:
1. Cria o banco SQLite em `data/previsao_bot.db`
2. Gera **30 dias de dados sintéticos** (86.000+ eventos em ~2s)
3. Calcula 10.000+ features agregadas por padrão horário
4. Inicia jobs periódicos (scan a cada 5min, verificação a cada 15min)

---

## 📊 Dashboard (rede local / internet)

Com o servidor no ar (`python run_bot.py`), abra no navegador da mesma máquina:

**`http://127.0.0.1:8080`**

Na rede local (mesmo Wi-Fi/LAN), usa o IP da máquina:

**`http://SEU_IP_LOCAL:8080`**

Por padrão o dashboard já inicia em `0.0.0.0`. Também podes configurar no `.env`:

```env
DASHBOARD_HOST=0.0.0.0
DASHBOARD_PORT=8080
```

Para acesso externo (internet), além disso é necessário:
1. Liberar a porta no Firewall do Windows.
2. Fazer port-forward no roteador para o IP local da máquina.
3. (Recomendado) usar túnel HTTPS (`cloudflared`/`ngrok`) ou reverse proxy com autenticação.

A interface web é o ficheiro `hub.html` servido em `/` (eventos Palpita + ChromaDB + SQLite).

*(Opcional, futuro: [Mini App](https://core.telegram.org/bots/webapps) no Telegram exige HTTPS público — túnel tipo `cloudflared` ou domínio próprio, além de ajustes no bot e no @BotFather.)*

---

## 🤖 Comandos Telegram

| Comando | Descrição |
|---|---|
| `/start` | Apresentação e lista de comandos |
| `/cadastrar pk_xxx sk_yyy` | Registra chaves API (mensagem deletada por segurança) |
| `/ligar` | Liga operação automática |
| `/desligar` | Desliga (mantém ordens abertas) |
| `/status` | Status, desempenho e pesos das estratégias |
| `/historico` | Últimas 10 operações |
| `/config` | Exibe ou altera configurações de risco |
| `/backtest` | Simulação histórica dos últimos 30 dias |

### Exemplos de `/config`

```
/config score_minimo 70
/config pct_banca_por_operacao 2.5
/config tipos_habilitados rodovia,rua
```

Cada aposta usa esse % do saldo BRL livre lido na API no momento; sem teto diário nem stop/take fixos no bot.

### Exemplos de `/backtest`

```
/backtest                   # todos os tipos, score >= 65
/backtest rodovia           # só rodovias
/backtest bitcoin 70        # bitcoin com score >= 70
```

---

## 🧠 Sistema de Aprendizado

### Banco de Dados (5 tabelas)

| Tabela | Conteúdo |
|---|---|
| `usuarios` | Credenciais criptografadas + configurações |
| `historico_eventos` | Eventos dos últimos 30 dias (janela deslizante) |
| `features_agregadas` | Cache de padrões por grupo (tipo/local/dia/faixa_10min) |
| `operacoes` | Registro completo de todas as ordens |
| `pesos_estrategias` | Pesos adaptativos por estratégia |

### Score de Decisão (0–100)

| Componente | Pontos máx |
|---|---|
| Alinhado com padrão histórico (±1σ) | +25 |
| Dentro da média esperada (±10%) | +15 |
| Tendência histórica confirmada | +20 |
| Frequência hist. de alta/baixa confirmada | +20 |
| Multiplicador de confiança (n_amostras/30) | ×0.7 a ×1.0 |

**Score ≥ 65 → executa ordem** (configurável via `/config score_minimo`)

### Estratégias por Tipo

| Tipo | Estratégia | Backtest (dados sintéticos) |
|---|---|---|
| **Rodovia** | Mean-reverting por padrão horário | **73–75% de acerto** |
| **Rua** | Mean-reverting + anomalia (Ornstein-Uhlenbeck) | **58–60% de acerto** |
| **Bitcoin** | Detecção de regime (EMA crossover) + RSI + Bollinger | ~53% sintético, **melhor com dados reais** |

> **Nota sobre Bitcoin:** Com dados sintéticos (random walk), indicadores técnicos de curto prazo ficam próximos de 50%. Com dados reais da API Previsao.io (mercados que resolvem em 0 ou 1), a estratégia de regime detection funciona significativamente melhor porque os preços têm tendência clara em direção à resolução.

### Aprendizado por Resultado

Após cada mercado resolvido:
- `WIN` → peso da estratégia **+0.05** (max 3.0)
- `LOSS` → peso da estratégia **−0.03** (min 0.1)

Estratégias que acertam mais ganham mais influência no score.

---

## 🔄 Jobs Automáticos

| Job | Intervalo | O que faz |
|---|---|---|
| Ciclo de trading | 5 minutos | Escaneia mercados abertos, calcula scores, executa ordens |
| Verificação de posições | 15 minutos | Detecta mercados resolvidos, registra WIN/LOSS, ajusta pesos |
| Purga de histórico | 24 horas | Remove eventos com mais de 30 dias (janela deslizante) |

---

## 🧪 Testes

```bash
python -m pytest tests/ -v
```

**70 testes** cobrindo: segurança, validadores, banco de dados, engine de aprendizado, estratégias, formatadores e simulador.

---

## 🔐 Segurança

- Chaves API criptografadas com **Fernet (AES-128-CBC + HMAC-SHA256)**
- Chave derivada do `BOT_TOKEN` via **PBKDF2-SHA256** (390.000 iterações)
- Mensagens com credenciais deletadas automaticamente
- Inputs validados com regex antes de qualquer operação

---

## 🛠️ Utilitários Standalone

### Rebuild de features (sem iniciar o bot)

```bash
python rebuild_features.py --dias 30
```

Reconstrói todas as features em ~1s usando SQL batch + numpy vetorizado.

---

## ⚠️ Aviso

Este sistema é fornecido para fins educacionais e de automação. Trading em mercados de previsão envolve risco de perda de capital. Configure limites de risco adequados com `/config`.
