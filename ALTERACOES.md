# 📋 ALTERAÇÕES REALIZADAS NO PALPITA-BOT

## Data: 07/04/2026

---

## 🗑️ ARQUIVOS REMOVIDOS

Os seguintes arquivos foram removidos pois não serão utilizados:

- `analyzer.py` - Analisador de vídeo em tempo real (YOLO)
- `analyzer_contagem_hub.py` - Contagem via hub
- `analyzer_overlay_rects.py` - Detecção de retângulos
- `coco.names` - Labels do YOLO
- `yolov4-tiny.cfg` - Configuração do YOLO
- `historico.json` - Histórico do analyzer

---

## ✏️ ARQUIVOS MODIFICADOS

### 1. `rua_technical_indicators.py`

**Melhorias nas regras de proteção (evitar "erros bestas"):**

| Regra | Condição | Ação |
|-------|----------|------|
| `STREAK_EXTREMO_5+` | 5+ eventos consecutivos | Força reversão (98% confiança) |
| `STREAK_4_CONFIRMADO` | 4 eventos + Z-Score/RSI/Bollinger confirmando | Força reversão (95%) |
| `ZSCORE_EXTREMO` | \|Z-Score\| > 2.5 | Força reversão (95%) |
| `ZSCORE_STREAK_COMBO` | \|Z-Score\| > 2.0 + Streak >= 3 | Força reversão (92%) |
| `RSI_SOBRECOMPRADO` | RSI > 80 | Força ATE (90%) |
| `RSI_SOBREVENDIDO` | RSI < 20 | Força MAIS DE (90%) |
| `RSI_BOLLINGER_TOPO` | RSI > 70 + Bollinger > 0.85 | Força ATE (85%) |
| `RSI_BOLLINGER_FUNDO` | RSI < 30 + Bollinger < 0.15 | Força MAIS DE (85%) |
| `STREAK_3_TENDENCIA` | 3 eventos consecutivos | Ajuste progressivo |

**Novos indicadores adicionados:**

1. **`_analise_alternancia()`** - Detecta padrão de alternância (>70% = mercado alternante)
2. **`_detectar_ciclo_horario()`** - Analisa tendência por hora do dia
3. **`_volatilidade_recente()`** - Calcula regime de volatilidade
4. **`_consenso_indicadores()`** - Quantos indicadores concordam

**Função `calcular_ajuste_indicadores_rua()` atualizada:**
- Agora calcula 12 indicadores (antes eram 8)
- Adiciona campo `confianca` no output
- Ajusta força do sinal em alta volatilidade (-25%)
- Boost de confiança quando consenso >= 75%

---

### 2. `config.py`

**Novas configurações adicionadas:**

```python
# Pesos dos indicadores técnicos (soma ~1.0)
"RUA_IND_PESO_STREAK": "0.25",      # Sequências consecutivas (MAIS IMPORTANTE)
"RUA_IND_PESO_ZSCORE": "0.20",      # Detecção de outliers
"RUA_IND_PESO_RSI": "0.15",         # Índice de força relativa
"RUA_IND_PESO_MEDIAS": "0.12",      # Médias móveis
"RUA_IND_PESO_BOLLINGER": "0.10",   # Bandas de Bollinger
"RUA_IND_PESO_MOMENTUM": "0.08",    # Momentum/aceleração
"RUA_IND_PESO_DURACAO": "0.05",     # Correlação com duração
"RUA_IND_PESO_TAXA_NORM": "0.05",   # Taxa normalizada

# Gerador de sinais
"SIGNAL_CONFIANCA_MINIMA": "40",    # Confiança mínima para emitir sinal (0-100)
"SIGNAL_HISTORICO_LIMITE": "80",    # Eventos passados a analisar
```

---

### 3. `strategies/rua.py`

**Estratégia completamente reescrita para usar indicadores técnicos:**

- Integra com `rua_technical_indicators.py`
- Aplica regras de proteção automaticamente
- Ajusta score baseado nos indicadores
- Override de decisão quando regra extrema é ativada
- Versão renomeada para `rua_mean_reverting_v2`

**Novos campos no output `det`:**
- `indicadores_tecnicos` - Detalhes dos indicadores
- `streak` - Informações do streak atual
- `rsi` - Valor do RSI
- `consenso_indicadores` - % de consenso
- `regra_protecao_ativa` - Regra aplicada (se houver)
- `boost_indicadores` / `penalidade_indicadores` - Ajustes aplicados
- `decisao_forcada` - Se a decisão foi forçada por regra extrema

---

### 4. `hub_routes.py`

**Novos endpoints da API:**

```
GET /api/hub/sinal/rua
    - market_id: int (opcional)
    - mais_de: int (opcional) 
    - ate: int (opcional)
    → Retorna sinal atual com indicadores

GET /api/hub/sinal/backtest
    - limite: int (50-500, default 200)
    - tipo: str (default "rua")
    → Retorna métricas de backtest

GET /api/hub/sinal/indicadores
    - limite_historico: int (10-100, default 50)
    → Retorna indicadores técnicos atuais (debug)
```

---

## ➕ ARQUIVOS ADICIONADOS

### `signal_generator.py`

Novo módulo dedicado para geração de sinais de entrada.

**Funções principais:**

```python
# Gerar sinal assíncrono (usa banco de dados)
sinal = await gerar_sinal_rua(market_id=30159)

# Análise síncrona (para backtests)
sinal = analisar_historico_sync(historico, limiar=82)

# Backtest das regras
resultado = await backtest_sinais(limite=300)
```

**Output do sinal:**
```python
{
    'sinal': 'MAIS DE 82',          # ou 'ATÉ 82' ou 'NEUTRO - NÃO OPERAR'
    'lado': 'MAIS_DE',              # MAIS_DE | ATE | NEUTRO
    'limiar': 82,
    'confianca': 85,                # 0-100
    'score': 0.7823,                # -1 a 1
    'regra_aplicada': 'STREAK_EXTREMO_5+',
    'motivo': '🔥 STREAK DETECTADO: 5 eventos consecutivos ATE → reversão esperada',
    'indicadores': { ... },
    'timestamp': '2026-04-07T...',
}
```

**CLI para testes:**
```bash
# Gerar sinal atual
python signal_generator.py

# Executar backtest
python signal_generator.py backtest
```

---

## 🔧 COMO APLICAR AS ALTERAÇÕES

### Opção 1: Substituir arquivos manualmente

1. Faça backup dos arquivos originais
2. Substitua os arquivos:
   - `rua_technical_indicators.py`
   - `config.py`
   - `strategies/rua.py`
   - `hub_routes.py`
   - `signal_generator.py` (novo)
3. Delete os arquivos removidos (analyzer*, coco.names, etc.)

### Opção 2: Usar Git

```bash
cd palpita-bot

# Remover arquivos não utilizados
git rm analyzer.py analyzer_contagem_hub.py analyzer_overlay_rects.py
git rm coco.names yolov4-tiny.cfg historico.json

# Adicionar novo arquivo
git add signal_generator.py

# Commit
git commit -m "feat: melhorias nas regras de proteção e novo gerador de sinais"
```

---

## 🧪 TESTANDO AS ALTERAÇÕES

```bash
# Verificar sintaxe
python -m py_compile rua_technical_indicators.py
python -m py_compile signal_generator.py
python -m py_compile strategies/rua.py
python -m py_compile hub_routes.py
python -m py_compile config.py

# Testar geração de sinal
python signal_generator.py

# Executar backtest
python signal_generator.py backtest
```

---

## 🌐 TESTANDO OS ENDPOINTS

```bash
# Iniciar o servidor
python run_bot.py

# Em outro terminal:

# Gerar sinal atual
curl http://localhost:8080/api/hub/sinal/rua

# Com parâmetros
curl "http://localhost:8080/api/hub/sinal/rua?mais_de=82&ate=82"

# Backtest
curl "http://localhost:8080/api/hub/sinal/backtest?limite=200"

# Ver indicadores
curl http://localhost:8080/api/hub/sinal/indicadores
```

---

## 📊 PRINCIPAIS BENEFÍCIOS

1. **Evita "erros bestas"** - Regras de proteção forçam reversão em casos óbvios
2. **Mais indicadores** - 12 indicadores vs 8 anteriores
3. **Consenso** - Aumenta confiança quando múltiplos indicadores concordam
4. **Volatilidade** - Reduz força do sinal em mercados instáveis
5. **Módulo dedicado** - `signal_generator.py` centraliza a lógica de sinais
6. **Backtest integrado** - Teste as regras com dados históricos
7. **API REST** - Endpoints para consultar sinais e indicadores
8. **Estratégia melhorada** - `strategies/rua.py` agora usa os indicadores

---

## ⚙️ CONFIGURAÇÃO RECOMENDADA (.env)

```env
# Indicadores ativos
RUA_INDICADORES_ATIVOS=1
RUA_INDICADORES_FORCA=0.12

# Pesos (ajuste conforme backtest)
RUA_IND_PESO_STREAK=0.25
RUA_IND_PESO_ZSCORE=0.20

# Gerador de sinais
SIGNAL_CONFIANCA_MINIMA=40
SIGNAL_HISTORICO_LIMITE=80
```

---

## 📁 ESTRUTURA DE ARQUIVOS

```
palpita-bot/
├── signal_generator.py          # NOVO - Gerador de sinais
├── signal_monitor.py            # NOVO - Monitor em tempo real
├── rua_technical_indicators.py  # MODIFICADO - Indicadores técnicos
├── config.py                    # MODIFICADO - Novas configurações
├── hub_routes.py                # MODIFICADO - Novos endpoints
├── strategies/
│   └── rua.py                   # MODIFICADO - Estratégia v2
└── static/
    └── signal_dashboard.html    # NOVO - Dashboard HTML
```

---

## 🖥️ MONITOR DE SINAIS (signal_monitor.py)

Script para monitoramento contínuo de mercados:

```bash
# Monitorar continuamente
python signal_monitor.py

# Intervalo personalizado (30 segundos)
python signal_monitor.py --intervalo 30

# Com notificações Telegram
python signal_monitor.py --telegram

# Executar apenas uma vez
python signal_monitor.py --uma-vez
```

**Variáveis de ambiente:**
```env
SIGNAL_MONITOR_INTERVALO=15   # Intervalo em segundos
BOT_TOKEN=seu_token           # Token do bot Telegram
TELEGRAM_CHAT_ID=seu_chat_id  # ID do chat
```

---

## 📊 DASHBOARD HTML (static/signal_dashboard.html)

Dashboard web para visualizar sinais em tempo real.

**Para usar:**
1. Inicie o servidor: `python run_bot.py`
2. Acesse: `http://localhost:8080/static/signal_dashboard.html`

**Funcionalidades:**
- Visualização do sinal atual
- Indicadores técnicos em tempo real
- Barra de confiança
- Execução de backtest
- Atualização automática a cada 30s
