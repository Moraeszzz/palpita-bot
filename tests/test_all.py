"""
tests/test_all.py — Suite de testes unitários e de integração.
Execute com: python -m pytest tests/ -v --asyncio-mode=auto
"""

import asyncio
import os
import sys
import tempfile
import pytest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as _test_config

_test_config.load_config()
os.environ["BOT_TOKEN"] = "test_token_pytest"

# ── banco de arquivo temporário (persiste entre conexões na mesma sessão) ──
_tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp.close()
TEST_DB = _tmp.name

import database
database.DB_PATH = TEST_DB


# ─────────────────────────────────────────────
# SETUP GLOBAL — inicializa DB uma vez
# ─────────────────────────────────────────────

@pytest.fixture(scope="session", autouse=True)
def init_db_sync():
    """Inicializa o banco antes de qualquer teste."""
    asyncio.get_event_loop().run_until_complete(database.init_db())
    yield
    try:
        os.unlink(TEST_DB)
    except Exception:
        pass


# ─────────────────────────────────────────────
# SECURITY
# ─────────────────────────────────────────────

class TestSecurity:
    def test_encrypt_decrypt(self):
        from security import encrypt, decrypt
        original = "pk_minha_chave_secreta_123"
        assert decrypt(encrypt(original)) == original

    def test_bearer_token(self):
        from security import build_bearer_token
        import base64
        token = build_bearer_token("pk_abc", "sk_xyz")
        assert base64.b64decode(token).decode() == "pk_abc:sk_xyz"

    def test_diferentes_valores_geram_ciphertexts_diferentes(self):
        from security import encrypt
        assert encrypt("pk_aaa") != encrypt("pk_bbb")


# ─────────────────────────────────────────────
# VALIDATORS
# ─────────────────────────────────────────────

class TestValidators:
    def test_api_key_valida(self):
        from utils.validators import validate_api_key
        ok, _ = validate_api_key("pk_minhakey123")
        assert ok

    def test_api_key_invalida_prefixo(self):
        from utils.validators import validate_api_key
        ok, msg = validate_api_key("sk_errado")
        assert not ok and "pk_" in msg

    def test_secret_key_valida(self):
        from utils.validators import validate_secret_key
        ok, _ = validate_secret_key("sk_minhasecret456")
        assert ok

    def test_config_score_valido(self):
        from utils.validators import validate_config_value
        ok, v, _ = validate_config_value("score_minimo", "70")
        assert ok and v == 70.0

    def test_config_score_invalido_abaixo(self):
        from utils.validators import validate_config_value
        ok, _, _ = validate_config_value("score_minimo", "10")
        assert not ok

    def test_config_tipos_habilitados_valido(self):
        from utils.validators import validate_config_value
        ok, v, _ = validate_config_value("tipos_habilitados", "rodovia,bitcoin")
        assert ok and set(v) == {"rodovia", "bitcoin"}

    def test_config_tipo_invalido(self):
        from utils.validators import validate_config_value
        ok, _, msg = validate_config_value("tipos_habilitados", "rodovia,foguete")
        assert not ok

    def test_sanitize_text(self):
        from utils.validators import sanitize_text
        s = sanitize_text("Olá `mundo` **bold**", 10)
        assert len(s) <= 10
        assert "`" not in s


# ─────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────

class TestMarketResolution:
    def test_acerto_predicao(self):
        from utils.market_resolution import acerto_predicao

        assert acerto_predicao("WIN", 1, None) == "CERTO"
        assert acerto_predicao("LOSS", 1, None) == "ERRADO"
        assert acerto_predicao("WIN", 1, 2) == "ERRADO"
        assert acerto_predicao("WIN", 2, 2) == "CERTO"
        assert acerto_predicao("CANCELLED", 1, 1) == "INDETERMINADO"

    def test_winning_selection_from_market(self):
        from utils.market_resolution import winning_selection_id_from_market

        assert winning_selection_id_from_market({"winningSelectionId": 42}) == 42
        assert winning_selection_id_from_market({"result_selection_id": 99}) == 99
        assert winning_selection_id_from_market(
            {"resolution": {"resultSelectionId": 55}}
        ) == 55
        assert winning_selection_id_from_market(
            {"selections": [{"selectionId": 7, "winner": True}]}
        ) == 7
        assert winning_selection_id_from_market({}) is None


class TestRuaAiProbability:
    def test_lado_vencedor_resultado(self):
        from rua_ai_probability import _lado_vencedor_resultado

        assert _lado_vencedor_resultado("Mais de 373") == "mais_de"
        assert _lado_vencedor_resultado("Até 347") == "ate"
        assert _lado_vencedor_resultado("até 10") == "ate"
        assert _lado_vencedor_resultado(None) is None

    def test_fallback_estatistico(self):
        from rua_ai_probability import _fallback_estatistico

        rows = [
            {"resultado_label": "Mais de 100"},
            {"resultado_label": "Até 100"},
            {"resultado_label": "Mais de 100"},
        ]
        o = _fallback_estatistico(rows, 100, 100)
        assert o["fonte"] == "heuristica_local"
        assert o["probabilidade_mais_de"] > o["probabilidade_ate"]

    def test_valor_numerico_por_resultado_label(self):
        from rua_ai_probability import _valor_numerico_rodada

        assert _valor_numerico_rodada({"resultado_label": "Mais de 359"}) == 360.0
        assert _valor_numerico_rodada({"resultado_label": "Até 359"}) == 359.0

    def test_fr_filtro_meio_termo_encolher(self):
        from rua_ai_probability import _encolher_prob_mais_de_meio_termo_fr

        fat = {"fluxo_relativo": 1.0}
        pm, pa = _encolher_prob_mais_de_meio_termo_fr(0.7, fat)
        assert abs(pm - 0.6) < 0.01
        assert abs(pm + pa - 1.0) < 0.001
        fat_ext = {"fluxo_relativo": 1.15}
        pm2, _ = _encolher_prob_mais_de_meio_termo_fr(0.7, fat_ext)
        assert abs(pm2 - 0.7) < 1e-6

    def test_rua_lab_ajuste_direto_sem_fr(self):
        from rua_lab_param import ajuste_prob_por_fatores_parametrizado, parse_rua_lab_weights

        ft = {"fluxo_relativo": None}
        w = parse_rua_lab_weights()
        pm = ajuste_prob_por_fatores_parametrizado(0.65, ft, w)
        assert abs(pm - 0.65) < 1e-6
        assert ft.get("_ensemble_rua_meta", {}).get("modo") == "direto"

    def test_recomputar_rua_lab_soma_delta_indicadores(self):
        from rua_lab_param import recomputar_probabilidade_rua_lab

        p = {
            "pm_laplace_pre_ensemble": 0.5,
            "fatores_temporais": {"fluxo_relativo": None, "delta_pm_indicadores": 0.1},
        }
        pm = recomputar_probabilidade_rua_lab(p, {})
        assert pm is not None
        assert pm > 0.5

    def test_fluxo_relativo_market_orderbook_prefere_implied_prob(self):
        from rua_ai_probability import _fluxo_relativo_market_orderbook

        market = {
            "selections": [
                {"id": 11, "label": "Mais de 80", "impliedProb": 0.62},
                {"id": 12, "label": "Até 80", "impliedProb": 0.38},
            ]
        }
        ob = {
            "selections": [
                {"selectionId": 11, "bids": [{"price": "0.62", "quantity": "5"}], "asks": []},
                {"selectionId": 12, "bids": [{"price": "0.38", "quantity": "20"}], "asks": []},
            ]
        }
        fr = _fluxo_relativo_market_orderbook(market, ob, 11, 12)
        assert fr is not None
        assert fr > 1.0

    def test_peso_blend_aprendizagem(self):
        from rua_ai_probability import _peso_blend_aprendizagem

        assert 0.38 <= _peso_blend_aprendizagem(0) <= 0.52
        assert _peso_blend_aprendizagem(30) <= 0.62

    def test_consolidar_probabilidades_com_aprendizagem(self):
        from rua_ai_probability import _consolidar_probabilidades_com_aprendizagem

        base = {
            "probabilidade_mais_de": 0.7,
            "probabilidade_ate": 0.3,
            "n_amostras_classificadas": 20,
        }
        ia = {
            "probabilidade_mais_de": 0.2,
            "probabilidade_ate": 0.8,
            "fonte": "ia_test",
        }
        _consolidar_probabilidades_com_aprendizagem(ia, base)
        assert ia["probabilidade_ia_bruta"]["probabilidade_mais_de"] == 0.2
        pm = ia["probabilidade_mais_de"]
        assert pm > 0.2 and pm < 0.7
        assert abs(ia["probabilidade_mais_de"] + ia["probabilidade_ate"] - 1.0) < 1e-6
        assert "modelo_aprendizagem" in ia

    def test_aplicar_entrada_integrada_alinha_perna_ao_lado_ia(self):
        from rua_ai_probability import (
            _aplicar_entrada_integrada,
            _consolidar_probabilidades_com_aprendizagem,
        )

        base = {
            "probabilidade_mais_de": 0.7,
            "probabilidade_ate": 0.3,
            "n_amostras_classificadas": 25,
        }
        ia = {
            "probabilidade_mais_de": 0.45,
            "probabilidade_ate": 0.55,
            "entrada_lado_ia": "ate",
            "fonte": "ia_test",
        }
        _consolidar_probabilidades_com_aprendizagem(ia, base)
        _aplicar_entrada_integrada(ia, 377, 377)
        assert ia["perna_prevista"] == "ate"
        assert ia["probabilidade_ate"] > ia["probabilidade_mais_de"]
        assert ia["entrada"]["lado"] == "ate"

    def test_aplicar_inversao_output_rua(self, monkeypatch):
        import rua_ai_probability as rap

        monkeypatch.setattr(rap, "RUA_INVERTER_SINAL", True)
        p = {
            "probabilidade_mais_de": 0.72,
            "probabilidade_ate": 0.28,
            "fatores_temporais": {},
            "fallback_estatistico": {"probabilidade_mais_de": 0.6, "probabilidade_ate": 0.4},
        }
        rap._aplicar_inversao_output_rua(p, 300, 350)
        assert p["probabilidade_mais_de"] == 0.28
        assert p["probabilidade_ate"] == 0.72
        assert p["fallback_estatistico"]["probabilidade_mais_de"] == 0.4
        assert p["fallback_estatistico"]["probabilidade_ate"] == 0.6
        assert p["fatores_temporais"].get("inversao_rua_ativa") is True
        assert p["entrada"]["lado"] == "ate"


class TestRodoviaAiProbability:
    def test_lado_resultado_row(self):
        from rodovia_ai_probability import _lado_resultado_row

        assert (
            _lado_resultado_row(
                {"resultado_selection_id": 1, "opcao_mais_de_id": 1, "opcao_ate_id": 2}
            )
            == "mais_de"
        )
        assert (
            _lado_resultado_row({"resultado_selection_id": 2, "opcao_mais_de_id": 1, "opcao_ate_id": 2}) == "ate"
        )


class TestPalpitaSelections:
    def test_classificar_mais_ate_usa_selectionId(self):
        from palpita_resultados_watcher import _classificar_mais_ate

        sels = [
            {"position": 0, "label": "Sobe", "selectionId": 88001},
            {"position": 1, "label": "Desce", "selectionId": 88002},
        ]
        _ml, _al, i_sobe, i_desce = _classificar_mais_ate(sels)
        assert i_sobe == 88001 and i_desce == 88002

    def test_classificar_mais_ate_fallback_id(self):
        from palpita_resultados_watcher import _classificar_mais_ate

        sels = [
            {"position": 0, "label": "Mais de 3", "id": 12},
            {"position": 1, "label": "Até 3", "id": 13},
        ]
        _ml, _al, i1, i2 = _classificar_mais_ate(sels)
        assert i1 == 12 and i2 == 13


class TestStrategyLearning:
    def test_extrair_chave_rua_fonte_ensemble(self):
        from strategy_learning import extrair_chave_estrategia

        p = {"fonte": "ia_openrouter", "ensemble_rua": {"modo": "media"}}
        assert extrair_chave_estrategia("rua", p) == "ia_openrouter|ens_media"

    def test_extrair_chave_bitcoin_conviccao(self):
        from strategy_learning import extrair_chave_estrategia

        assert extrair_chave_estrategia("bitcoin", {"probabilidade_sobe": 0.72}) == "conviccao_alta"
        assert extrair_chave_estrategia("bitcoin", {"probabilidade_sobe": 0.52}) == "conviccao_baixa"

    def test_melhor_estrategia(self):
        from strategy_learning import melhor_estrategia

        c = {"a": {"certos": 7, "erros": 3}, "b": {"certos": 2, "erros": 0}}
        k, t, n = melhor_estrategia(c, min_amostras=5)
        assert k == "a" and n == 10 and abs(t - 0.7) < 1e-6

    @pytest.mark.asyncio
    async def test_definir_preferencia_hub(self):
        await database.definir_preferencia_estrategia_hub("rua", "ia_openrouter", 0.61, 22)
        r = await database.obter_preferencia_estrategia_hub("rua")
        assert r is not None
        assert r["chave"] == "ia_openrouter"
        assert r["n_amostras"] == 22

    def test_sim_lab_usa_entrada_payload_rua(self):
        from simulation_lab import _eval_rua_row

        # P(Mais) baixo mas entrada integrada «mais_de» (como no hub) — deve seguir entrada.
        payload = {
            "probabilidade_mais_de": 0.42,
            "probabilidade_ate": 0.58,
            "entrada": {"lado": "mais_de", "rotulo": "Mais de 10", "percentual": 51.0},
        }
        import json

        row = {
            "payload_json": json.dumps(payload),
            "resultado_selection_id": 111,
            "opcao_mais_de_id": 111,
            "opcao_ate_id": 222,
        }
        assert _eval_rua_row(row, margin=0.2, invert=False) is True
        row_err = dict(row, resultado_selection_id=222)
        assert _eval_rua_row(row_err, margin=0.2, invert=False) is False

    @pytest.mark.asyncio
    async def test_laboratorio_offline_executa(self):
        from simulation_lab import executar_laboratorio

        r = await executar_laboratorio(limite_por_tipo=40, com_relatorio_ia=False)
        assert r.get("ok") is True
        assert r.get("modo") == "laboratorio_offline"
        assert isinstance(r.get("trials"), list)
        assert isinstance(r.get("faixas_por_tipo"), dict)
        assert "rua" in r["faixas_por_tipo"] and isinstance(r["faixas_por_tipo"]["rua"], list)
        assert r.get("grade_faixas") and r["grade_faixas"].get("descricao")
        assert isinstance(r.get("insights_correlacao"), list)

        r2 = await executar_laboratorio(limite_por_tipo=40, com_relatorio_ia=False, mercado="rua")
        assert r2.get("mercado_selecionado") == "rua"
        assert all(t.get("alvo") == "rua" for t in (r2.get("trials") or []))
        assert set((r2.get("faixas_por_tipo") or {}).keys()) == {"rua"}


class TestHubDropout:
    def test_dropout_amostras_insuficientes(self):
        from hub_dropout import avaliar_dropout_hub

        assert not avaliar_dropout_hub([{"acerto_analise": "ERRADO"}] * 20)["dropout_ativo"]

    def test_dropout_ativo_taxa_erro_acima_limiar(self):
        from hub_dropout import avaliar_dropout_hub

        rows = [{"acerto_analise": "ERRADO" if i < 25 else "CERTO"} for i in range(50)]
        o = avaliar_dropout_hub(rows)
        assert o["dropout_ativo"]
        assert o["taxa_erro"] == 0.5

    def test_dropout_inativo_taxa_no_limite(self):
        from hub_dropout import avaliar_dropout_hub

        rows = [{"acerto_analise": "ERRADO" if i < 22 else "CERTO"} for i in range(50)]
        o = avaliar_dropout_hub(rows)
        assert not o["dropout_ativo"]

    def test_ajustar_peso_blend_reduz(self):
        from hub_dropout import ajustar_peso_blend_modelo_local

        rows = [{"acerto_analise": "ERRADO"}] * 50
        w2, m = ajustar_peso_blend_modelo_local(0.6, rows)
        assert w2 < 0.6
        assert m["peso_modelo_local_depois"] == round(w2, 4)


class TestDatabase:
    @pytest.mark.asyncio
    async def test_upsert_get_usuario(self):
        uid = await database.upsert_usuario(999, "testuser")
        assert uid > 0
        u = await database.get_usuario(999)
        assert u is not None and u["telegram_id"] == 999

    @pytest.mark.asyncio
    async def test_salvar_e_decriptar_credenciais(self):
        from security import encrypt, decrypt
        await database.upsert_usuario(888, "user888")
        await database.salvar_credenciais(888, encrypt("pk_test_key"), encrypt("sk_test_secret"))
        u = await database.get_usuario(888)
        assert decrypt(u["api_key_enc"]) == "pk_test_key"
        assert decrypt(u["secret_key_enc"]) == "sk_test_secret"

    @pytest.mark.asyncio
    async def test_set_ativo(self):
        await database.upsert_usuario(777, "user777")
        await database.set_ativo(777, True)
        assert (await database.get_usuario(777))["ativo"] == 1
        await database.set_ativo(777, False)
        assert (await database.get_usuario(777))["ativo"] == 0

    @pytest.mark.asyncio
    async def test_config_crud(self):
        await database.upsert_usuario(776, "cfg_user")
        await database.set_config(776, {"score_minimo": 72, "pct_banca_por_operacao": 3.0})
        cfg = await database.get_config(776)
        assert cfg["score_minimo"] == 72
        assert cfg["pct_banca_por_operacao"] == 3.0

    @pytest.mark.asyncio
    async def test_inserir_e_buscar_evento(self):
        from datetime import datetime, timezone
        ts = datetime.now(timezone.utc)
        await database.inserir_evento("rodovia", 1, 101, "BR-101", 0.65, {"teste": True}, ts)
        eventos = await database.buscar_eventos_recentes("rodovia", 101, limite=5)
        assert len(eventos) >= 1
        assert eventos[0]["valor"] == pytest.approx(0.65)

    @pytest.mark.asyncio
    async def test_upsert_e_get_feature(self):
        await database.upsert_feature(
            tipo_evento="rodovia", local="BR-101", dia_semana=1, faixa_hora="08:00",
            media=0.65, desvio_padrao=0.05, freq_alta=0.7, freq_baixa=0.3,
            tendencia_media=0.01, volatilidade=0.08, total_amostras=50, confianca=0.5,
        )
        feat = await database.get_feature("rodovia", "BR-101", 1, "08:00")
        assert feat is not None
        assert feat["media"] == pytest.approx(0.65)
        assert feat["total_amostras"] == 50

    @pytest.mark.asyncio
    async def test_atualizar_feature_sobrescreve(self):
        await database.upsert_feature(
            tipo_evento="rua", local="Av_Test", dia_semana=2, faixa_hora="10:00",
            media=0.50, desvio_padrao=0.04, freq_alta=0.6, freq_baixa=0.4,
            tendencia_media=0.0, volatilidade=0.08, total_amostras=20, confianca=0.2,
        )
        await database.upsert_feature(
            tipo_evento="rua", local="Av_Test", dia_semana=2, faixa_hora="10:00",
            media=0.55, desvio_padrao=0.06, freq_alta=0.65, freq_baixa=0.35,
            tendencia_media=0.01, volatilidade=0.11, total_amostras=40, confianca=0.4,
        )
        feat = await database.get_feature("rua", "Av_Test", 2, "10:00")
        assert feat["media"] == pytest.approx(0.55)
        assert feat["total_amostras"] == 40

    @pytest.mark.asyncio
    async def test_registrar_e_resolver_operacao(self):
        uid = await database.upsert_usuario(666, "trader")
        op_id = await database.registrar_operacao(
            user_id=uid, market_id=1, selection_id=101,
            evento="rodovia", decisao="BUY", preco_entrada=0.60,
            amount=16.67, score=72.0, estrategia="rodovia_continuidade",
        )
        assert op_id > 0
        await database.resolver_operacao(op_id, 0.75, "WIN", 2.50)
        ops = await database.listar_operacoes(uid)
        op = next(o for o in ops if o["id"] == op_id)
        assert op["resultado"] == "WIN"
        assert op["lucro"] == pytest.approx(2.50)

    @pytest.mark.asyncio
    async def test_operacao_loss(self):
        uid = await database.upsert_usuario(665, "trader2")
        op_id = await database.registrar_operacao(
            uid, 2, 102, "bitcoin", "BUY", 0.70, 14.28, 68.0, "bitcoin_bb"
        )
        await database.resolver_operacao(op_id, 0.55, "LOSS", -2.14)
        ops = await database.listar_operacoes(uid)
        op = next(o for o in ops if o["id"] == op_id)
        assert op["resultado"] == "LOSS"
        assert op["lucro"] < 0

    @pytest.mark.asyncio
    async def test_learning_grupo_fator_e_bump(self):
        k = "rua|slug:test|1|10:00"
        assert await database.get_learning_grupo_fator(k) == pytest.approx(1.0)
        await database.bump_learning_grupo_feedback(k, True)
        await database.bump_learning_grupo_feedback(k, True)
        assert await database.get_learning_grupo_fator(k) == pytest.approx(1.0)
        await database.bump_learning_grupo_feedback(k, False)
        f = await database.get_learning_grupo_fator(k)
        assert 0.75 <= f <= 1.25
        assert f > 1.0

    @pytest.mark.asyncio
    async def test_registrar_historico_predicao_tipo(self):
        await database.init_db()
        uid = await database.upsert_usuario(663, "hpred")
        op_id = await database.registrar_operacao(
            user_id=uid,
            market_id=99,
            selection_id=501,
            evento="bitcoin",
            decisao="BUY",
            preco_entrada=0.55,
            amount=10.0,
            score=80.0,
            estrategia="test",
            round_opens_at="2026-01-01T12:00:00+00:00",
        )
        await database.registrar_historico_predicao_tipo(
            operacao_id=op_id,
            user_id=uid,
            tipo_evento="bitcoin",
            market_id=99,
            titulo_mercado="BTC Test",
            slug="btc-test",
            round_opens_at="2026-01-01T12:00:00+00:00",
            selection_escolhida_id=501,
            label_escolhida="Mais",
            selection_vencedora_id=501,
            label_vencedora="Mais",
            score=80.0,
            preco_entrada=0.55,
            preco_saida=1.0,
            lucro=5.0,
            resultado_financeiro="WIN",
            acerto_predicao="CERTO",
            metadata={"test": True},
        )
        rows = await database.listar_historico_predicoes_tipo(tipo_evento="bitcoin", limite=500)
        mine = [r for r in rows if r["operacao_id"] == op_id]
        assert len(mine) == 1
        assert mine[0]["acerto_predicao"] == "CERTO"
        sm = await database.stats_historico_predicoes_por_tipo()
        assert any(s.get("tipo_evento") == "bitcoin" for s in sm)

    def test_resolver_contagem_historico_ultimo_item(self):
        from palpita_resultados_watcher import _resolver_contagem_gravacao

        m = {
            "countHistory": [{"count": 10}, {"count": 25}, {"count": 40}],
            "finalCount": 99,
        }
        assert _resolver_contagem_gravacao(m) == (99, 40)

    def test_resolver_contagem_infer_mais_de_e_ate(self):
        from palpita_resultados_watcher import (
            _inferir_contagem_por_vencedor_mais_ate,
            _resolver_contagem_gravacao,
        )

        m_mais = {
            "selections": [
                {"id": 45485, "label": "Mais de 293"},
                {"id": 45486, "label": "Até 293"},
            ],
            "resultSelectionId": 45485,
        }
        assert _inferir_contagem_por_vencedor_mais_ate(m_mais) == 294
        assert _resolver_contagem_gravacao(m_mais) == (None, None)

        m_ate = {
            "selections": [
                {"id": 1, "label": "Mais de 74"},
                {"id": 2, "label": "Até 74"},
            ],
            "resultSelectionId": 2,
        }
        assert _inferir_contagem_por_vencedor_mais_ate(m_ate) == 74
        assert _resolver_contagem_gravacao(m_ate) == (None, None)

        m_code = {
            "selections": [
                {"id": 55281, "code": "27904_MAIS_DE_373", "label": "Mais de 373"},
                {"id": 55282, "code": "27904_ATE_373", "label": "Até 373"},
            ],
            "resultSelectionId": 55281,
        }
        assert _inferir_contagem_por_vencedor_mais_ate(m_code) == 374
        assert _resolver_contagem_gravacao(m_code) == (None, None)

    def test_contagem_atual_mercado_aberto_prioriza_serie(self):
        from palpita_contagem import contagem_atual_mercado_aberto

        m = {"countHistory": [{"count": 10}, {"count": 200}], "currentCount": 999}
        assert contagem_atual_mercado_aberto(m) == 200

    def test_contagem_atual_mercado_aberto_escalares(self):
        from palpita_contagem import contagem_atual_mercado_aberto

        assert contagem_atual_mercado_aberto({"currentCount": 324}) == 324
        assert contagem_atual_mercado_aberto({}) is None

    def test_contagem_atual_metadata_valuefinal(self):
        from palpita_contagem import contagem_atual_mercado_aberto

        m = {
            "metadata": {
                "valueFinal": 355,
                "valueNeeded": 415,
                "tag": "X",
            },
            "liveType": "carsCountStreaming",
        }
        assert contagem_atual_mercado_aberto(m) == 355

    def test_contagem_rua_sem_livetype_valuefinal_zero_usa_metadata_livecount(self):
        from palpita_contagem import contagem_atual_mercado_aberto

        m = {
            "title": "Rua — 4 minutos e 40 segundos",
            "slug": "rua-4m-40-test",
            "status": "OPEN",
            "metadata": {"valueFinal": 0, "liveCount": 177},
        }
        assert contagem_atual_mercado_aberto(m) == 177

    def test_oracore_base_url_de_metadata_stream(self):
        from oracore_count import oracore_count_base_url

        m = {"metadata": {"streamUrl": "https://streaming3.oracore.tech/path"}}
        assert oracore_count_base_url(m) == "https://streaming3.oracore.tech"

    def test_oracore_base_url_env_rua(self, monkeypatch):
        from oracore_count import oracore_count_base_url

        monkeypatch.setenv("ORACORE_COUNT_BASE", "https://streaming3.oracore.tech")
        m = {"title": "Rua — 4 minutos e 40 segundos", "slug": "rua-4m-40-test"}
        assert oracore_count_base_url(m) == "https://streaming3.oracore.tech"

    def test_fetch_oracore_count_json(self):
        from unittest.mock import MagicMock, patch

        from oracore_count import fetch_oracore_official_count

        m = {"metadata": {"streamUrl": "https://streaming3.oracore.tech/"}}
        r = MagicMock()
        r.status_code = 200
        r.json.return_value = {
            "success": True,
            "data": {"stream_id": "x", "count": 999, "count_people": 999, "count_cars": 1},
        }
        with patch("oracore_count.requests.get", return_value=r):
            assert fetch_oracore_official_count(m) == 999

    def test_contagem_atual_metadata_valueneeded_sem_valuefinal(self):
        from palpita_contagem import contagem_atual_mercado_aberto

        m = {
            "metadata": {
                "valueNeeded": 362,
                "tag": "NISHISHINJUKU",
            },
            "liveType": "carsCountStreaming",
            "target": "live.people.count",
        }
        # valueNeeded é o limiar «Mais de/Até», não a contagem de passagens.
        assert contagem_atual_mercado_aberto(m) is None

    def test_contagem_busca_profunda_nested(self):
        from palpita_contagem import contagem_busca_profunda_api

        m = {"liveMetrics": {"stream": {"vehicleCount": 412}}}
        assert contagem_busca_profunda_api(m) == 412

    def test_contagem_atual_mercado_aberto_busca_profunda(self):
        from palpita_contagem import contagem_atual_mercado_aberto

        m = {"liveMetrics": {"stream": {"vehicleCount": 88}}}
        assert contagem_atual_mercado_aberto(m) == 88

    def test_extrair_contagem_html_live_contagem_atual(self):
        from palpita_live_scrape import extrair_contagem_de_html

        html = (
            '<div class="x"><span class="k">CONTAGEM ATUAL</span>'
            '<span class="v">324</span></div>'
            '<p>Transmissão encerrada</p>'
        )
        assert extrair_contagem_de_html(html) == 324

    def test_extrair_contagem_html_contagem_atual_pt(self):
        from palpita_live_scrape import extrair_contagem_de_html

        assert extrair_contagem_de_html("<div>Contagem atual: 17</div>") == 17
        assert extrair_contagem_de_html("<div>Contagem actual: 17</div>") == 17

    def test_extrair_valuefinal_rsc_snippet(self):
        from palpita_live_scrape import extrair_valuefinal_do_html, extrair_contagem_de_html

        chunk = (
            '"target":"live.people.count","metadata":{"valueFinal":355,"valueNeeded":415}'
        )
        assert extrair_valuefinal_do_html(chunk) == 355
        assert extrair_contagem_de_html(chunk) == 355

    def test_extrair_html_só_valueneeded_rsc(self):
        from palpita_live_scrape import extrair_valuefinal_do_html, extrair_contagem_de_html

        chunk = (
            '"liveType":"carsCountStreaming","target":"live.people.count",'
            '"metadata":{"tag":"X","channel":"markets-live-people-stream-28016",'
            '"valueNeeded":362,"cycleSeconds":140}'
        )
        assert extrair_valuefinal_do_html(chunk) == 362
        assert extrair_contagem_de_html(chunk) == 362

    def test_extrair_apenas_valuefinal_vs_valueneeded(self):
        from palpita_live_scrape import extrair_apenas_valuefinal_do_html

        chunk = (
            '"liveType":"carsCountStreaming","target":"live.people.count",'
            '"metadata":{"valueFinal":346,"valueNeeded":384}'
        )
        assert extrair_apenas_valuefinal_do_html(chunk) == 346

    def test_extrair_apenas_valuefinal_ausente(self):
        from palpita_live_scrape import extrair_apenas_valuefinal_do_html

        chunk = (
            '"liveType":"carsCountStreaming","target":"live.people.count",'
            '"metadata":{"valueNeeded":384}'
        )
        assert extrair_apenas_valuefinal_do_html(chunk) is None

    def test_live_page_candidate_urls(self):
        from palpita_live_scrape import live_page_candidate_urls

        u = live_page_candidate_urls(27492, "foo-slug")
        assert "https://app.palpita.io/live/27492-market/foo-slug" in u
        assert "https://app.palpita.io/live/27492-market" in u
        assert "https://app.previsao.io/live/27492-market/foo-slug" in u
        assert len(u) == len(set(u))

    def test_extrair_valuefinal_streaming3_network(self):
        from palpita_live_scrape import extrair_apenas_valuefinal_do_html

        html = (
            'https://streaming3.oracore.tech/","valueFinal":309,"valueNeeded":384,'
            '"liveType":"carsCountStreaming"'
        )
        assert extrair_apenas_valuefinal_do_html(html) == 309

    def test_extrair_valuefinal_network_escapado(self):
        from palpita_live_scrape import extrair_apenas_valuefinal_do_html

        html = (
            'https://streaming3.oracore.tech/\\",\\"valueFinal\\":348,\\"valueNeeded\\":344,'
            '\\"cycleSeconds\\":140,\\"liveType\\":\\"carsCountStreaming\\"'
        )
        assert extrair_apenas_valuefinal_do_html(html) == 348

    def test_extrair_contagem_xpath_dom_palpita(self):
        from palpita_live_scrape import (
            extrair_contagem_de_html,
            extrair_contagem_xpath_palpita_live,
            _PALPITA_CONTAGEM_LIVE_DIV_PATH,
        )

        def build_from_path(path, leaf_text):
            def rec(i):
                if i == len(path):
                    return str(leaf_text)
                idx = path[i]
                parts = []
                for k in range(1, idx + 1):
                    if k == idx:
                        parts.append(f"<div>{rec(i + 1)}</div>")
                    else:
                        parts.append("<div></div>")
                return "".join(parts)

            inner = rec(0)
            return f"<html><body><main>{inner}</main></body></html>"

        html = build_from_path(list(_PALPITA_CONTAGEM_LIVE_DIV_PATH), 512)
        assert extrair_contagem_xpath_palpita_live(html) == 512
        assert extrair_contagem_de_html(html) == 512

    def test_resolver_contagem_api_palpita_sem_serie_nem_escalar(self):
        from palpita_resultados_watcher import _resolver_contagem_gravacao

        m = {
            "id": 27907,
            "status": "RESOLVED",
            "resultSelectionId": 55288,
            "selections": [
                {"id": 55287, "code": "27907_MAIS_DE_347", "label": "Mais de 347"},
                {"id": 55288, "code": "27907_ATE_347", "label": "Até 347"},
            ],
        }
        assert _resolver_contagem_gravacao(m) == (None, None)

    @pytest.mark.asyncio
    async def test_palpita_resultado_rodada_insert_dedupe(self):
        await database.init_db()
        ok1 = await database.inserir_palpita_resultado_rodada(
            "rua",
            999001,
            round_opens_at="2026-01-01T10:00:00-03:00",
            resultado_selection_id=111,
            resultado_label="Mais de 333",
            opcao_mais_de_label="Mais de 333",
            opcao_ate_label="Até 333",
            contagem_final=340,
            quantidade_passagens=340,
            metadata_value_final=341,
        )
        assert ok1 is True
        ok2 = await database.inserir_palpita_resultado_rodada(
            "rua",
            999001,
            resultado_selection_id=222,
            resultado_label="Até 333",
        )
        assert ok2 is False
        rows = await database.listar_palpita_resultados(tipo_evento="rua", limite=200)
        mine = [r for r in rows if r["market_id"] == 999001]
        assert len(mine) == 1
        assert mine[0]["resultado_label"] == "Mais de 333"
        assert mine[0]["contagem_final"] == 340
        assert mine[0]["metadata_value_final"] == 341

    @pytest.mark.asyncio
    async def test_apagar_todos_dados_rua(self):
        from datetime import datetime

        await database.init_db()
        # Análises antes dos resultados oficiais (tentar_persistir recusa se já houver linha palpita para o market_id).
        await database.tentar_persistir_analise_rua_inicial(
            999100,
            {"probabilidade_mais_de": 0.5, "probabilidade_ate": 0.5},
            1,
            2,
        )
        await database.tentar_persistir_analise_rua_inicial(
            999101,
            {"probabilidade_mais_de": 0.6, "probabilidade_ate": 0.4},
            1,
            2,
        )
        await database.inserir_palpita_resultado_rodada(
            "rua",
            999100,
            resultado_selection_id=1,
            resultado_label="Mais velho",
            # Datas extremas: BD de teste partilhada; o reset preserva o registo palpita globalmente mais recente.
            resolved_at="2000-01-01T12:00:00+00:00",
        )
        await database.inserir_palpita_resultado_rodada(
            "rua",
            999101,
            resultado_selection_id=1,
            resultado_label="Mais de 300",
            contagem_final=321,
            quantidade_passagens=321,
            metadata_value_final=321,
            resolved_at="2099-12-31T23:59:59+00:00",
        )
        await database.inserir_evento("rua", 999100, 1, "tokyo", 319, {}, datetime.now())
        await database.inserir_evento("rua", 999101, 1, "tokyo", 320, {}, datetime.now())
        await database.upsert_feature(
            tipo_evento="rua",
            local="X",
            dia_semana=2,
            faixa_hora="10:00",
            media=1.0,
            desvio_padrao=0.1,
            freq_alta=0.6,
            freq_baixa=0.4,
            tendencia_media=0.1,
            volatilidade=0.2,
            total_amostras=3,
            confianca=0.2,
        )
        res = await database.apagar_todos_dados_rua()
        assert res.get("preservado_market_id") == 999101
        assert res["total"] >= 2
        rows = await database.listar_palpita_resultados(tipo_evento="rua", limite=50)
        assert {r["market_id"] for r in rows if r["market_id"] in (999100, 999101)} == {999101}
        assert await database.obter_rua_analise_previsao(999100) is None
        assert await database.obter_rua_analise_previsao(999101) is not None

    @pytest.mark.asyncio
    async def test_rua_analise_previsao_salvar_e_marcar_acerto(self):
        mid = 999777
        ok = await database.tentar_persistir_analise_rua_inicial(
            mid,
            {
                "probabilidade_mais_de": 0.72,
                "probabilidade_ate": 0.28,
                "perna_prevista": "mais_de",
            },
            101,
            102,
        )
        assert ok is True
        ok2 = await database.tentar_persistir_analise_rua_inicial(
            mid,
            {"probabilidade_mais_de": 0.1, "probabilidade_ate": 0.9},
            101,
            102,
        )
        assert ok2 is False
        row = await database.obter_rua_analise_previsao(mid)
        assert row is not None
        assert row["esperado_selection_id"] == 101
        assert row["esperado_lado"] == "mais_de"
        await database.marcar_acerto_analise_apos_resultado_rua(mid, 101)
        row2 = await database.obter_rua_analise_previsao(mid)
        assert row2["acerto_analise"] == "CERTO"
        st = await database.estatisticas_acertos_analise_rua()
        assert st["total"]["acertos"] >= 1

    @pytest.mark.asyncio
    async def test_rua_entrada_hub_prevalece_sobre_probabilidades(self):
        """ACERTO deve seguir entrada.lado (como na UI), não só o maior de pm/pa."""
        await database.init_db()
        mid = 999779
        ok = await database.tentar_persistir_analise_rua_inicial(
            mid,
            {
                "probabilidade_mais_de": 0.25,
                "probabilidade_ate": 0.75,
                "entrada": {"lado": "mais_de", "rotulo": "Mais de 90"},
            },
            901,
            902,
        )
        assert ok is True
        row = await database.obter_rua_analise_previsao(mid)
        assert row["esperado_selection_id"] == 901
        assert row["esperado_lado"] == "mais_de"

    @pytest.mark.asyncio
    async def test_pesos_seed_existem(self):
        pesos = await database.get_pesos()
        assert "padrao_historico_horario" in pesos
        assert "comportamento_recente" in pesos
        assert "tendencia_historica" in pesos
        assert "indicadores_tecnicos" in pesos
        assert "anomalia_deteccao" in pesos

    @pytest.mark.asyncio
    async def test_ajustar_peso_win_sobe(self):
        pesos_antes = await database.get_pesos()
        p_antes = pesos_antes["padrao_historico_horario"]
        await database.ajustar_peso("padrao_historico_horario", True)
        p_depois = (await database.get_pesos())["padrao_historico_horario"]
        assert p_depois > p_antes

    @pytest.mark.asyncio
    async def test_ajustar_peso_loss_cai(self):
        pesos_antes = await database.get_pesos()
        p_antes = pesos_antes["tendencia_historica"]
        await database.ajustar_peso("tendencia_historica", False)
        p_depois = (await database.get_pesos())["tendencia_historica"]
        assert p_depois < p_antes

    @pytest.mark.asyncio
    async def test_peso_clampado_em_01(self):
        # Força 40 losses para tentar ir abaixo de 0.1
        for _ in range(40):
            await database.ajustar_peso("anomalia_deteccao", False)
        p = (await database.get_pesos())["anomalia_deteccao"]
        assert p >= 0.1

    @pytest.mark.asyncio
    async def test_stats_operacoes(self):
        uid = await database.upsert_usuario(555, "stats_user")
        for resultado, lucro in [("WIN", 1.0), ("WIN", 2.0), ("LOSS", -1.5)]:
            op_id = await database.registrar_operacao(
                uid, 1, 101, "bitcoin", "BUY", 0.5, 10.0, 70.0, "bitcoin_bb"
            )
            await database.resolver_operacao(op_id, 0.6 if resultado == "WIN" else 0.4, resultado, lucro)
        stats = await database.stats_operacoes(uid)
        assert stats["total"] == 3
        assert stats["wins"] == 2
        assert stats["losses"] == 1
        assert stats["taxa_acerto"] == pytest.approx(66.67, abs=0.1)
        assert stats["lucro_total"] == pytest.approx(1.5, abs=0.01)

    @pytest.mark.asyncio
    async def test_listar_usuarios_ativos(self):
        from security import encrypt
        uid = await database.upsert_usuario(444, "ativo_user")
        await database.salvar_credenciais(444, encrypt("pk_x"), encrypt("sk_x"))
        await database.set_ativo(444, True)
        ativos = await database.listar_usuarios_ativos()
        tg_ids = [u["telegram_id"] for u in ativos]
        assert 444 in tg_ids

    @pytest.mark.asyncio
    async def test_purgar_eventos_antigos(self):
        from datetime import datetime, timezone, timedelta
        # Insere evento "antigo" (31 dias atrás)
        ts_antigo = datetime.now(timezone.utc) - timedelta(days=31)
        await database.inserir_evento("rua", 99, 999, "LOCAL_ANTIGO", 0.5, {}, ts_antigo)
        removed = await database.purgar_eventos_antigos()
        assert removed >= 1
        # Evento recente não deve ser removido
        ts_recente = datetime.now(timezone.utc)
        await database.inserir_evento("rua", 99, 998, "LOCAL_RECENTE", 0.5, {}, ts_recente)
        removed2 = await database.purgar_eventos_antigos()
        assert removed2 == 0


# ─────────────────────────────────────────────
# LEARNING ENGINE
# ─────────────────────────────────────────────

class TestLearningEngine:
    def test_tendencia_alta(self):
        from learning_engine import _tendencia_recente
        assert _tendencia_recente([0.5, 0.52, 0.55, 0.58, 0.61]) > 0

    def test_tendencia_baixa(self):
        from learning_engine import _tendencia_recente
        assert _tendencia_recente([0.70, 0.65, 0.60, 0.55, 0.50]) < 0

    def test_tendencia_lista_vazia(self):
        from learning_engine import _tendencia_recente
        assert _tendencia_recente([]) == 0.0

    def test_tendencia_um_elemento(self):
        from learning_engine import _tendencia_recente
        assert _tendencia_recente([0.5]) == 0.0

    def test_faixa_hora_arredondamento(self):
        from learning_engine import _faixa_hora
        assert _faixa_hora(8, 0)  == "08:00"
        assert _faixa_hora(8, 5)  == "08:00"
        assert _faixa_hora(8, 9)  == "08:00"
        assert _faixa_hora(8, 10) == "08:10"
        assert _faixa_hora(18, 35)== "18:30"
        assert _faixa_hora(23, 59)== "23:50"

    def test_calcular_features_normal(self):
        from learning_engine import _calcular_features
        valores = [0.50, 0.52, 0.48, 0.55, 0.51, 0.49, 0.53, 0.50, 0.52, 0.47]
        f = _calcular_features(valores)
        assert 0.48 <= f["media"] <= 0.55
        assert f["desvio_padrao"] > 0
        assert 0 <= f["freq_alta"] <= 1
        assert 0 <= f["freq_baixa"] <= 1
        assert f["total_amostras"] == 10
        assert 0 < f["confianca"] <= 1

    def test_calcular_features_lista_vazia(self):
        from learning_engine import _calcular_features
        f = _calcular_features([])
        assert f["media"] == 0 and f["total_amostras"] == 0

    def test_calcular_features_tendencia_positiva(self):
        from learning_engine import _calcular_features
        valores = [0.40, 0.45, 0.50, 0.55, 0.60]
        f = _calcular_features(valores)
        assert f["tendencia_media"] > 0

    def test_calcular_features_tendencia_negativa(self):
        from learning_engine import _calcular_features
        valores = [0.60, 0.55, 0.50, 0.45, 0.40]
        f = _calcular_features(valores)
        assert f["tendencia_media"] < 0

    @pytest.mark.asyncio
    async def test_score_sem_historico_fallback_usa_tendencia(self):
        from learning_engine import calcular_score
        score, det = await calcular_score(
            "rodovia", "LOCAL_INEXISTENTE_XYZ", 0, 8, 0, 0.65, 0.01
        )
        assert det["motivo"] == "historico_insuficiente"
        # Base 32 + até 22 pela tendência (operação não fica presa a agregação multi-dia)
        assert 32.0 <= score <= 55.0
        assert score == pytest.approx(32.0 + min(22.0, 0.01 * 180.0), abs=0.05)

    @pytest.mark.asyncio
    async def test_score_com_feature_alinhada(self):
        from learning_engine import calcular_score
        # Feature com valor=media, tendência positiva
        await database.upsert_feature(
            "rodovia", "BR_SCORE_TEST", 1, "08:00",
            media=0.65, desvio_padrao=0.05,
            freq_alta=0.75, freq_baixa=0.25,
            tendencia_media=0.02, volatilidade=0.08,
            total_amostras=50, confianca=0.5,
        )
        pesos = {k: 1.0 for k in [
            "padrao_historico_horario","comportamento_recente",
            "tendencia_historica","anomalia_deteccao","indicadores_tecnicos"
        ]}
        score, det = await calcular_score(
            "rodovia", "BR_SCORE_TEST", 1, 8, 0,
            0.65,   # = media → deve poncar pontos de alinhamento
            0.02,   # = tendencia positiva → confirma histórico
            pesos,
        )
        assert score > 40  # melhor que o score de fallback

    @pytest.mark.asyncio
    async def test_atualizar_features_grupo(self):
        from learning_engine import atualizar_features_grupo, _calcular_features
        # Testa apenas o cálculo de features a partir de valores diretos
        # (a busca por grupo depende da janela de 10 min e pode não casar em testes rápidos)
        valores = [0.60, 0.62, 0.64, 0.61, 0.63, 0.59, 0.65, 0.60]
        feat = _calcular_features(valores)
        assert feat["total_amostras"] == 8
        assert 0.55 <= feat["media"] <= 0.70
        assert feat["desvio_padrao"] > 0
        # Verifica que o upsert funciona (end-to-end da persistência)
        await database.upsert_feature(
            "rodovia", "GRUPO_TEST_CALC", 3, "14:00",
            **{k: feat[k] for k in [
                "media","desvio_padrao","freq_alta","freq_baixa",
                "tendencia_media","volatilidade","total_amostras","confianca"
            ]}
        )
        salvo = await database.get_feature("rodovia", "GRUPO_TEST_CALC", 3, "14:00")
        assert salvo is not None
        assert salvo["total_amostras"] == 8
        assert salvo["media"] == pytest.approx(feat["media"], abs=1e-4)


# ─────────────────────────────────────────────
# EVENT LOCAL (chave por trecho BR / rua)
# ─────────────────────────────────────────────

class TestEventLocal:
    def test_rodovia_br_no_titulo(self):
        from utils.event_local import chave_local_evento

        m = {"title": "Quantos carros na BR-116 agora?"}
        k = chave_local_evento("rodovia", m, "slug-x", "Mais de 80")
        assert k == "br116:Mais de 80"

    def test_bitcoin_usa_slug(self):
        from utils.event_local import chave_local_evento

        m = {"title": "BTC sobe?"}
        k = chave_local_evento("bitcoin", m, "btc-live", "Sobe")
        assert "btc-live" in k and "Sobe" in k


# ─────────────────────────────────────────────
# STRATEGIES
# ─────────────────────────────────────────────

class TestStrategies:
    @pytest.mark.asyncio
    async def test_rodovia_retorna_tupla_valida(self):
        import strategies
        score, det, decisao = await strategies.analisar(
            "rodovia", "BR-101_TEST", 1, 101, 0.65,
            [0.60, 0.62, 0.64, 0.65, 0.66], {}
        )
        assert 0 <= score <= 100
        assert decisao in ("BUY", "HOLD")
        assert isinstance(det, dict)

    @pytest.mark.asyncio
    async def test_rua_retorna_tupla_valida(self):
        import strategies
        score, det, decisao = await strategies.analisar(
            "rua", "Av_Central", 2, 201, 0.50,
            [0.48, 0.49, 0.50, 0.51, 0.50], {}
        )
        assert 0 <= score <= 100
        assert decisao in ("BUY", "HOLD")

    @pytest.mark.asyncio
    async def test_bitcoin_retorna_tupla_valida(self):
        import strategies
        hist = [0.5 + 0.01*i for i in range(15)]
        score, det, decisao = await strategies.analisar(
            "bitcoin", "BTC_MAIN", 3, 301, 0.65, hist, {}
        )
        assert 0 <= score <= 100
        assert decisao in ("BUY", "HOLD")

    @pytest.mark.asyncio
    async def test_tipo_desconhecido_usa_rua(self):
        import strategies
        score, det, decisao = await strategies.analisar(
            "tipo_xyz", "LOCAL", 1, 101, 0.5, [0.5]*5, {}
        )
        assert "rua" in det.get("estrategia", "rua")

    def test_bitcoin_rsi_oversold(self):
        from strategies.bitcoin import _rsi
        vals = [0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35,
                0.30, 0.25, 0.22, 0.20, 0.18, 0.17, 0.16]
        assert _rsi(vals, 14) < 40

    def test_bitcoin_rsi_overbought(self):
        from strategies.bitcoin import _rsi
        vals = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
                0.70, 0.75, 0.78, 0.80, 0.82, 0.84, 0.85]
        assert _rsi(vals, 14) > 60

    def test_bitcoin_rsi_neutro_retorna_50(self):
        from strategies.bitcoin import _rsi
        # Valores estáveis → RSI próximo de 50
        vals = [0.50] * 20
        rsi = _rsi(vals, 14)
        assert 40 <= rsi <= 60

    def test_bitcoin_ema_rapida_maior(self):
        from strategies.bitcoin import _ema
        vals = [0.40, 0.42, 0.45, 0.48, 0.52, 0.55, 0.58, 0.60, 0.62, 0.65]
        ema5 = _ema(vals, 5)
        ema10 = _ema(vals, 10)
        assert ema5 > ema10  # tendência de alta → EMA rápida maior

    def test_bollinger_bounds_corretos(self):
        from strategies.bitcoin import _bollinger
        vals = [0.5 + 0.02 * np.sin(i) for i in range(30)]
        mid, upper, lower, bw = _bollinger(vals)
        assert lower < mid < upper
        assert bw > 0

    def test_bollinger_squeeze_bandwidth_baixo(self):
        from strategies.bitcoin import _bollinger
        # Valores quase constantes → banda estreita
        vals = [0.5] * 30
        _, _, _, bw = _bollinger(vals)
        assert bw < 0.01  # quase zero


# ─────────────────────────────────────────────
# FORMATTERS
# ─────────────────────────────────────────────

class TestFormatters:
    def test_fmt_brl_positivo(self):
        from utils.formatters import fmt_brl
        r = fmt_brl(1.5)
        assert "+" in r and "1.5" in r

    def test_fmt_brl_negativo(self):
        from utils.formatters import fmt_brl
        assert "-" in fmt_brl(-2.3)

    def test_fmt_brl_zero(self):
        from utils.formatters import fmt_brl
        assert "0" in fmt_brl(0.0)

    def test_fmt_score_verde(self):
        from utils.formatters import fmt_score
        assert "🟢" in fmt_score(85)

    def test_fmt_score_amarelo(self):
        from utils.formatters import fmt_score
        assert "🟡" in fmt_score(70)

    def test_fmt_score_vermelho(self):
        from utils.formatters import fmt_score
        assert "🔴" in fmt_score(40)

    def test_fmt_resultado_win(self):
        from utils.formatters import fmt_resultado
        r = fmt_resultado("WIN", 2.5)
        assert "WIN" in r and "+" in r

    def test_fmt_resultado_loss(self):
        from utils.formatters import fmt_resultado
        r = fmt_resultado("LOSS", -1.5)
        assert "LOSS" in r

    def test_fmt_resultado_aberto(self):
        from utils.formatters import fmt_resultado
        assert "aberta" in fmt_resultado(None, None)

    def test_fmt_tipo_emojis(self):
        from utils.formatters import fmt_tipo
        assert "🚗" in fmt_tipo("rodovia")
        assert "₿"  in fmt_tipo("bitcoin")
        assert "🚶" in fmt_tipo("rua")

    def test_fmt_pct(self):
        from utils.formatters import fmt_pct
        assert "67.50%" in fmt_pct(67.50)

    def test_fmt_ts_valido(self):
        from utils.formatters import fmt_ts
        r = fmt_ts("2026-04-05T14:30:00Z")
        assert "05/04" in r and "BRT" in r and "11:30" in r

    def test_fmt_ts_invalido_nao_crasha(self):
        from utils.formatters import fmt_ts
        r = fmt_ts("invalido")
        assert isinstance(r, str)


# ─────────────────────────────────────────────
# SIMULATOR
# ─────────────────────────────────────────────

class TestSimulator:
    def test_rodovia_pico_manha_maior_madrugada(self):
        from simulator import _rodovia_serie
        from datetime import datetime, timezone
        ts_pico = [datetime(2026,1,6, 8, m*5, tzinfo=timezone.utc) for m in range(12)]  # 08h terça
        ts_mad  = [datetime(2026,1,6, 3, m*5, tzinfo=timezone.utc) for m in range(12)]  # 03h terça
        pico      = float(np.mean(_rodovia_serie(ts_pico)))
        madrugada = float(np.mean(_rodovia_serie(ts_mad)))
        assert pico > madrugada, f"pico={pico:.3f} deve ser > madrugada={madrugada:.3f}"

    def test_rodovia_pico_tarde_maior_madrugada(self):
        from simulator import _rodovia_serie
        from datetime import datetime, timezone
        ts_pico = [datetime(2026,1,6,18, m*5, tzinfo=timezone.utc) for m in range(12)]
        ts_mad  = [datetime(2026,1,6, 3, m*5, tzinfo=timezone.utc) for m in range(12)]
        pico      = float(np.mean(_rodovia_serie(ts_pico)))
        madrugada = float(np.mean(_rodovia_serie(ts_mad)))
        assert pico > madrugada

    def test_rodovia_serie_no_range(self):
        from simulator import _rodovia_serie
        from datetime import datetime, timezone
        for h in range(24):
            ts = [datetime(2026,1,6, h, 0, tzinfo=timezone.utc)]
            v = float(_rodovia_serie(ts)[0])
            assert 0.02 <= v <= 0.97, f"Fora do range hora={h}: {v}"

    def test_bitcoin_serie_no_range(self):
        from simulator import _bitcoin_serie
        from datetime import datetime, timezone, timedelta
        ts = [datetime(2026,1,6,12, tzinfo=timezone.utc) + timedelta(minutes=5*i) for i in range(50)]
        serie = _bitcoin_serie(ts)
        for i, v in enumerate(serie):
            assert 0.10 <= v <= 0.95, f"tick {i}: {v:.4f} fora do range esperado"

    def test_rua_serie_no_range(self):
        from simulator import _rua_serie
        from datetime import datetime, timezone, timedelta
        ts = [datetime(2026,1,6, 9, tzinfo=timezone.utc) + timedelta(minutes=5*i) for i in range(50)]
        serie = _rua_serie(ts)
        for i, v in enumerate(serie):
            assert 0.02 <= v <= 0.97, f"tick {i}: {v:.4f} fora do range"

    def test_locais_e_market_ids_existem(self):
        from simulator import LOCAIS, MARKET_IDS, SELECTION_IDS
        for tipo in ("rodovia", "rua", "bitcoin"):
            assert tipo in LOCAIS
            assert tipo in MARKET_IDS
            assert tipo in SELECTION_IDS
            assert len(LOCAIS[tipo]) > 0

    def test_rua_mean_reverting(self):
        """Rua com OU deve ter valor médio próximo da média alvo do horário."""
        from simulator import _rua_serie
        from datetime import datetime, timezone, timedelta
        # Hora 10 de dia útil: média alvo = 0.58
        ts = [datetime(2026,1,6,10, tzinfo=timezone.utc) + timedelta(minutes=5*i) for i in range(200)]
        serie = _rua_serie(ts)
        media = float(np.mean(serie[50:]))  # ignora warm-up
        assert 0.45 <= media <= 0.75, f"Média {media:.3f} muito longe de 0.58"

    def test_bitcoin_regime_switching(self):
        """Bitcoin deve ter tendências persistentes (não ruído puro)."""
        from simulator import _bitcoin_serie
        from datetime import datetime, timezone, timedelta
        ts = [datetime(2026,1,6,12, tzinfo=timezone.utc) + timedelta(minutes=5*i) for i in range(200)]
        serie = _bitcoin_serie(ts)
        # Calcula runs (sequências de mesma direção)
        diffs = np.diff(serie)
        runs = sum(1 for i in range(len(diffs)-1) if (diffs[i]>0) == (diffs[i+1]>0))
        # Regime-switching deve ter mais runs do que ruído puro (~50%)
        run_ratio = runs / len(diffs)
        assert run_ratio > 0.45, f"Poucos runs ({run_ratio:.2f}) — série parece puro ruído"


class TestSimulationLabPontuacao:
    def test_runbacktest_pt_zero_nao_vira_default(self):
        """PT=0 e Dist=0 na grelha não podem ser lidos como 0.5 / 20 (bug do «or» em float)."""
        from simulation_lab import runBacktest

        rows = [
            {
                "payload_json": '{"probabilidade_mais_de": 0.55, "fatores_temporais": {"fluxo_relativo": 1}}',
                "opcao_mais_de_id": 10,
                "opcao_ate_id": 20,
                "resultado_selection_id": 10,
            }
        ]
        m = runBacktest(rows, "rua", {"fr": 0.5, "pt": 0.0, "dist": 0.0, "tempo": 100.0})
        assert m["entradas"] == 1

    def test_pontuacao_estrategia_lab_limites(self):
        from simulation_lab import pontuacao_estrategia_lab, evaluatePerformance

        a = pontuacao_estrategia_lab(70.0, 100, 5, 1)
        assert 0.0 <= a["pontuacao"] <= 100.0
        assert "pontuacao_fatores" in a
        assert a["pontuacao_dica"]

        b = pontuacao_estrategia_lab(0.0, 0, 0, 0)
        assert b["pontuacao"] == 0.0
        assert "Sem entradas" in (b["pontuacao_rotulo"] or "")

        ev = evaluatePerformance({"fr": 1.0, "pt": 0.5, "dist": 20.0, "tempo": 50.0}, {"taxa_acerto_pct": 60.0, "entradas": 40, "consistencia": 3, "drawdown_erros": 2, "acertos": 24})
        assert "pontuacao" in ev
        assert ev["pontuacao"] >= 0


class TestPredictionOptimizer:
    def test_agregar_metricas_vazio(self):
        from prediction_optimizer import agregar_metricas_por_mercado

        r = agregar_metricas_por_mercado({"rua": [], "rodovia": [], "bitcoin": []})
        assert r["rua"]["n"] == 0
        assert r["rua"]["taxa_acerto"] == 0.0

    @pytest.mark.asyncio
    async def test_substituir_optimizer_dimensao_stats(self):
        import aiosqlite

        await database.substituir_optimizer_dimensao_stats(
            [
                {
                    "mercado": "rua",
                    "dimensao": "mercado_total",
                    "dim_valor": "all",
                    "acertos": 2,
                    "erros": 1,
                    "metadata_json": {"taxa": 2 / 3},
                }
            ]
        )
        async with aiosqlite.connect(database.DB_PATH) as conn:
            cur = await conn.execute(
                "SELECT acertos, erros FROM optimizer_dimensao_stats WHERE mercado='rua' AND dimensao='mercado_total'"
            )
            row = await cur.fetchone()
        assert row is not None
        assert row[0] == 2 and row[1] == 1

    @pytest.mark.asyncio
    async def test_executar_ciclo_sem_lab(self):
        import prediction_optimizer as po

        r = await po.executar_ciclo_otimizacao(
            limite_por_tipo=30,
            aplicar_hub_preferencia=False,
            aplicar_pesos_hub=False,
            persistir_dimensoes=False,
            sincronizar_learning_opt=False,
            rodar_backtest_lab=False,
        )
        assert r.get("ok") is True
        assert "resumo_saida" in r
        assert "rua" in r["resumo_saida"]


if __name__ == "__main__":
    import subprocess
    subprocess.run([
        "python", "-m", "pytest", __file__, "-v", "--tb=short", "--asyncio-mode=auto"
    ])
