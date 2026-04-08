"""
utils/validators.py — Validação de inputs do Telegram e da API.
"""

import re
from typing import Optional


def validate_api_key(api_key: str) -> tuple[bool, str]:
    """Valida formato da API Key da Previsao.io."""
    if not api_key:
        return False, "API Key não pode ser vazia."
    if not api_key.startswith("pk_"):
        return False, "API Key deve começar com `pk_`."
    if len(api_key) < 10:
        return False, "API Key muito curta."
    if not re.match(r"^pk_[a-zA-Z0-9_\-]+$", api_key):
        return False, "API Key contém caracteres inválidos."
    return True, ""


def validate_secret_key(secret_key: str) -> tuple[bool, str]:
    """Valida formato da Secret Key da Previsao.io."""
    if not secret_key:
        return False, "Secret Key não pode ser vazia."
    if not secret_key.startswith("sk_"):
        return False, "Secret Key deve começar com `sk_`."
    if len(secret_key) < 10:
        return False, "Secret Key muito curta."
    if not re.match(r"^sk_[a-zA-Z0-9_\-]+$", secret_key):
        return False, "Secret Key contém caracteres inválidos."
    return True, ""


def validate_config_value(chave: str, valor_str: str) -> tuple[bool, any, str]:
    """
    Valida e converte valor de configuração.
    Retorna (ok, valor_convertido, mensagem_erro).
    """
    try:
        if chave == "score_minimo":
            v = float(valor_str)
            if not (30 <= v <= 99):
                return False, None, "Score mínimo deve estar entre 30 e 99."
            return True, v, ""

        elif chave == "pct_banca_por_operacao":
            v = float(valor_str.replace(",", "."))
            if not (0.1 <= v <= 100.0):
                return False, None, "Percentual da banca deve estar entre 0,1% e 100%."
            return True, v, ""

        elif chave == "tipos_habilitados":
            tipos = [t.strip().lower() for t in valor_str.split(",")]
            validos = {"rodovia", "rua", "bitcoin"}
            invalidos = set(tipos) - validos
            if invalidos:
                return False, None, f"Tipos inválidos: {invalidos}. Use: rodovia, rua, bitcoin."
            if not tipos:
                return False, None, "Pelo menos um tipo deve estar habilitado."
            return True, tipos, ""

        else:
            return False, None, f"Chave desconhecida: `{chave}`."

    except (ValueError, TypeError) as e:
        return False, None, f"Valor inválido para `{chave}`: {e}"


def validate_price(price_str: str) -> tuple[bool, Optional[float], str]:
    """Valida preço de ordem (0.01–0.99)."""
    try:
        p = float(price_str)
        if not (0.01 <= p <= 0.99):
            return False, None, "Preço deve estar entre 0.01 e 0.99."
        return True, p, ""
    except ValueError:
        return False, None, "Preço inválido."


def validate_amount(amount_str: str) -> tuple[bool, Optional[float], str]:
    """Valida quantidade de shares."""
    try:
        a = float(amount_str)
        if a <= 0:
            return False, None, "Amount deve ser positivo."
        return True, a, ""
    except ValueError:
        return False, None, "Amount inválido."


def sanitize_text(text: str, max_len: int = 200) -> str:
    """Remove caracteres perigosos e trunca texto."""
    if not text:
        return ""
    # Remove markdown injection
    clean = re.sub(r"[`*_\[\]()]", "", text)
    return clean[:max_len]
