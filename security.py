"""
security.py — Criptografia de chaves API usando Fernet (AES-128-CBC + HMAC-SHA256).
A chave mestra é derivada do BOT_TOKEN via PBKDF2.
"""

import os
import base64
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes


_fernet_instance: Fernet = None


def _derive_key(secret: str, salt: bytes) -> bytes:
    """Deriva uma chave Fernet de 32 bytes a partir do segredo."""
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=390_000,
    )
    return base64.urlsafe_b64encode(kdf.derive(secret.encode()))


def get_fernet() -> Fernet:
    """Retorna (ou cria) a instância global do Fernet."""
    global _fernet_instance
    if _fernet_instance is None:
        secret = os.environ.get("BOT_TOKEN", "default_insecure_secret_change_me")
        # Salt fixo derivado do secret (não precisa ser aleatório aqui pois é kdf determinístico)
        salt = secret[:16].encode().ljust(16, b"x")
        key = _derive_key(secret, salt)
        _fernet_instance = Fernet(key)
    return _fernet_instance


def encrypt(plaintext: str) -> bytes:
    return get_fernet().encrypt(plaintext.encode())


def decrypt(ciphertext: bytes) -> str:
    return get_fernet().decrypt(ciphertext).decode()


def build_bearer_token(api_key: str, api_secret: str) -> str:
    """Gera o Bearer Token da Previsao.io: base64(apiKey:apiSecret)."""
    raw = f"{api_key}:{api_secret}"
    return base64.b64encode(raw.encode()).decode()
