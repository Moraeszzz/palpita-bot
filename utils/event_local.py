"""
Chave de «local» para histórico e features: isola bancos por trecho (ex.: BR-116 vs BR-101)
em rodovias que mudam a cada rodada, sem misturar séries de locais diferentes.
"""

from __future__ import annotations

import re
from typing import Any

_BR_RE = re.compile(r"br[-\s]?(\d{2,4})", re.IGNORECASE)
_RUA_VIA_RE = re.compile(
    r"(avenida|av\.?|rua|alameda|praça|praca)\s+([a-z0-9][a-z0-9\s\-\.]{2,36})",
    re.IGNORECASE,
)


def _slugify_fragment(s: str, max_len: int = 40) -> str:
    t = re.sub(r"[^a-z0-9]+", "-", s.lower().strip())[:max_len].strip("-")
    return t or "evt"


def chave_local_evento(
    tipo_evento: str,
    market: dict[str, Any],
    slug: str,
    label: str,
) -> str:
    slug_n = (slug or "").strip().lower()
    title = (market.get("title") or "").strip()
    tl = title.lower()
    label_n = (label or "").strip()

    if tipo_evento == "rodovia":
        m = _BR_RE.search(tl)
        if m:
            return f"br{m.group(1).lower()}:{label_n}"
        if any(k in tl for k in ("rodovia", "pedágio", "pedagio", "autoestrada", "estrada")):
            return f"{_slugify_fragment(title, 36)}:{label_n}"
        return f"{slug_n or 'rodovia'}:{label_n}"

    if tipo_evento == "rua":
        m2 = _RUA_VIA_RE.search(tl)
        if m2:
            frag = f"{m2.group(1).lower()}-{_slugify_fragment(m2.group(2), 28)}"
            return f"{frag}:{label_n}"
        if "passagem" in tl or "calçada" in tl or "calcada" in tl:
            return f"{_slugify_fragment(title, 36)}:{label_n}"
        return f"{slug_n or 'rua'}:{label_n}"

    if tipo_evento == "bitcoin":
        return f"{slug_n or 'bitcoin'}:{label_n}"

    return f"{slug_n or 'evt'}:{label_n}"
