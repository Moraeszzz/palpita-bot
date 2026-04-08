"""
api_client.py — Cliente assíncrono para a API da Previsao.io.
Base URL: https://app.previsao.io/api/v1
Autenticação: Bearer base64(apiKey:apiSecret)
"""

import aiohttp
import asyncio
import logging
from typing import Optional, Any
from security import build_bearer_token

logger = logging.getLogger(__name__)

BASE_URL = "https://app.previsao.io/api/v1"
REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=15)


def _unwrap_api_payload(payload: Any) -> Any:
    """API v1: envelope { success, data?, message? }. Devolve `data` salvo quando success é false."""
    if payload is None or not isinstance(payload, dict):
        return payload
    if payload.get("success") is False:
        return payload
    if "data" in payload:
        return payload["data"]
    return payload


def _normalize_orderbook(data: Any) -> Optional[dict]:
    """
    Formato novo: data.books = { \"selectionId\": { bids, asks } }, preços em string, amount nos níveis.
    Formato legado: { selections: [ { selectionId, bids, asks } ] }
    """
    if not isinstance(data, dict):
        return None
    if data.get("selections"):
        return data
    books = data.get("books")
    if not isinstance(books, dict):
        return data if data.get("selections") else None
    selections = []
    for sid_str in sorted(books.keys(), key=lambda x: int(str(x))):
        book = books[sid_str]
        if not isinstance(book, dict):
            continue
        sid = int(sid_str)
        bids = list(book.get("bids") or [])
        asks = list(book.get("asks") or [])
        for row in bids + asks:
            if isinstance(row, dict) and "amount" in row and "quantity" not in row:
                row["quantity"] = row["amount"]
        selections.append(
            {"selectionId": sid, "name": "", "bids": bids, "asks": asks}
        )
    if not selections:
        return None
    return {"marketId": data.get("marketId"), "selections": selections}


def preco_mid_lado_unico(sel: dict) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """
    (mid, best_bid, best_ask) a partir de uma linha do orderbook.
    Com só bid ou só ask, usa esse preço como mid para ainda gravar histórico em mercados finos.
    """
    bids = sel.get("bids") or []
    asks = sel.get("asks") or []
    bb = float(bids[0]["price"]) if bids else None
    ba = float(asks[0]["price"]) if asks else None
    if bb is None and ba is None:
        return None, None, None
    if bb is not None and ba is not None:
        return (bb + ba) / 2, bb, ba
    if bb is not None:
        return bb, bb, None
    return ba, None, ba


class PrevisaoClient:
    def __init__(self, api_key: str, api_secret: str):
        self.api_key = api_key
        self.api_secret = api_secret
        self._token = build_bearer_token(api_key, api_secret)
        self._session: Optional[aiohttp.ClientSession] = None

    def _headers(self, auth: bool = True) -> dict:
        h = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if auth:
            h["Authorization"] = f"Bearer {self._token}"
        return h

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=REQUEST_TIMEOUT)
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    async def _request(self, method: str, path: str, auth: bool = True, **kwargs) -> Any:
        session = await self._get_session()
        url = f"{BASE_URL}{path}"
        for attempt in range(3):
            try:
                async with session.request(
                    method, url, headers=self._headers(auth), **kwargs
                ) as resp:
                    data = await resp.json(content_type=None)
                    if resp.status in (200, 201):
                        return data
                    logger.warning(f"API {method} {path} → {resp.status}: {data}")
                    return None
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                logger.error(f"API request attempt {attempt+1}/3 falhou: {e}")
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
        return None

    # ── PUBLIC ──────────────────────────────────────────────────

    async def list_markets(
        self,
        page: int = 1,
        limit: int = 20,
        status: str = "OPEN",
        category_id: int = None,
        search: str = None,
    ) -> Optional[dict]:
        params = {"page": page, "limit": limit, "status": status}
        if category_id:
            params["categoryId"] = category_id
        if search:
            params["search"] = search
        raw = await self._request("GET", "/markets", auth=False, params=params)
        inner = _unwrap_api_payload(raw)
        return inner if isinstance(inner, dict) else None

    async def get_market(self, market_id: int) -> Optional[dict]:
        raw = await self._request("GET", f"/markets/{market_id}", auth=False)
        inner = _unwrap_api_payload(raw)
        return inner if isinstance(inner, dict) else None

    async def list_categories(self) -> Optional[list]:
        raw = await self._request("GET", "/categories", auth=False)
        inner = _unwrap_api_payload(raw)
        return inner if isinstance(inner, list) else None

    async def get_orderbook(
        self,
        market_id: int = None,
        selection_id: int = None,
        limit: int = 50,
    ) -> Optional[dict]:
        params = {"limit": limit}
        if market_id:
            params["marketId"] = market_id
        elif selection_id:
            params["selectionId"] = selection_id
        raw = await self._request("GET", "/orderbook", auth=False, params=params)
        inner = _unwrap_api_payload(raw)
        return _normalize_orderbook(inner)

    # ── AUTHENTICATED ────────────────────────────────────────────

    async def get_balance(self) -> Optional[list]:
        raw = await self._request("GET", "/balance")
        inner = _unwrap_api_payload(raw)
        return inner if isinstance(inner, list) else None

    async def list_positions(
        self, market_id: int = None, status: str = "OPEN", per_page: int = 50, page: int = 1
    ) -> Optional[dict]:
        params = {"status": status, "perPage": per_page, "page": page}
        if market_id:
            params["marketId"] = market_id
        raw = await self._request("GET", "/positions", params=params)
        inner = _unwrap_api_payload(raw)
        if isinstance(inner, dict) and "items" in inner:
            return inner
        if isinstance(inner, list):
            return {"items": inner}
        return inner if isinstance(inner, dict) else None

    async def list_trades(
        self, market_id: int = None, selection_id: int = None, limit: int = 50
    ) -> Optional[list]:
        params = {"limit": limit}
        if market_id:
            params["marketId"] = market_id
        if selection_id:
            params["selectionId"] = selection_id
        raw = await self._request("GET", "/trades", params=params)
        inner = _unwrap_api_payload(raw)
        return inner if isinstance(inner, list) else None

    async def list_orders(
        self, market_id: int = None, status: str = "ALL", limit: int = 50
    ) -> Optional[list]:
        params = {"status": status, "limit": limit}
        if market_id:
            params["marketId"] = market_id
        raw = await self._request("GET", "/orders", params=params)
        inner = _unwrap_api_payload(raw)
        return inner if isinstance(inner, list) else None

    async def get_order(self, order_id: int) -> Optional[dict]:
        raw = await self._request("GET", f"/orders/{order_id}")
        inner = _unwrap_api_payload(raw)
        return inner if isinstance(inner, dict) else None

    async def cancel_order(self, order_id: int) -> Optional[dict]:
        raw = await self._request("DELETE", f"/orders/{order_id}")
        inner = _unwrap_api_payload(raw)
        return inner if isinstance(inner, dict) else None

    async def create_limit_order(
        self, selection_id: int, side: str, price: str, amount: str
    ) -> Optional[dict]:
        """Cria ordem LIMIT. side='BUY'|'SELL'. price em [0.01,0.99]. amount=shares."""
        body = {
            "selectionId": selection_id,
            "side": side.upper(),
            "type": "LIMIT",
            "price": price,
            "amount": amount,
        }
        raw = await self._request("POST", "/orders", json=body)
        inner = _unwrap_api_payload(raw)
        return inner if isinstance(inner, dict) else None

    async def create_market_buy(self, selection_id: int, total: str) -> Optional[dict]:
        """Cria ordem MARKET BUY. total=valor total a gastar."""
        body = {
            "selectionId": selection_id,
            "side": "BUY",
            "type": "MARKET",
            "total": total,
        }
        raw = await self._request("POST", "/orders", json=body)
        inner = _unwrap_api_payload(raw)
        return inner if isinstance(inner, dict) else None

    async def create_market_sell(self, selection_id: int, amount: str) -> Optional[dict]:
        """Cria ordem MARKET SELL. amount=quantidade de shares a vender."""
        body = {
            "selectionId": selection_id,
            "side": "SELL",
            "type": "MARKET",
            "amount": amount,
        }
        raw = await self._request("POST", "/orders", json=body)
        inner = _unwrap_api_payload(raw)
        return inner if isinstance(inner, dict) else None

    # ── HELPERS ──────────────────────────────────────────────────

    async def get_best_bid(self, market_id: int) -> Optional[float]:
        """Retorna o melhor preço de compra (bid) do mercado."""
        ob = await self.get_orderbook(market_id=market_id, limit=1)
        if not ob:
            return None
        for sel in ob.get("selections", []):
            bids = sel.get("bids", [])
            if bids:
                return float(bids[0]["price"])
        return None

    async def get_best_ask(self, market_id: int) -> Optional[float]:
        """Retorna o melhor preço de venda (ask) do mercado."""
        ob = await self.get_orderbook(market_id=market_id, limit=1)
        if not ob:
            return None
        for sel in ob.get("selections", []):
            asks = sel.get("asks", [])
            if asks:
                return float(asks[0]["price"])
        return None

    async def get_mid_price(self, market_id: int) -> Optional[float]:
        ob = await self.get_orderbook(market_id=market_id, limit=5)
        if not ob:
            return None
        mids = []
        for sel in ob.get("selections", []):
            bids = sel.get("bids", [])
            asks = sel.get("asks", [])
            if bids and asks:
                mids.append((float(bids[0]["price"]) + float(asks[0]["price"])) / 2)
        return sum(mids) / len(mids) if mids else None

    async def get_brl_balance(self) -> float:
        balances = await self.get_balance()
        if not balances:
            return 0.0
        for b in balances:
            if b.get("currency") == "BRL":
                return float(b.get("amount", 0)) - float(b.get("locked", 0))
        return 0.0
