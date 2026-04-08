"""
Deteção aproximada de caixas laranja / amarelo em HSV (nem sempre visíveis — o Palpita
mostra sobretudo linhas vermelha/verde no vídeo; o número «CONTAGEM ATUAL» na UI é #FF6D1F).

O cruzamento real usa os segmentos do GET /health Oracore (ver analyzer + CentroidTracker).
"""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np

# Área mínima/máxima (px²) — overlays do Oracore são muitas vezes só traço (caixa vazia);
# dilatar a máscara compensa; áreas pequenas após dilatação ainda são válidas.
_MIN_AREA = max(80, int(os.environ.get("ORACORE_RECT_MIN_AREA", "120")))
_MAX_AREA = 350_000
_MIN_SIDE = max(8, int(os.environ.get("ORACORE_RECT_MIN_SIDE", "10")))


def detect_orange_yellow_overlay_boxes(frame: np.ndarray) -> list[dict[str, Any]]:
    """
    Encontra regiões com cor de overlay laranja ou amarelo e devolve deteções no mesmo
    formato que ``detect_objects`` (YOLO): label person / car, cx, cy, w, h, confidence.
    """
    if frame is None or frame.size == 0:
        return []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Laranja e amarelo (OpenCV H: 0–180). Faixas largas + vermelho-laranja no H≈0.
    s0, v0 = 35, 40
    lo_o = np.array([4, s0, v0], dtype=np.uint8)
    up_o = np.array([22, 255, 255], dtype=np.uint8)
    lo_y = np.array([20, s0, v0], dtype=np.uint8)
    up_y = np.array([45, 255, 255], dtype=np.uint8)
    lo_red = np.array([0, s0, v0], dtype=np.uint8)
    up_red = np.array([4, 255, 255], dtype=np.uint8)

    mask_o = cv2.inRange(hsv, lo_o, up_o)
    mask_o = cv2.bitwise_or(mask_o, cv2.inRange(hsv, lo_red, up_red))
    mask_y = cv2.inRange(hsv, lo_y, up_y)
    mask_y = cv2.bitwise_and(mask_y, cv2.bitwise_not(mask_o))

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    kd = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask_o = cv2.morphologyEx(mask_o, cv2.MORPH_CLOSE, k)
    mask_o = cv2.dilate(mask_o, kd, iterations=2)
    mask_y = cv2.morphologyEx(mask_y, cv2.MORPH_CLOSE, k)
    mask_y = cv2.dilate(mask_y, kd, iterations=2)

    out: list[dict[str, Any]] = []

    def _collect(mask: np.ndarray, kind: str) -> None:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = float(cv2.contourArea(c))
            if area < _MIN_AREA or area > _MAX_AREA:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if bw < _MIN_SIDE or bh < _MIN_SIDE:
                continue
            box = float(bw * bh)
            fill = area / max(1.0, box)
            # Caixas só com bordo (área preenchida baixa) ou compressão H.264
            if fill < 0.025 and box < 2500:
                continue
            if fill < 0.012:
                continue
            cx = int(x + bw // 2)
            cy = int(y + bh // 2)
            lbl = "person" if kind == "orange" else "car"
            out.append(
                {
                    "label": lbl,
                    "cx": cx,
                    "cy": cy,
                    "w": int(bw),
                    "h": int(bh),
                    "confidence": 0.88,
                }
            )

    _collect(mask_o, "orange")
    _collect(mask_y, "yellow")
    return out
