"""
Palpita.io - Analisador de Rua em Tempo Real
Captura frames do stream, conta passagens e prevê resultados.

Modo evento (--evento): usa metadata.streamUrl e conta passagens só entre opensAt e closesAt
(sincronizado com a API pública Palpita).
"""

import cv2
import numpy as np
import time
import json
import os
import sys
from datetime import datetime, timezone
from collections import deque
import threading
from typing import Any, Optional

from analyzer_contagem_hub import atualizar_mercado_e_contagem
from analyzer_overlay_rects import detect_orange_yellow_overlay_boxes
from oracore_count import fetch_oracore_health_snapshot
from palpita_api import (
    fetch_market,
    janela_evento_segundos,
    labels_mais_ate_ui,
    limiar_mais_de_ate,
    list_open_markets_page,
    live_page_palpita_url,
    pick_latest_rua_market_id,
    stream_url_from_market,
)

# ─────────────────────────────────────────────
# CONFIGURAÇÕES
# ─────────────────────────────────────────────
STREAM_URL = "https://streaming3.oracore.tech/"
# Player WebRTC Oracore: sem clicar em START o ecrã fica preto (ver mensagem ao abrir o browser).
ROUND_DURATION = 280        # segundos por rodada
CYCLE_SECONDS = 140         # segundos por ciclo
THRESHOLD = 384             # valor de corte desta rodada (atualizar a cada rodada)
LOG_FILE = "historico.json" # arquivo de histórico
FRAME_INTERVAL = 0.5        # captura a cada 0.5s
CONFIDENCE_THRESHOLD = 0.4  # confiança mínima do YOLO

# Fallback sem GET /health Oracore: duas linhas horizontais (% altura)
# Vermelha = pessoas, verde = veículos (ajuste à câmera)
RED_LINE_Y_PCT = 0.55
GREEN_LINE_Y_PCT = 0.45
LINE_TOLERANCE = 15  # pixels de tolerância (faixa em torno da linha)

# Overlay BGR alinhado ao Palpita: pessoas ~laranja, veículos ~amarelo
COLOR_PERSON = (0, 140, 255)
COLOR_VEHICLE = (0, 255, 255)

VEHICLE_LABELS = frozenset({"car", "bus", "truck", "motorcycle", "bicycle"})


def _segments_intersect(
    ax: int, ay: int, bx: int, by: int, cx: int, cy: int, dx: int, dy: int
) -> bool:
    """Intersecção de dois segmentos de recta."""

    def ccw(ox: int, oy: int, px: int, py: int, qx: int, qy: int) -> bool:
        return (qy - oy) * (px - ox) > (py - oy) * (qx - ox)

    return ccw(ax, ay, cx, cy, dx, dy) != ccw(bx, by, cx, cy, dx, dy) and ccw(
        ax, ay, bx, by, cx, cy
    ) != ccw(ax, ay, bx, by, dx, dy)


def bbox_from_detection(d: dict[str, Any]) -> tuple[int, int, int, int]:
    cx = int(d["cx"])
    cy = int(d["cy"])
    w = max(1, int(d["w"]))
    h = max(1, int(d["h"]))
    hw, hh = w // 2, h // 2
    return (cx - hw, cy - hh, cx + hw, cy + hh)


def tripwire_touches_bbox(
    trip: tuple[int, int, int, int],
    bbox: tuple[int, int, int, int],
) -> bool:
    """O segmento da tripwire intersecta ou está contido no retângulo (tocar na linha)."""
    tx1, ty1, tx2, ty2 = trip
    bx1, by1, bx2, by2 = bbox
    xmin, xmax = min(bx1, bx2), max(bx1, bx2)
    ymin, ymax = min(by1, by2), max(by1, by2)
    if _segments_intersect(tx1, ty1, tx2, ty2, xmin, ymin, xmax, ymin):
        return True
    if _segments_intersect(tx1, ty1, tx2, ty2, xmax, ymin, xmax, ymax):
        return True
    if _segments_intersect(tx1, ty1, tx2, ty2, xmax, ymax, xmin, ymax):
        return True
    if _segments_intersect(tx1, ty1, tx2, ty2, xmin, ymax, xmin, ymin):
        return True

    def ins(px: int, py: int) -> bool:
        return xmin <= px <= xmax and ymin <= py <= ymax

    return ins(tx1, ty1) and ins(tx2, ty2)


def horizontal_band_touches_bbox(
    bbox: tuple[int, int, int, int], y_line: int, tol: int
) -> bool:
    """Fallback sem tripwire diagonal: faixa horizontal [y_line ± tol] intersecta o bbox."""
    _, by1, _, by2 = bbox
    ymin, ymax = min(by1, by2), max(by1, by2)
    return ymin <= y_line + tol and ymax >= y_line - tol


def bbox_touches_line_for_label(
    label: str,
    bbox: tuple[int, int, int, int],
    trip_people: Optional[tuple[int, int, int, int]],
    trip_cars: Optional[tuple[int, int, int, int]],
    line_y_person: int,
    line_y_vehicle: int,
) -> bool:
    """Pessoa: trip_people ou faixa em line_y_person; veículo: trip_cars ou line_y_vehicle."""
    if label == "person":
        if trip_people is not None:
            return tripwire_touches_bbox(trip_people, bbox)
        return horizontal_band_touches_bbox(bbox, line_y_person, LINE_TOLERANCE)
    if label in VEHICLE_LABELS:
        if trip_cars is not None:
            return tripwire_touches_bbox(trip_cars, bbox)
        return horizontal_band_touches_bbox(bbox, line_y_vehicle, LINE_TOLERANCE)
    return False


def detection_bbox_touches_line(
    d: dict[str, Any],
    trip_people: Optional[tuple[int, int, int, int]],
    trip_cars: Optional[tuple[int, int, int, int]],
    line_y_person: int,
    line_y_vehicle: int,
) -> bool:
    return bbox_touches_line_for_label(
        str(d.get("label", "")),
        bbox_from_detection(d),
        trip_people,
        trip_cars,
        line_y_person,
        line_y_vehicle,
    )


def scale_oracore_tripwire(
    seg: tuple[int, int, int, int],
    ref_w: int,
    ref_h: int,
    fw: int,
    fh: int,
) -> Optional[tuple[int, int, int, int]]:
    if ref_w <= 0 or ref_h <= 0:
        return None
    x1, y1, x2, y2 = seg
    sx = fw / float(ref_w)
    sy = fh / float(ref_h)
    return (
        int(round(x1 * sx)),
        int(round(y1 * sy)),
        int(round(x2 * sx)),
        int(round(y2 * sy)),
    )


# ─────────────────────────────────────────────
# CARREGA YOLO
# ─────────────────────────────────────────────
def load_yolo():
    """Carrega YOLOv4-tiny (leve, roda bem em CPU)"""
    weights = "yolov4-tiny.weights"
    config  = "yolov4-tiny.cfg"

    if not os.path.exists(weights) or not os.path.exists(config):
        print("[!] Arquivos YOLO não encontrados.")
        print("    Rodando em modo SIMULAÇÃO (sem câmera real).")
        return None, None, None

    net = cv2.dnn.readNet(weights, config)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    with open("coco.names", "r") as f:
        classes = [line.strip() for line in f.readlines()]

    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    print("[✓] YOLO carregado com sucesso!")
    return net, classes, output_layers


# ─────────────────────────────────────────────
# DETECÇÃO DE OBJETOS
# ─────────────────────────────────────────────
def detect_objects(frame, net, classes, output_layers):
    """Detecta pessoas e carros no frame"""
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(output_layers)

    detections = []
    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            label = classes[class_id]

            if confidence > CONFIDENCE_THRESHOLD and label in (
                "person", "car", "bus", "truck", "motorcycle", "bicycle"
            ):
                cx = int(detection[0] * width)
                cy = int(detection[1] * height)
                w  = int(detection[2] * width)
                h  = int(detection[3] * height)
                detections.append({
                    "label": label,
                    "cx": cx, "cy": cy,
                    "w": w, "h": h,
                    "confidence": float(confidence)
                })
    return detections


# ─────────────────────────────────────────────
# TRACKER SIMPLES (centroid tracker)
# ─────────────────────────────────────────────
class CentroidTracker:
    def __init__(self, max_disappeared=10):
        self.next_id = 0
        self.objects = {}           # id -> centroid
        self.disappeared = {}       # id -> frames desaparecido
        self.crossed_person = set()  # ids já contados como pessoa
        self.crossed_vehicle = set()  # ids já contados como veículo
        self.max_disappeared = max_disappeared
        self.count_person = 0
        self.count_vehicle = 0

    def _try_count_touch(
        self,
        obj_id: int,
        label: str,
        bbox: tuple[int, int, int, int],
        trip_people: Optional[tuple[int, int, int, int]],
        trip_cars: Optional[tuple[int, int, int, int]],
        line_y_person: int,
        line_y_vehicle: int,
    ) -> None:
        """Conta uma vez por id quando o retângulo da deteção toca a linha certa (vermelha/verde)."""
        if label == "person" and obj_id not in self.crossed_person:
            if bbox_touches_line_for_label(
                label, bbox, trip_people, trip_cars, line_y_person, line_y_vehicle
            ):
                self.crossed_person.add(obj_id)
                self.count_person += 1
        elif label in VEHICLE_LABELS and obj_id not in self.crossed_vehicle:
            if bbox_touches_line_for_label(
                label, bbox, trip_people, trip_cars, line_y_person, line_y_vehicle
            ):
                self.crossed_vehicle.add(obj_id)
                self.count_vehicle += 1

    def update(
        self,
        detections,
        frame_height: int,
        trip_people: Optional[tuple[int, int, int, int]] = None,
        trip_cars: Optional[tuple[int, int, int, int]] = None,
    ):
        """
        trip_people / trip_cars: segmentos (x1,y1,x2,y2) em pixels do frame atual,
        vindos do GET /health Oracore (linha «vermelha» pessoas, «verde» veículos — regras Palpita).
        Contagem quando o bbox da deteção toca o segmento (não só o movimento do centroide).
        Se None, usa RED_LINE_Y_PCT / GREEN_LINE_Y_PCT (linhas horizontais de fallback).
        """
        line_y_person = int(frame_height * RED_LINE_Y_PCT)
        line_y_vehicle = int(frame_height * GREEN_LINE_Y_PCT)

        if not detections:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    del self.objects[obj_id]
                    del self.disappeared[obj_id]
            return

        input_centroids = [(d["cx"], d["cy"], d["label"]) for d in detections]

        if not self.objects:
            for det in detections:
                cx, cy = det["cx"], det["cy"]
                label = det["label"]
                bbox = bbox_from_detection(det)
                oid = self.next_id
                self.objects[oid] = (cx, cy, label)
                self.disappeared[oid] = 0
                self._try_count_touch(
                    oid, label, bbox, trip_people, trip_cars, line_y_person, line_y_vehicle
                )
                self.next_id += 1
        else:
            obj_ids = list(self.objects.keys())
            obj_centroids = [(v[0], v[1]) for v in self.objects.values()]

            D = np.zeros((len(obj_centroids), len(input_centroids)))
            for i, (ox, oy) in enumerate(obj_centroids):
                for j, (nx, ny, _) in enumerate(input_centroids):
                    D[i][j] = np.sqrt((ox - nx)**2 + (oy - ny)**2)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()
            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row][col] > 80:
                    continue

                obj_id = obj_ids[row]
                nx, ny, label = input_centroids[col]
                det = detections[col]
                bbox = bbox_from_detection(det)

                self._try_count_touch(
                    obj_id, label, bbox, trip_people, trip_cars, line_y_person, line_y_vehicle
                )

                self.objects[obj_id] = (nx, ny, label)
                self.disappeared[obj_id] = 0
                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(len(obj_centroids))) - used_rows
            for row in unused_rows:
                obj_id = obj_ids[row]
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    del self.objects[obj_id]
                    del self.disappeared[obj_id]

            unused_cols = set(range(len(input_centroids))) - used_cols
            for col in unused_cols:
                cx, cy, label = input_centroids[col]
                det = detections[col]
                bbox = bbox_from_detection(det)
                oid = self.next_id
                self.objects[oid] = (cx, cy, label)
                self.disappeared[oid] = 0
                self._try_count_touch(
                    oid, label, bbox, trip_people, trip_cars, line_y_person, line_y_vehicle
                )
                self.next_id += 1

    @property
    def total(self):
        return self.count_person + self.count_vehicle


# ─────────────────────────────────────────────
# PREDITOR
# ─────────────────────────────────────────────
class Predictor:
    def __init__(self):
        self.history = self._load_history()
        self.counts_over_time = []  # (timestamp, count)

    def _load_history(self):
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE) as f:
                return json.load(f)
        return []

    def save_history(self, result):
        self.history.append(result)
        with open(LOG_FILE, "w") as f:
            json.dump(self.history, f, indent=2)

    def record(self, elapsed_sec, current_count):
        self.counts_over_time.append((elapsed_sec, current_count))

    def predict(self, elapsed_sec, current_count, threshold, duration_sec: Optional[float] = None):
        """
        Predição baseada em:
        1. Projeção linear do ritmo atual
        2. Média histórica de rodadas anteriores
        """
        dur = float(duration_sec if duration_sec is not None else ROUND_DURATION)
        if dur < 1:
            dur = float(ROUND_DURATION)
        predictions = {}

        # ── Projeção linear ──
        if elapsed_sec > 5 and current_count > 0:
            rate_per_sec = current_count / elapsed_sec
            projected_final = rate_per_sec * dur
            predictions["linear"] = {
                "valor_projetado": round(projected_final, 1),
                "confiança": min(90, int(elapsed_sec / dur * 100)),
                "resultado": "MAIS_DE" if projected_final > threshold else "ATE",
            }

        # ── Histórico ──
        if len(self.history) >= 3:
            finals = [r["total"] for r in self.history[-10:]]
            media = np.mean(finals)
            std   = np.std(finals)
            prob_above = sum(1 for v in finals if v > threshold) / len(finals)

            predictions["historico"] = {
                "media_historica": round(media, 1),
                "desvio_padrao": round(std, 1),
                "prob_mais_de": round(prob_above * 100, 1),
                "prob_ate": round((1 - prob_above) * 100, 1),
                "resultado": "MAIS_DE" if prob_above > 0.5 else "ATE",
            }

        # ── Combinado ──
        if "linear" in predictions and "historico" in predictions:
            lin_score = 1 if predictions["linear"]["resultado"] == "MAIS_DE" else 0
            hist_score = predictions["historico"]["prob_mais_de"] / 100
            combined = (lin_score * 0.7) + (hist_score * 0.3)
            predictions["combinado"] = {
                "prob_mais_de": round(combined * 100, 1),
                "prob_ate": round((1 - combined) * 100, 1),
                "resultado": "MAIS_DE" if combined > 0.5 else "ATE",
                "confiança": "ALTA" if abs(combined - 0.5) > 0.2 else "BAIXA",
            }

        return predictions

    def reset(self):
        self.counts_over_time = []


# ─────────────────────────────────────────────
# MODO SIMULAÇÃO (sem stream/YOLO)
# ─────────────────────────────────────────────
def simulate_round(predictor, threshold):
    """Simula uma rodada com dados aleatórios próximos ao real"""
    print("\n" + "="*55)
    print(f"  🎯 SIMULAÇÃO DE RODADA | Threshold: {threshold}")
    print("="*55)

    tracker = CentroidTracker()
    start   = time.time()
    final_count = 0

    # Simula taxa de ~1.37 passagens/seg (346 em 280s)
    base_rate = np.random.normal(1.4, 0.3)

    for tick in range(0, ROUND_DURATION, 2):
        elapsed = tick
        delta = int(np.random.poisson(base_rate * 2))
        final_count += delta

        if tick % 20 == 0:
            preds = predictor.predict(elapsed, final_count, threshold)
            _print_status(elapsed, final_count, threshold, preds)

        predictor.record(elapsed, final_count)
        time.sleep(0.05)  # acelera simulação

    result = {
        "timestamp": datetime.now().isoformat(),
        "threshold": threshold,
        "total": final_count,
        "winner": "MAIS_DE" if final_count > threshold else "ATE",
        "duracao": ROUND_DURATION,
    }
    predictor.save_history(result)
    print(f"\n  ✅ RESULTADO FINAL: {final_count} passagens → {result['winner']}_{threshold}")
    predictor.reset()
    return result


def _print_status(
    elapsed,
    count,
    threshold,
    preds,
    duration_sec: float = ROUND_DURATION,
    *,
    contagem_desconhecida: bool = False,
):
    dur = max(1.0, float(duration_sec))
    pct = min(100.0, elapsed / dur * 100)
    bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
    remaining = max(0.0, dur - elapsed)

    print(f"\n  ⏱  {elapsed:>3}s/{int(dur)}s [{bar}] {pct:.0f}%")
    ch = "— (a aguardar API/scrape)" if contagem_desconhecida else str(count)
    print(f"  📊 Contagem atual: {ch} | Threshold: {threshold}")
    print(f"  ⏳ Restam: {remaining}s")

    if "combinado" in preds:
        c = preds["combinado"]
        arrow = "↑" if c["resultado"] == "MAIS_DE" else "↓"
        print(f"  🤖 Previsão: {arrow} MAIS_DE={c['prob_mais_de']}%  ATE={c['prob_ate']}%  [{c['confiança']}]")
    elif "linear" in preds:
        l = preds["linear"]
        print(f"  📈 Projeção linear: {l['valor_projetado']} → {l['resultado']}_{threshold}")

    if "historico" in preds:
        h = preds["historico"]
        print(f"  📚 Histórico (últimas rodadas): média={h['media_historica']} ± {h['desvio_padrao']}")


# ─────────────────────────────────────────────
# MODO CÂMERA REAL
# ─────────────────────────────────────────────
def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _try_open_cv_stream(url: str) -> tuple[Optional[Any], Optional[str]]:
    """
    Tenta abrir URL com OpenCV. O stream Palpita (oracore WebRTC) normalmente **falha** —
    não é RTSP/HLS direto para o OpenCV.
    """
    if not (url or "").strip():
        return None, None
    raw = url.strip()
    variants = [raw]
    if not raw.endswith("/"):
        variants.append(raw + "/")
    else:
        variants.append(raw.rstrip("/"))
    seen: set[str] = set()
    ordered = []
    for u in variants:
        if u not in seen:
            seen.add(u)
            ordered.append(u)
    for u in ordered:
        for cap_id in (
            getattr(cv2, "CAP_FFMPEG", 1900),
            cv2.CAP_ANY,
        ):
            try:
                cap = cv2.VideoCapture(u, cap_id)
            except Exception:
                continue
            if cap.isOpened():
                return cap, u
            cap.release()
    return None, None


def run_live(
    stream_url: str,
    threshold: int,
    net,
    classes,
    output_layers,
    *,
    market: Optional[dict[str, Any]] = None,
    legacy_timer: bool = False,
    contagem_modo: str = "yolo",
    poll_sec: float = 4.0,
):
    """
    Processa stream.

    `contagem_modo`:
    - ``hub`` — mesma «Contagem atual» que o hub (API + scrape /live), sem YOLO.
    - ``yolo`` — deteção local (YOLO) na ROI.
    - ``retangulos`` — caixas laranja/amarelo (HSV aprox.) + tripwires do GET /health Oracore
      (linha vermelha pessoas, verde veículos, como nas regras Palpita); HLS se WebRTC falhar.

    Com `market` (API Palpita) e `legacy_timer=False`: vídeo em metadata.streamUrl;
    contagem e projeção usam a janela opensAt → closesAt.

    Com `legacy_timer=True` ou sem `market`: mantém o timer local de ROUND_DURATION a partir do início.
    """
    use_event = market is not None and not legacy_timer
    opens_dt = closes_dt = None
    nominal_dur = float(ROUND_DURATION)
    use_hub = contagem_modo == "hub"
    use_rect = contagem_modo == "retangulos"
    market_live: Optional[dict[str, Any]] = market
    last_poll = 0.0
    contagem_hub: Optional[int] = None
    contagem_fonte = "retangulos" if use_rect else "—"
    lbl_mais, lbl_ate = "—", "—"

    if market is not None:
        stream_url = stream_url_from_market(market, stream_url)
        api_th = limiar_mais_de_ate(market)
        if api_th is not None:
            threshold = int(api_th)
        lbl_mais, lbl_ate = labels_mais_ate_ui(market)

    if use_event:
        opens_dt, closes_dt, nominal_dur = janela_evento_segundos(market)
        if not opens_dt or not closes_dt:
            print("[!] Mercado sem opensAt/closesAt — a usar timer local (280s).")
            use_event = False
            opens_dt = closes_dt = None
        else:
            mid = market.get("id")
            print(f"\n[📅] Evento Rua #{mid} (em curso)")
            print(f"    Abre:    {opens_dt}")
            print(f"    Fecha:   {closes_dt}")
            print(f"    Janela:  ~{nominal_dur:.0f}s | Threshold: {threshold}")
            print(f"    Stream:  {stream_url}")
            print(f"    Opções:  {lbl_mais}  |  {lbl_ate}")
    elif market is not None:
        print(f"\n[📅] Mercado #{market.get('id')} (timer local) | Stream: {stream_url} | Threshold: {threshold}")

    if use_hub:
        print(
            f"\n[📊] Contagem = mesmo pipeline do hub (API + página /live se preciso). "
            f"Atualização a cada {poll_sec:.0f}s."
        )
    elif use_rect:
        print(
            "\n[📊] Contagem local = HSV laranja/amarelo + tripwires Oracore (vermelha=pessoas, verde=carros), "
            "como nas regras Palpita; o número grande na UI usa cor #FF6D1F."
        )
    oracore_snap: Optional[dict[str, Any]] = None
    if contagem_modo in ("yolo", "retangulos"):
        oracore_snap = fetch_oracore_health_snapshot(market)
        if oracore_snap and (oracore_snap.get("line_people") or oracore_snap.get("line_cars")):
            print("[i] Tripwires do Oracore (/health): vermelha = pessoas | verde = veículos.")

    cap: Optional[Any] = None
    video_mode = "capture"
    live_url = ""
    if market is not None:
        try:
            live_url = live_page_palpita_url(int(market["id"]), str(market.get("slug") or ""))
        except (TypeError, ValueError):
            live_url = ""

    print(f"\n[📡] A tentar abrir: {stream_url}")
    cap, used_stream_url = _try_open_cv_stream(stream_url)
    if (cap is None or not cap.isOpened()) and use_rect and oracore_snap and oracore_snap.get("hls_url"):
        hls_url = oracore_snap["hls_url"]
        print(f"\n[📡] WebRTC não abriu no OpenCV — a tentar HLS Oracore (para retângulos): {hls_url}")
        cap, used_stream_url = _try_open_cv_stream(hls_url)
        if cap is not None and cap.isOpened():
            stream_url = hls_url
    if cap is not None and cap.isOpened():
        print(f"[✓] OpenCV ligou a: {used_stream_url}")
    elif market is not None and (use_hub or use_event):
        print(
            "[i] Este URL não é um fluxo de vídeo direto (a Palpita usa WebRTC no browser, não RTSP/HLS para o OpenCV)."
        )
        if live_url:
            print(f"    Abre a transmissão aqui: {live_url}")
            if os.environ.get("PALPITA_ANALYZER_NO_BROWSER", "").strip().lower() not in ("1", "true", "yes"):
                try:
                    import webbrowser

                    webbrowser.open(live_url)
                    print("    (Abrindo no browser…)")
                except Exception:
                    pass
        print(
            "    No player Oracore (streaming3.oracore.tech) clique em «Start» "
            "— sem isso o vídeo fica só num ecrã preto."
        )
        print("[i] Modo sem vídeo: janela escura com HUD; a contagem hub continua a funcionar.")
        if contagem_modo == "yolo":
            print(
                "[!] Com YOLO não há frames reais — a detecção local fica vazia; prefira contagem hub (omite --contagem-yolo)."
            )
        elif contagem_modo == "retangulos":
            print(
                "[!] Sem frames — não há retângulos para contar. Defina ORACORE_HLS_URL ou use vídeo gravado."
            )
        video_mode = "blank"
        cap = None
    else:
        print("[✗] Falha ao conectar. Sem mercado Palpita não há fallback.")
        print("    Dica: o stream oficial não abre no OpenCV; usa: python analyzer.py --modo live --evento")
        return

    tracker = CentroidTracker()
    predictor = Predictor()
    wall_start = time.time()
    last_tick = time.time()
    finalized = False
    pre_logged = False

    if use_event:
        print("[▶] Vídeo ao vivo; contador só conta entre abertura e fechamento oficiais.\n")
    else:
        print("[▶] Modo timer local (280s por ciclo). Use --evento para sincronizar com a API.\n")

    while True:
        if video_mode == "blank":
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        else:
            assert cap is not None
            ret, frame = cap.read()
            if not ret:
                print("[!] Frame perdido, a reconectar…")
                cap.release()
                cap, used_url = _try_open_cv_stream(stream_url)
                if cap is None or not cap.isOpened():
                    if market is not None and (use_hub or use_event):
                        print("[i] A usar modo sem vídeo (HUD + contagem).")
                        video_mode = "blank"
                        cap = None
                        continue
                    break
                continue

        now = _now_utc()
        counting = False
        elapsed = 0.0
        remaining = float(ROUND_DURATION)
        phase = "live"

        if use_event and opens_dt and closes_dt:
            if now < opens_dt:
                phase = "pre"
                counting = False
                elapsed = 0.0
                remaining = max(0.0, (opens_dt - now).total_seconds())
                if not pre_logged:
                    print(f"[⏳] Aguardando abertura (~{int(remaining)}s) — vídeo ativo; contagem pausada.")
                    pre_logged = True
            elif now > closes_dt:
                phase = "post"
                counting = False
                elapsed = max(0.0, (closes_dt - opens_dt).total_seconds())
                remaining = 0.0
                if not finalized:
                    ft = int(contagem_hub) if use_hub and contagem_hub is not None else tracker.total
                    result = {
                        "timestamp": datetime.now().isoformat(),
                        "threshold": threshold,
                        "total": ft,
                        "winner": "MAIS_DE" if ft > threshold else "ATE",
                        "market_id": market.get("id") if market else None,
                        "duracao_seg": nominal_dur,
                        "contagem_fonte": contagem_fonte
                        if use_hub
                        else ("retangulos" if use_rect else "yolo"),
                    }
                    predictor.save_history(result)
                    print(
                        f"\n[✅] Fechamento oficial. Total: {ft} → {result['winner']}_{threshold}"
                    )
                    finalized = True
            else:
                pre_logged = False
                phase = "live"
                counting = True
                elapsed = max(0.0, (now - opens_dt).total_seconds())
                remaining = max(0.0, (closes_dt - now).total_seconds())
        else:
            # Legacy: relógio a partir do primeiro frame
            elapsed = time.time() - wall_start
            remaining = max(0.0, float(ROUND_DURATION) - elapsed)
            counting = True
            if elapsed >= ROUND_DURATION:
                ft = int(contagem_hub) if use_hub and contagem_hub is not None else tracker.total
                result = {
                    "timestamp": datetime.now().isoformat(),
                    "threshold": threshold,
                    "total": ft,
                    "winner": "MAIS_DE" if ft > threshold else "ATE",
                    "duracao_seg": ROUND_DURATION,
                    "contagem_fonte": contagem_fonte
                    if use_hub
                    else ("retangulos" if use_rect else "yolo"),
                }
                predictor.save_history(result)
                print(f"\n[✅] Rodada (timer local) encerrada! Total: {ft} → {result['winner']}_{threshold}")
                tracker = CentroidTracker()
                predictor.reset()
                wall_start = time.time()
                last_tick = time.time()
                finalized = False
                continue

        # Hub: atualizar mesmo antes do evento abrir (fase «pre»), senão contagem fica 0/— errado.
        if use_hub and market_live and (time.time() - last_poll >= max(2.0, poll_sec)):
            mid_poll = int(market_live["id"])
            m2, n, src = atualizar_mercado_e_contagem(mid_poll)
            if m2 is not None:
                market_live = m2
                lbl_mais, lbl_ate = labels_mais_ate_ui(m2)
            contagem_hub = n
            contagem_fonte = src
            last_poll = time.time()

        cur_total = (
            int(contagem_hub)
            if use_hub and contagem_hub is not None
            else tracker.total
        )
        # Preditor linear precisa de int; sem dado hub ainda, não confundir com zero real.
        cur_for_predict = int(contagem_hub) if use_hub and contagem_hub is not None else tracker.total

        trip_p = trip_c = None
        if oracore_snap and not use_hub:
            fh, fw = int(frame.shape[0]), int(frame.shape[1])
            rw = int(oracore_snap.get("ref_w") or 0)
            rh = int(oracore_snap.get("ref_h") or 0)
            lp = oracore_snap.get("line_people")
            lc = oracore_snap.get("line_cars")
            if lp and rw > 0 and rh > 0:
                trip_p = scale_oracore_tripwire(lp, rw, rh, fw, fh)
            if lc and rw > 0 and rh > 0:
                trip_c = scale_oracore_tripwire(lc, rw, rh, fw, fh)

        if counting:
            if use_hub:
                detections = []
            elif use_rect:
                detections = detect_orange_yellow_overlay_boxes(frame)
                tracker.update(detections, frame.shape[0], trip_people=trip_p, trip_cars=trip_c)
            else:
                if net is None:
                    detections = []
                else:
                    detections = detect_objects(frame, net, classes, output_layers)
                    tracker.update(detections, frame.shape[0], trip_people=trip_p, trip_cars=trip_c)
        else:
            detections = []

        if counting and (time.time() - last_tick >= 10):
            dur_pred = nominal_dur if use_event else float(ROUND_DURATION)
            preds = predictor.predict(elapsed, cur_for_predict, threshold, duration_sec=dur_pred)
            _print_status(
                int(elapsed),
                cur_total,
                threshold,
                preds,
                duration_sec=dur_pred,
                contagem_desconhecida=bool(use_hub and contagem_hub is None),
            )
            predictor.record(int(elapsed), cur_for_predict)
            last_tick = time.time()

        _draw_frame(
            frame,
            tracker,
            detections,
            elapsed,
            threshold,
            remaining=remaining,
            duration_sec=nominal_dur if use_event else float(ROUND_DURATION),
            phase=phase,
            counting=counting,
            use_hub=use_hub,
            contagem_hub=contagem_hub,
            contagem_fonte=contagem_fonte,
            label_mais=lbl_mais,
            label_ate=lbl_ate,
            market_id=market_live.get("id") if market_live else None,
            video_blank=(video_mode == "blank"),
            contagem_modo=contagem_modo,
            trip_draw_people=trip_p,
            trip_draw_cars=trip_c,
        )
        cv2.imshow("Palpita.io - Analisador (Rua)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


def _draw_frame(
    frame,
    tracker,
    detections,
    elapsed,
    threshold,
    *,
    remaining: float,
    duration_sec: float,
    phase: str = "live",
    counting: bool = True,
    use_hub: bool = False,
    contagem_hub: Optional[int] = None,
    contagem_fonte: str = "",
    label_mais: str = "—",
    label_ate: str = "—",
    market_id: Optional[Any] = None,
    video_blank: bool = False,
    contagem_modo: str = "yolo",
    trip_draw_people: Optional[tuple[int, int, int, int]] = None,
    trip_draw_cars: Optional[tuple[int, int, int, int]] = None,
):
    h, w = frame.shape[:2]
    red_y = int(h * RED_LINE_Y_PCT)
    green_y = int(h * GREEN_LINE_Y_PCT)

    if not use_hub:
        if trip_draw_people is not None:
            x1, y1, x2, y2 = trip_draw_people
            cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        if trip_draw_cars is not None:
            x1, y1, x2, y2 = trip_draw_cars
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if trip_draw_people is None and trip_draw_cars is None:
            cv2.line(frame, (0, red_y), (w, red_y), (0, 0, 255), 2)
            cv2.line(frame, (0, green_y), (w, green_y), (0, 255, 0), 2)

    for d in detections:
        if not detection_bbox_touches_line(
            d, trip_draw_people, trip_draw_cars, red_y, green_y
        ):
            continue
        x1 = d["cx"] - d["w"] // 2
        y1 = d["cy"] - d["h"] // 2
        x2 = d["cx"] + d["w"] // 2
        y2 = d["cy"] + d["h"] // 2
        color = COLOR_PERSON if d["label"] == "person" else COLOR_VEHICLE
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            d["label"],
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
        )

    status_color = (180, 220, 255)
    if phase == "pre":
        msg = "AGUARDANDO ABERTURA — contagem pausada"
        status_color = (80, 180, 255)
    elif phase == "post":
        msg = "EVENTO ENCERRADO — contagem final"
        status_color = (80, 255, 180)
    elif counting:
        if use_hub:
            msg = "AO VIVO — contagem ativa (Palpita)"
        elif contagem_modo == "retangulos":
            msg = "AO VIVO — HSV + tripwires (vermelha/verde)"
        else:
            msg = "AO VIVO — YOLO"
    else:
        msg = ""

    y = 26
    if msg:
        cv2.putText(frame, msg, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)
        y += 26

    if market_id is not None:
        cv2.putText(
            frame,
            f"#{market_id} (em curso)",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 220, 160),
            2,
        )
        y += 24

    if use_hub:
        cv2.putText(
            frame,
            f"{label_mais}  |  {label_ate}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
        )
        y += 26
        ch = "—" if contagem_hub is None else str(int(contagem_hub))
        src = contagem_fonte if contagem_fonte else "—"
        cv2.putText(
            frame,
            f"CONTAGEM ATUAL: {ch}  ({src})",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 220, 255),
            2,
        )
        y += 28
        cv2.putText(
            frame,
            f"Limiar (vencedor): {threshold}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
        )
        y += 24
    else:
        modo_lbl = "retângulos" if contagem_modo == "retangulos" else "YOLO"
        cv2.putText(
            frame,
            f"Total ({modo_lbl}): {tracker.total} | Limiar: {threshold}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
        )
        y += 28
        cv2.putText(
            frame,
            f"Pessoas (laranja): {tracker.count_person} | Veículos (amarelo): {tracker.count_vehicle}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
        )
        y += 24

    cv2.putText(
        frame,
        f"t evento: {int(elapsed)}s / {int(max(1.0, duration_sec))}s   |   restam: {int(remaining)}s",
        (10, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 120),
        1,
    )
    if video_blank:
        y += 22
        cv2.putText(
            frame,
            "WebRTC no browser (Palpita) — no Oracore clique Start ou fica preto",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (100, 200, 255),
            1,
        )


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Palpita.io - Analisador de Rua (vídeo + contagem alinhada ao evento)"
    )
    parser.add_argument("--modo", default="simulacao", choices=["simulacao", "live"])
    parser.add_argument("--threshold", type=int, default=THRESHOLD, help="Limiar «Mais de N» (se --evento, a API pode substituir)")
    parser.add_argument("--rodadas", type=int, default=5, help="Rodadas para simular")
    parser.add_argument("--stream", default=STREAM_URL, help="URL base do stream (fallback se não houver metadata.streamUrl)")
    parser.add_argument(
        "--evento",
        action="store_true",
        help="Sincroniza com API Palpita: vídeo em metadata.streamUrl; contagem só entre opensAt e closesAt",
    )
    parser.add_argument(
        "--market-id",
        type=int,
        default=None,
        help="ID do mercado Rua (GET /markets/{id}). Ignorado sem --evento.",
    )
    parser.add_argument(
        "--auto-rua",
        action="store_true",
        help="(Redundante) Com --evento sem --market-id o mercado Rua OPEN atual já é escolhido automaticamente",
    )
    parser.add_argument(
        "--contagem-yolo",
        action="store_true",
        help="Contar com YOLO no vídeo; por omissão com --evento usa a mesma «Contagem atual» que o hub (API + /live)",
    )
    parser.add_argument(
        "--contagem-retangulos",
        action="store_true",
        help="Contar retângulos laranja/amarelo (overlay Oracore) no vídeo; tenta HLS se WebRTC não abrir",
    )
    parser.add_argument(
        "--poll-sec",
        type=float,
        default=4.0,
        help="Intervalo em segundos para atualizar a contagem hub (GET /markets + scrape se preciso)",
    )
    parser.add_argument(
        "--legacy-timer",
        action="store_true",
        help="Com --evento: ignora horários da API e usa timer local de 280s",
    )
    args = parser.parse_args()

    predictor = Predictor()

    if args.modo == "simulacao":
        print("🚀 Modo SIMULAÇÃO ativado")
        print(f"   Rodando {args.rodadas} rodada(s) com threshold={args.threshold}\n")
        for i in range(args.rodadas):
            print(f"\n[Rodada {i+1}/{args.rodadas}]")
            simulate_round(predictor, args.threshold)

        # Resumo final
        if predictor.history:
            print("\n" + "="*55)
            print("  📊 RESUMO DO HISTÓRICO")
            print("="*55)
            totals = [r["total"] for r in predictor.history]
            winners = [r["winner"] for r in predictor.history]
            print(f"  Rodadas: {len(totals)}")
            print(f"  Média de passagens: {np.mean(totals):.1f}")
            print(f"  Mín/Máx: {min(totals)} / {max(totals)}")
            mais = winners.count("MAIS_DE")
            ate  = winners.count("ATE")
            print(f"  MAIS_DE venceu: {mais}x ({mais/len(winners)*100:.0f}%)")
            print(f"  ATE venceu:     {ate}x ({ate/len(winners)*100:.0f}%)")

    else:
        if args.contagem_retangulos and args.contagem_yolo:
            print("[✗] Use só um de --contagem-retangulos ou --contagem-yolo.", file=sys.stderr)
            sys.exit(1)
        if args.contagem_retangulos:
            contagem_modo = "retangulos"
        elif args.contagem_yolo:
            contagem_modo = "yolo"
        elif args.evento:
            contagem_modo = "hub"
        else:
            contagem_modo = "yolo"
        need_yolo = contagem_modo == "yolo"

        net = classes = output_layers = None
        if need_yolo:
            net, classes, output_layers = load_yolo()
            if net is None:
                print("[!] Sem YOLO. Instale os pesos ou: python analyzer.py --modo live --evento")
                sys.exit(1)

        market_json: Optional[dict[str, Any]] = None
        if args.evento:
            if args.market_id is not None:
                market_json = fetch_market(args.market_id)
                if not market_json:
                    print(f"[✗] Não foi possível obter o mercado #{args.market_id}.", file=sys.stderr)
                    sys.exit(1)
                print(f"[i] Mercado Rua #{args.market_id} (pedido explicitamente)")
            else:
                items = list_open_markets_page()
                mid = pick_latest_rua_market_id(items)
                if not mid:
                    print("[✗] Nenhum mercado Rua OPEN na API.", file=sys.stderr)
                    sys.exit(1)
                market_json = fetch_market(mid)
                if not market_json:
                    print(f"[✗] Não foi possível obter o mercado #{mid}.", file=sys.stderr)
                    sys.exit(1)
                print(f"[i] Evento Rua atual (automático): #{mid}")

        run_live(
            args.stream,
            args.threshold,
            net,
            classes,
            output_layers,
            market=market_json,
            legacy_timer=args.legacy_timer,
            contagem_modo=contagem_modo,
            poll_sec=max(2.0, float(args.poll_sec)),
        )
