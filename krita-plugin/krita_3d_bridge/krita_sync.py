# SPDX-License-Identifier: GPL-3.0-or-later
"""Zero-lag interruptible Brush Dirty-Rect + 2D Tile fallback Krita document sync manager."""

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from krita import Krita

from .mesh_data import (
    align_rect_to_divisor,
    append_stroke_point,
    compute_adaptive_debounce_ms,
    compute_tex_divisor,
    compute_tile_grid,
    compute_union_bounds_rect,
    expand_mirrored_rects,
    fast_strip_crc,
    format_open_document_labels,
    merge_overlapping_rects,
)
from .qt_compat import (
    ALT_MODIFIER,
    CTRL_MODIFIER,
    EVENT_KEY_PRESS,
    EVENT_KEY_RELEASE,
    EVENT_MOUSE_MOVE,
    EVENT_MOUSE_PRESS,
    EVENT_MOUSE_RELEASE,
    EVENT_TABLET_MOVE,
    EVENT_TABLET_PRESS,
    EVENT_TABLET_RELEASE,
    FAST_TRANSFORMATION,
    IGNORE_ASPECT_RATIO,
    IMAGE_FORMAT_ARGB32,
    KEY_SPACE,
    LEFT_BUTTON,
    NO_BUTTON,
    QApplication,
    QImage,
    QObject,
    QPointF,
    QTimer,
    QWidget,
    is_mutating_key_event,
    pyqtSignal,
    qimage_argb32_tight_bytes,
)

TILE_SIZE_PX = 512
STRIP_TICK_INTERVAL_MS = 4
MAX_SKIPPED_TILES_PER_TICK = 16
MAX_UPLOADED_TILES_PER_TICK = 2
MAX_STROKE_CHUNKS = 6


def document_stable_id(doc) -> str:
    file_name = doc.fileName()
    if file_name:
        return str(file_name)
    try:
        uid = doc.rootNode().uniqueId()
        return f"unsaved:{uid.toString() if hasattr(uid, 'toString') else uid}"
    except Exception:
        return f"unsaved:{doc.name()}:{id(doc)}"


def _scaled_dimensions(w: int, h: int, max_dim: int) -> Tuple[int, int]:
    if max_dim <= 0 or (w <= max_dim and h <= max_dim):
        return w, h
    if w >= h:
        return max_dim, max(1, int(round(h * (max_dim / float(w)))))
    return max(1, int(round(w * (max_dim / float(h))))), max_dim


def _is_canvas_widget(obj) -> bool:
    if not isinstance(obj, QWidget):
        return False
    try:
        return "canvas" in obj.metaObject().className().lower()
    except Exception:
        return False


def _event_pos_xy(event) -> Optional[Tuple[float, float]]:
    if hasattr(event, "position"):
        p = event.position()
        return (float(p.x()), float(p.y()))
    if hasattr(event, "pos"):
        p = event.pos()
        return (float(p.x()), float(p.y()))
    return None


def _is_krita_action_checked(action_name: str) -> bool:
    try:
        act = Krita.instance().action(action_name)
        return bool(act is not None and act.isChecked())
    except Exception:
        return False


def _active_node_key_and_bounds(
    doc,
) -> Optional[Tuple[str, Optional[Tuple[int, int, int, int]], bool]]:
    """Return (node_key, (x, y, w, h) | None, is_paint_layer) for doc.activeNode()."""
    try:
        node = doc.activeNode()
        if node is None:
            return None
        node_type = str(node.type()).lower()
        is_paint = node_type == "paintlayer"
        try:
            uid = node.uniqueId()
            node_key = str(uid.toString()) if hasattr(uid, "toString") else str(uid)
        except Exception:
            node_key = f"{node_type}:{node.name()}"
        b = node.bounds()
        rect: Optional[Tuple[int, int, int, int]] = None
        if b is not None and not b.isEmpty():
            bw, bh = int(b.width()), int(b.height())
            if bw > 0 and bh > 0:
                rect = (int(b.x()), int(b.y()), bw, bh)
        return (node_key, rect, is_paint)
    except Exception:
        return None


@dataclass
class _TileJob:
    doc_id: str
    force: bool
    doc_w: int
    doc_h: int
    div: int
    tex_w: int
    tex_h: int
    tiles: List[Tuple[int, int, int, int]]
    cursor: int
    changed_count: int
    start_time: float


class KritaSyncManager(QObject):
    # doc_id, tex_w, tex_h, list[(dx, dy, dw, dh, pixel_payload)], is_bgra
    rectsBatchUpdated = pyqtSignal(str, int, int, object, bool)
    # doc_id, tex_w, tex_h, summary_label, elapsed_ms
    syncFinished = pyqtSignal(str, int, int, str, int)
    # Fallback for non-RGBA/U8 documents
    syncRequested = pyqtSignal(str, QImage, int)
    documentsChanged = pyqtSignal()

    def __init__(
        self,
        parent: Optional[QObject] = None,
        ignored_widget: Optional[QWidget] = None,
        visibility_widget: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._ignored_widget = ignored_widget
        self._visibility_widget = visibility_widget
        self._dirty_while_hidden = False

        self._auto_sync = True
        self._base_brush_debounce_ms = 80
        self._base_strip_debounce_ms = 250
        self._sync_ema_ms = 0.0
        self._max_tex_dim = 0  # 0 = Native, 2048 = 2K, 1024 = 1K

        self._watched_doc_ids: Set[str] = set()
        self._tile_crcs: Dict[str, Dict[Tuple[int, int], int]] = {}
        self._initialized_tex_dims: Dict[str, Tuple[int, int]] = {}
        self._last_node_bounds: Dict[str, Tuple[str, Optional[Tuple[int, int, int, int]]]] = {}
        self._pending_jobs: List[_TileJob] = []
        self._filter_installed = False

        self._stroke_active = False
        self._stroke_on_canvas = False
        self._stroke_chunks: List[Tuple[float, float, float, float]] = []
        self._stroke_last_pt: Optional[Tuple[float, float]] = None
        self._pending_stroke_chunks: List[Tuple[float, float, float, float]] = []
        self._force_strip_scan = False
        self._space_held = False
        self._ignore_current_release = False
        self._pending_key_mutation = False

        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.timeout.connect(self._on_debounce_fire)

        self._strip_timer = QTimer(self)
        self._strip_timer.setInterval(STRIP_TICK_INTERVAL_MS)
        self._strip_timer.timeout.connect(self._on_strip_tick)

        self._install_input_filter()
        self._connect_notifier()

    def _install_input_filter(self) -> None:
        app = QApplication.instance()
        if app is not None and not self._filter_installed:
            app.installEventFilter(self)
            self._filter_installed = True

    def _connect_notifier(self) -> None:
        try:
            notifier = Krita.instance().notifier()
            notifier.setActive(True)
            notifier.imageCreated.connect(self._on_docs_changed)
            notifier.imageClosed.connect(self._on_docs_changed)
        except Exception:
            pass

    def _on_docs_changed(self, *_args) -> None:
        self.documentsChanged.emit()

    def set_visibility_widget(self, widget: Optional[QWidget]) -> None:
        self._visibility_widget = widget

    def on_visibility_changed(self, visible: bool) -> None:
        if visible:
            self._install_input_filter()
            if self._dirty_while_hidden and self._auto_sync and self._watched_doc_ids:
                self._dirty_while_hidden = False
                self.sync_all_watched_now(force=False)

    def pause(self) -> None:
        """Pause sync timers when the dock is closed/hidden without tearing down watchers."""
        self._debounce_timer.stop()
        self._strip_timer.stop()
        if self._watched_doc_ids:
            self._dirty_while_hidden = True

    def _is_viewport_visible(self) -> bool:
        if self._visibility_widget is None:
            return True
        try:
            return bool(self._visibility_widget.isVisible())
        except Exception:
            return True

    def _record_sync_cost(self, elapsed_ms: int) -> None:
        val = max(0.0, float(elapsed_ms))
        if self._sync_ema_ms <= 0.0:
            self._sync_ema_ms = val
        else:
            self._sync_ema_ms = 0.7 * self._sync_ema_ms + 0.3 * val

    def _effective_brush_debounce_ms(self) -> int:
        return compute_adaptive_debounce_ms(self._base_brush_debounce_ms, self._sync_ema_ms)

    def _effective_strip_debounce_ms(self) -> int:
        return compute_adaptive_debounce_ms(self._base_strip_debounce_ms, self._sync_ema_ms)

    def shutdown(self) -> None:
        self._debounce_timer.stop()
        self._strip_timer.stop()
        self._pending_jobs.clear()
        app = QApplication.instance()
        if app is not None and self._filter_installed:
            app.removeEventFilter(self)
            self._filter_installed = False

    def set_auto_sync(self, enabled: bool) -> None:
        self._auto_sync = enabled
        if not enabled:
            self._debounce_timer.stop()

    def set_sync_delays(self, brush_ms: int, strip_ms: int) -> None:
        self._base_brush_debounce_ms = max(40, int(brush_ms))
        self._base_strip_debounce_ms = max(80, int(strip_ms))
        self._sync_ema_ms = 0.0

    def set_max_tex_dim(self, max_dim: int) -> None:
        val = max(0, int(max_dim))
        if val == self._max_tex_dim:
            return
        self._max_tex_dim = val
        self._tile_crcs.clear()
        self._initialized_tex_dims.clear()
        self._last_node_bounds.clear()
        self._sync_ema_ms = 0.0
        self.sync_all_watched_now(force=True)

    def set_watched_doc_ids(self, doc_ids: Set[str]) -> None:
        self._watched_doc_ids = set(doc_ids)
        for k in list(self._tile_crcs.keys()):
            if k not in self._watched_doc_ids:
                del self._tile_crcs[k]
                self._initialized_tex_dims.pop(k, None)
                self._last_node_bounds.pop(k, None)
        self._pending_jobs = [j for j in self._pending_jobs if j.doc_id in self._watched_doc_ids]
        if not self._watched_doc_ids:
            self._debounce_timer.stop()
            self._strip_timer.stop()

    def list_open_documents(self) -> List[Tuple[str, str, int, int]]:
        raw_docs: List[Tuple[str, str, str, int, int]] = []
        for doc in Krita.instance().documents():
            raw_docs.append(
                (
                    document_stable_id(doc),
                    str(doc.fileName() or ""),
                    str(doc.name() or ""),
                    int(doc.width()),
                    int(doc.height()),
                )
            )
        return format_open_document_labels(raw_docs)

    def find_document_by_id(self, doc_id: str):
        return self._find_doc(doc_id)

    def _find_doc(self, doc_id: str):
        for doc in Krita.instance().documents():
            if document_stable_id(doc) == doc_id:
                return doc
        return None

    def sync_doc_now(self, doc_id: str, force: bool = True) -> None:
        self._enqueue_doc_job(doc_id, force=force)

    def sync_all_watched_now(self, force: bool = True) -> None:
        for doc_id in list(self._watched_doc_ids):
            self._enqueue_doc_job(doc_id, force=force)

    def _prepare_pixel_payload(
        self, raw_ba, sw: int, sh: int, dw: int, dh: int, div: int
    ) -> Optional[object]:
        if div <= 1 or (sw == dw and sh == dh):
            if len(raw_ba) != sw * sh * 4:
                return None
            return raw_ba
        wrapped = QImage(raw_ba, sw, sh, sw * 4, IMAGE_FORMAT_ARGB32)
        scaled = wrapped.scaled(dw, dh, IGNORE_ASPECT_RATIO, FAST_TRANSFORMATION)
        if scaled.isNull() or scaled.width() != dw or scaled.height() != dh:
            return None
        if scaled.bytesPerLine() == dw * 4:
            return scaled
        tight = qimage_argb32_tight_bytes(scaled)
        return tight if len(tight) == dw * dh * 4 else None

    def _invalidate_overlapping_tiles(
        self, crc_map: Dict[Tuple[int, int], int], sx: int, sy: int, sw: int, sh: int
    ) -> None:
        sx1 = sx + sw
        sy1 = sy + sh
        for key in list(crc_map.keys()):
            tx, ty = key
            if tx < sx1 and tx + TILE_SIZE_PX > sx and ty < sy1 and ty + TILE_SIZE_PX > sy:
                crc_map.pop(key, None)

    def _enqueue_doc_job(self, doc_id: str, force: bool) -> None:
        doc = self._find_doc(doc_id)
        if doc is None:
            return
        w = int(doc.width())
        h = int(doc.height())
        if w <= 0 or h <= 0:
            return

        color_model = str(doc.colorModel()).upper()
        color_depth = str(doc.colorDepth()).upper()
        if color_model != "RGBA" or color_depth != "U8":
            t0 = time.perf_counter()
            limit = self._max_tex_dim if self._max_tex_dim > 0 else 2048
            tw, th = _scaled_dimensions(w, h, limit)
            thumb = doc.thumbnail(tw, th)
            if thumb is not None and not thumb.isNull():
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                self._record_sync_cost(elapsed_ms)
                self.syncRequested.emit(doc_id, thumb.copy(), elapsed_ms)
            return

        div = compute_tex_divisor(w, h, self._max_tex_dim)
        tex_w = max(1, w // div)
        tex_h = max(1, h // div)

        dims_changed = self._initialized_tex_dims.get(doc_id) != (tex_w, tex_h)
        if dims_changed:
            self._tile_crcs[doc_id] = {}

        self._pending_jobs = [j for j in self._pending_jobs if j.doc_id != doc_id]
        self._pending_jobs.append(
            _TileJob(
                doc_id=doc_id,
                force=force or dims_changed,
                doc_w=w,
                doc_h=h,
                div=div,
                tex_w=tex_w,
                tex_h=tex_h,
                tiles=compute_tile_grid(w, h, TILE_SIZE_PX),
                cursor=0,
                changed_count=0,
                start_time=time.perf_counter(),
            )
        )
        if not self._strip_timer.isActive():
            self._strip_timer.start()

    def _try_sync_brush_rects(
        self, doc_id: str, chunks: List[Tuple[float, float, float, float]]
    ) -> bool:
        if not chunks:
            return False
        t0 = time.perf_counter()
        win = Krita.instance().activeWindow()
        view = win.activeView() if win is not None else None
        if view is None:
            return False

        doc = view.document()
        if doc is None or document_stable_id(doc) != doc_id:
            return False

        color_model = str(doc.colorModel()).upper()
        color_depth = str(doc.colorDepth()).upper()
        if color_model != "RGBA" or color_depth != "U8":
            return False

        doc_w = int(doc.width())
        doc_h = int(doc.height())
        if doc_w <= 0 or doc_h <= 0:
            return False

        div = compute_tex_divisor(doc_w, doc_h, self._max_tex_dim)
        tex_w = max(1, doc_w // div)
        tex_h = max(1, doc_h // div)
        if self._initialized_tex_dims.get(doc_id) != (tex_w, tex_h):
            return False

        inv, ok = view.flakeToCanvasTransform().inverted()
        if not ok:
            return False
        flake_to_img = view.flakeToImageTransform()

        try:
            brush_sz = float(view.brushSize())
        except Exception:
            brush_sz = 32.0
        pad = int(max(brush_sz, 16.0) * 0.85) + 48

        mirror_x = _is_krita_action_checked("hmirror_action")
        mirror_y = _is_krita_action_checked("vmirror_action")

        raw_rects: List[Tuple[int, int, int, int]] = []
        for min_x, min_y, max_x, max_y in chunks:
            corners = (
                (min_x, min_y),
                (max_x, min_y),
                (max_x, max_y),
                (min_x, max_y),
            )
            xs: List[float] = []
            ys: List[float] = []
            for cx, cy in corners:
                pt = flake_to_img.map(inv.map(QPointF(cx, cy)))
                xs.append(float(pt.x()))
                ys.append(float(pt.y()))

            cx0 = max(0, int(min(xs)) - pad)
            cy0 = max(0, int(min(ys)) - pad)
            cx1 = min(doc_w, int(max(xs)) + pad + 1)
            cy1 = min(doc_h, int(max(ys)) + pad + 1)
            if cx1 <= cx0 or cy1 <= cy0:
                continue

            base_rect = (cx0, cy0, cx1 - cx0, cy1 - cy0)
            raw_rects.extend(
                expand_mirrored_rects(base_rect, doc_w, doc_h, mirror_x, mirror_y)
            )

        if not raw_rects:
            return False

        rects = merge_overlapping_rects(raw_rects, gap=16)
        if not rects:
            return False

        total_area = sum(rw * rh for _rx, _ry, rw, rh in rects)
        if total_area > int(0.55 * doc_w * doc_h):
            return False

        root_node = doc.rootNode()
        crc_map = self._tile_crcs.setdefault(doc_id, {})
        batch: List[Tuple[int, int, int, int, object]] = []
        keep_alive: List[object] = []
        last_dw, last_dh = 0, 0

        for rx, ry, r_w, r_h in rects:
            aligned = align_rect_to_divisor(rx, ry, r_w, r_h, doc_w, doc_h, div)
            if aligned is None:
                continue
            sx, sy, sw, sh, dx, dy, dw, dh = aligned
            raw_ba = root_node.projectionPixelData(sx, sy, sw, sh)
            payload = self._prepare_pixel_payload(raw_ba, sw, sh, dw, dh, div)
            if payload is None:
                del raw_ba
                continue

            self._invalidate_overlapping_tiles(crc_map, sx, sy, sw, sh)
            batch.append((dx, dy, dw, dh, payload))
            keep_alive.append(raw_ba)
            last_dw, last_dh = dw, dh

        if not batch:
            return False

        self.rectsBatchUpdated.emit(doc_id, tex_w, tex_h, batch, True)
        del batch
        del keep_alive

        node_info = _active_node_key_and_bounds(doc)
        if node_info is not None:
            self._last_node_bounds[doc_id] = (node_info[0], node_info[1])

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        self._record_sync_cost(elapsed_ms)
        suffix = f" x{len(rects)}" if len(rects) > 1 else ""
        self.syncFinished.emit(
            doc_id, tex_w, tex_h, f"brush {last_dw}x{last_dh}{suffix}", elapsed_ms
        )
        return True

    def _try_sync_active_node_bounds(self, doc_id: str) -> bool:
        """Upload only the union of previous and current active layer bounds on small edits."""
        t0 = time.perf_counter()
        doc = self._find_doc(doc_id)
        if doc is None:
            return False

        color_model = str(doc.colorModel()).upper()
        color_depth = str(doc.colorDepth()).upper()
        if color_model != "RGBA" or color_depth != "U8":
            return False

        doc_w = int(doc.width())
        doc_h = int(doc.height())
        if doc_w <= 0 or doc_h <= 0:
            return False

        div = compute_tex_divisor(doc_w, doc_h, self._max_tex_dim)
        tex_w = max(1, doc_w // div)
        tex_h = max(1, doc_h // div)
        if self._initialized_tex_dims.get(doc_id) != (tex_w, tex_h):
            return False

        node_info = _active_node_key_and_bounds(doc)
        if node_info is None:
            return False
        node_key, cur_rect, is_paint = node_info

        prev_entry = self._last_node_bounds.get(doc_id)
        self._last_node_bounds[doc_id] = (node_key, cur_rect)
        if not is_paint or prev_entry is None:
            return False

        prev_key, prev_rect = prev_entry
        if prev_key != node_key:
            return False

        union_rect = compute_union_bounds_rect(prev_rect, cur_rect, doc_w, doc_h, pad=32)
        if union_rect is None:
            return False

        aligned = align_rect_to_divisor(
            union_rect[0], union_rect[1], union_rect[2], union_rect[3], doc_w, doc_h, div
        )
        if aligned is None:
            return False

        sx, sy, sw, sh, dx, dy, dw, dh = aligned
        raw_ba = doc.rootNode().projectionPixelData(sx, sy, sw, sh)
        payload = self._prepare_pixel_payload(raw_ba, sw, sh, dw, dh, div)
        if payload is None:
            del raw_ba
            return False

        crc_map = self._tile_crcs.setdefault(doc_id, {})
        self._invalidate_overlapping_tiles(crc_map, sx, sy, sw, sh)

        self.rectsBatchUpdated.emit(doc_id, tex_w, tex_h, [(dx, dy, dw, dh, payload)], True)
        del payload
        del raw_ba

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        self._record_sync_cost(elapsed_ms)
        self.syncFinished.emit(doc_id, tex_w, tex_h, f"layer {dw}x{dh}", elapsed_ms)
        return True

    def _on_strip_tick(self) -> None:
        if not self._is_viewport_visible():
            self._dirty_while_hidden = True
            self._strip_timer.stop()
            return

        if QApplication.mouseButtons() != NO_BUTTON:
            self._strip_timer.stop()
            return

        if not self._pending_jobs:
            self._strip_timer.stop()
            return

        job = self._pending_jobs[0]
        doc = self._find_doc(job.doc_id)
        if doc is None or int(doc.width()) != job.doc_w or int(doc.height()) != job.doc_h:
            self._pending_jobs.pop(0)
            if not self._pending_jobs:
                self._strip_timer.stop()
            return

        root_node = doc.rootNode()
        crc_map = self._tile_crcs.setdefault(job.doc_id, {})
        batch: List[Tuple[int, int, int, int, object]] = []
        keep_alive: List[object] = []
        skips = 0

        while job.cursor < len(job.tiles):
            tx, ty, tw, th = job.tiles[job.cursor]
            raw_ba = root_node.projectionPixelData(tx, ty, tw, th)
            if len(raw_ba) != tw * th * 4:
                del raw_ba
                job.cursor += 1
                continue

            crc = fast_strip_crc(raw_ba)
            tile_key = (tx, ty)
            prev_crc = crc_map.get(tile_key)
            if not job.force and prev_crc == crc:
                del raw_ba
                job.cursor += 1
                skips += 1
                if skips >= MAX_SKIPPED_TILES_PER_TICK:
                    break
                continue

            if job.div > 1:
                aligned = align_rect_to_divisor(tx, ty, tw, th, job.doc_w, job.doc_h, job.div)
                if aligned is None:
                    del raw_ba
                    job.cursor += 1
                    continue
                sx, sy, sw, sh, dx, dy, dw, dh = aligned
                if sx != tx or sy != ty or sw != tw or sh != th:
                    raw_ba = root_node.projectionPixelData(sx, sy, sw, sh)
                payload = self._prepare_pixel_payload(raw_ba, sw, sh, dw, dh, job.div)
            else:
                dx, dy, dw, dh = tx, ty, tw, th
                payload = raw_ba if len(raw_ba) == dw * dh * 4 else None

            if payload is None:
                del raw_ba
                job.cursor += 1
                continue

            crc_map[tile_key] = crc
            job.changed_count += 1
            job.cursor += 1
            batch.append((dx, dy, dw, dh, payload))
            keep_alive.append(raw_ba)
            if len(batch) >= MAX_UPLOADED_TILES_PER_TICK:
                break

        if batch:
            self.rectsBatchUpdated.emit(job.doc_id, job.tex_w, job.tex_h, batch, True)
            del batch
            del keep_alive

        if job.cursor < len(job.tiles):
            return

        elapsed_ms = int((time.perf_counter() - job.start_time) * 1000)
        self._record_sync_cost(elapsed_ms)
        self._initialized_tex_dims[job.doc_id] = (job.tex_w, job.tex_h)
        node_info = _active_node_key_and_bounds(doc)
        if node_info is not None:
            self._last_node_bounds[job.doc_id] = (node_info[0], node_info[1])
        self._pending_jobs.pop(0)
        self.syncFinished.emit(
            job.doc_id,
            job.tex_w,
            job.tex_h,
            f"{job.changed_count}/{len(job.tiles)} tiles",
            elapsed_ms,
        )
        if not self._pending_jobs:
            self._strip_timer.stop()

    def eventFilter(self, obj, event) -> bool:
        if not self._auto_sync or not self._watched_doc_ids:
            return False

        ev_type = event.type()
        if ev_type not in (
            EVENT_MOUSE_PRESS,
            EVENT_MOUSE_MOVE,
            EVENT_MOUSE_RELEASE,
            EVENT_TABLET_PRESS,
            EVENT_TABLET_MOVE,
            EVENT_TABLET_RELEASE,
            EVENT_KEY_PRESS,
            EVENT_KEY_RELEASE,
        ):
            return False

        if self._ignored_widget is not None and isinstance(obj, QWidget):
            if obj is self._ignored_widget or self._ignored_widget.isAncestorOf(obj):
                return False

        if ev_type == EVENT_KEY_PRESS:
            key = int(event.key()) if hasattr(event, "key") else 0
            is_repeat = bool(hasattr(event, "isAutoRepeat") and event.isAutoRepeat())
            mods = event.modifiers() if hasattr(event, "modifiers") else 0
            if key == KEY_SPACE and not is_repeat:
                self._space_held = True
            if not is_repeat and is_mutating_key_event(key, mods):
                self._pending_key_mutation = True
            return False

        if ev_type == EVENT_KEY_RELEASE:
            key = int(event.key()) if hasattr(event, "key") else 0
            is_repeat = bool(hasattr(event, "isAutoRepeat") and event.isAutoRepeat())
            mods = event.modifiers() if hasattr(event, "modifiers") else 0
            if key == KEY_SPACE and not is_repeat:
                self._space_held = False
            if is_repeat:
                return False

            should_sync = self._pending_key_mutation or is_mutating_key_event(key, mods)
            self._pending_key_mutation = False
            if not should_sync:
                return False

            self._pending_stroke_chunks.clear()
            self._force_strip_scan = True
            self._debounce_timer.start(self._effective_strip_debounce_ms())
            return False

        if ev_type in (EVENT_MOUSE_PRESS, EVENT_TABLET_PRESS):
            self._debounce_timer.stop()
            self._strip_timer.stop()
            if _is_canvas_widget(obj):
                mods = event.modifiers() if hasattr(event, "modifiers") else 0
                try:
                    has_nav_mod = self._space_held or bool(mods & CTRL_MODIFIER) or bool(mods & ALT_MODIFIER)
                except Exception:
                    has_nav_mod = self._space_held
                non_left_mouse = ev_type == EVENT_MOUSE_PRESS and hasattr(event, "button") and event.button() != LEFT_BUTTON
                if non_left_mouse or has_nav_mod:
                    self._ignore_current_release = True
                    self._stroke_active = False
                    self._stroke_on_canvas = False
                    self._stroke_chunks = []
                    self._stroke_last_pt = None
                    return False

                self._ignore_current_release = False
                self._stroke_active = True
                self._stroke_on_canvas = True
                self._stroke_chunks = []
                self._stroke_last_pt = None
                pt = _event_pos_xy(event)
                if pt is not None:
                    append_stroke_point(
                        self._stroke_chunks, None, pt[0], pt[1], max_chunks=MAX_STROKE_CHUNKS
                    )
                    self._stroke_last_pt = pt
            else:
                self._ignore_current_release = False
                self._stroke_active = False
                self._stroke_on_canvas = False
                self._stroke_chunks = []
                self._stroke_last_pt = None
            return False

        if ev_type in (EVENT_MOUSE_MOVE, EVENT_TABLET_MOVE):
            if self._stroke_active and _is_canvas_widget(obj):
                pt = _event_pos_xy(event)
                if pt is not None:
                    append_stroke_point(
                        self._stroke_chunks,
                        self._stroke_last_pt,
                        pt[0],
                        pt[1],
                        max_chunks=MAX_STROKE_CHUNKS,
                    )
                    self._stroke_last_pt = pt
            return False

        # Mouse / Tablet Release
        if self._ignore_current_release:
            self._ignore_current_release = False
            self._stroke_active = False
            self._stroke_on_canvas = False
            self._stroke_chunks = []
            self._stroke_last_pt = None
            return False

        if self._stroke_on_canvas and self._stroke_chunks:
            pt = _event_pos_xy(event)
            if pt is not None:
                append_stroke_point(
                    self._stroke_chunks,
                    self._stroke_last_pt,
                    pt[0],
                    pt[1],
                    max_chunks=MAX_STROKE_CHUNKS,
                )
            if self._pending_stroke_chunks and not self._force_strip_scan:
                self._pending_stroke_chunks.extend(self._stroke_chunks)
                if len(self._pending_stroke_chunks) > MAX_STROKE_CHUNKS * 2:
                    # Coalesce rapid strokes if too many queued segments accumulate.
                    xs0 = [c[0] for c in self._pending_stroke_chunks]
                    ys0 = [c[1] for c in self._pending_stroke_chunks]
                    xs1 = [c[2] for c in self._pending_stroke_chunks]
                    ys1 = [c[3] for c in self._pending_stroke_chunks]
                    self._pending_stroke_chunks = [
                        (min(xs0), min(ys0), max(xs1), max(ys1))
                    ]
            else:
                self._pending_stroke_chunks = list(self._stroke_chunks)
            self._stroke_active = False
            self._stroke_on_canvas = False
            self._stroke_chunks = []
            self._stroke_last_pt = None
            self._debounce_timer.start(self._effective_brush_debounce_ms())
        else:
            self._stroke_active = False
            self._stroke_on_canvas = False
            self._stroke_chunks = []
            self._stroke_last_pt = None
            self._pending_stroke_chunks.clear()
            self._force_strip_scan = True
            self._debounce_timer.start(self._effective_strip_debounce_ms())
        return False

    def _on_debounce_fire(self) -> None:
        if not self._auto_sync or not self._watched_doc_ids:
            return
        if not self._is_viewport_visible():
            self._dirty_while_hidden = True
            return
        if QApplication.mouseButtons() != NO_BUTTON:
            return

        chunks = self._pending_stroke_chunks
        force_strips = self._force_strip_scan
        self._pending_stroke_chunks = []
        self._force_strip_scan = False

        active = Krita.instance().activeDocument()
        if active is not None:
            active_id = document_stable_id(active)
            if active_id in self._watched_doc_ids:
                if chunks and not force_strips:
                    if self._try_sync_brush_rects(active_id, chunks):
                        return
                if force_strips and self._try_sync_active_node_bounds(active_id):
                    return
                self._enqueue_doc_job(active_id, force=False)
                return

        for doc_id in list(self._watched_doc_ids):
            self._enqueue_doc_job(doc_id, force=False)
