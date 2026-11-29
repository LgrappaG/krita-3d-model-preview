# SPDX-License-Identifier: GPL-3.0-or-later
"""Zero-lag interruptible Brush Dirty-Rect + Strip fallback Krita document sync manager."""

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from krita import Krita

from .mesh_data import (
    align_rect_to_divisor,
    compute_strip_ranges,
    compute_tex_divisor,
    compute_union_bounds_rect,
    expand_mirrored_rects,
    fast_strip_crc,
)
from .qt_compat import (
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
    NO_BUTTON,
    QApplication,
    QImage,
    QObject,
    QPointF,
    QTimer,
    QWidget,
    pyqtSignal,
    qimage_argb32_tight_bytes,
)

STRIP_HEIGHT_PX = 512
STRIP_TICK_INTERVAL_MS = 4
MAX_SKIPPED_STRIPS_PER_TICK = 4


def document_stable_id(doc) -> str:
    file_name = doc.fileName()
    if file_name:
        return str(file_name)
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
class _PendingStroke:
    min_x: float
    min_y: float
    max_x: float
    max_y: float


@dataclass
class _StripJob:
    doc_id: str
    force: bool
    doc_w: int
    doc_h: int
    div: int
    tex_w: int
    tex_h: int
    strips: List[Tuple[int, int]]
    cursor: int
    changed_count: int
    start_time: float


class KritaSyncManager(QObject):
    # doc_id, tex_w, tex_h, dx, dy, dw, dh, raw_bytes, is_bgra
    rectUpdated = pyqtSignal(str, int, int, int, int, int, int, bytes, bool)
    # doc_id, tex_w, tex_h, summary_label, elapsed_ms
    syncFinished = pyqtSignal(str, int, int, str, int)
    # Fallback for non-RGBA/U8 documents
    syncRequested = pyqtSignal(str, QImage, int)
    documentsChanged = pyqtSignal()

    def __init__(
        self,
        parent: Optional[QObject] = None,
        ignored_widget: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._ignored_widget = ignored_widget
        self._auto_sync = True
        self._brush_debounce_ms = 80
        self._strip_debounce_ms = 250
        self._max_tex_dim = 0  # 0 = Native, 2048 = 2K, 1024 = 1K

        self._watched_doc_ids: Set[str] = set()
        self._strip_crcs: Dict[str, Dict[int, int]] = {}
        self._initialized_tex_dims: Dict[str, Tuple[int, int]] = {}
        self._last_node_bounds: Dict[str, Tuple[str, Optional[Tuple[int, int, int, int]]]] = {}
        self._pending_jobs: List[_StripJob] = []
        self._filter_installed = False

        self._stroke_active = False
        self._stroke_on_canvas = False
        self._stroke_bbox: Optional[_PendingStroke] = None
        self._pending_stroke: Optional[_PendingStroke] = None
        self._force_strip_scan = False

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
        self._brush_debounce_ms = max(40, int(brush_ms))
        self._strip_debounce_ms = max(80, int(strip_ms))

    def set_max_tex_dim(self, max_dim: int) -> None:
        val = max(0, int(max_dim))
        if val == self._max_tex_dim:
            return
        self._max_tex_dim = val
        self._strip_crcs.clear()
        self._initialized_tex_dims.clear()
        self._last_node_bounds.clear()
        self.sync_all_watched_now(force=True)

    def set_watched_doc_ids(self, doc_ids: Set[str]) -> None:
        self._watched_doc_ids = set(doc_ids)
        for k in list(self._strip_crcs.keys()):
            if k not in self._watched_doc_ids:
                del self._strip_crcs[k]
                self._initialized_tex_dims.pop(k, None)
                self._last_node_bounds.pop(k, None)
        self._pending_jobs = [j for j in self._pending_jobs if j.doc_id in self._watched_doc_ids]
        if not self._watched_doc_ids:
            self._debounce_timer.stop()
            self._strip_timer.stop()

    def list_open_documents(self) -> List[Tuple[str, str, int, int]]:
        docs: List[Tuple[str, str, int, int]] = []
        for doc in Krita.instance().documents():
            docs.append(
                (
                    document_stable_id(doc),
                    str(doc.name() or "Untitled"),
                    int(doc.width()),
                    int(doc.height()),
                )
            )
        return docs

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

    def _downscale_raw_bgra(
        self, raw_ba, sw: int, sh: int, dw: int, dh: int, div: int
    ) -> bytes:
        if div <= 1 or (sw == dw and sh == dh):
            return bytes(raw_ba)
        wrapped = QImage(raw_ba, sw, sh, sw * 4, IMAGE_FORMAT_ARGB32)
        scaled = wrapped.scaled(dw, dh, IGNORE_ASPECT_RATIO, FAST_TRANSFORMATION)
        return qimage_argb32_tight_bytes(scaled)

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
                self.syncRequested.emit(doc_id, thumb.copy(), elapsed_ms)
            return

        div = compute_tex_divisor(w, h, self._max_tex_dim)
        tex_w = max(1, w // div)
        tex_h = max(1, h // div)

        dims_changed = self._initialized_tex_dims.get(doc_id) != (tex_w, tex_h)
        if dims_changed:
            self._strip_crcs[doc_id] = {}

        self._pending_jobs = [j for j in self._pending_jobs if j.doc_id != doc_id]
        self._pending_jobs.append(
            _StripJob(
                doc_id=doc_id,
                force=force or dims_changed,
                doc_w=w,
                doc_h=h,
                div=div,
                tex_w=tex_w,
                tex_h=tex_h,
                strips=compute_strip_ranges(h, STRIP_HEIGHT_PX),
                cursor=0,
                changed_count=0,
                start_time=time.perf_counter(),
            )
        )
        if not self._strip_timer.isActive():
            self._strip_timer.start()

    def _try_sync_brush_rects(self, doc_id: str, stroke: _PendingStroke) -> bool:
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

        corners = (
            (stroke.min_x, stroke.min_y),
            (stroke.max_x, stroke.min_y),
            (stroke.max_x, stroke.max_y),
            (stroke.min_x, stroke.max_y),
        )
        xs: List[float] = []
        ys: List[float] = []
        for cx, cy in corners:
            pt = flake_to_img.map(inv.map(QPointF(cx, cy)))
            xs.append(float(pt.x()))
            ys.append(float(pt.y()))

        try:
            brush_sz = float(view.brushSize())
        except Exception:
            brush_sz = 32.0
        pad = int(max(brush_sz, 16.0) * 0.85) + 48

        ix0 = int(min(xs)) - pad
        iy0 = int(min(ys)) - pad
        ix1 = int(max(xs)) + pad + 1
        iy1 = int(max(ys)) + pad + 1

        clamped_x0 = max(0, ix0)
        clamped_y0 = max(0, iy0)
        clamped_x1 = min(doc_w, ix1)
        clamped_y1 = min(doc_h, iy1)
        if clamped_x1 <= clamped_x0 or clamped_y1 <= clamped_y0:
            return False

        rw = clamped_x1 - clamped_x0
        rh = clamped_y1 - clamped_y0
        if rw * rh > int(0.55 * doc_w * doc_h):
            return False

        mirror_x = _is_krita_action_checked("hmirror_action")
        mirror_y = _is_krita_action_checked("vmirror_action")
        rects = expand_mirrored_rects(
            (clamped_x0, clamped_y0, rw, rh), doc_w, doc_h, mirror_x, mirror_y
        )
        if not rects:
            return False

        root_node = doc.rootNode()
        crc_map = self._strip_crcs.setdefault(doc_id, {})
        last_dw, last_dh = 0, 0
        uploaded_count = 0

        for rx, ry, r_w, r_h in rects:
            aligned = align_rect_to_divisor(rx, ry, r_w, r_h, doc_w, doc_h, div)
            if aligned is None:
                continue
            sx, sy, sw, sh, dx, dy, dw, dh = aligned
            raw_ba = root_node.projectionPixelData(sx, sy, sw, sh)
            if len(raw_ba) != sw * sh * 4:
                continue
            upload_bytes = self._downscale_raw_bgra(raw_ba, sw, sh, dw, dh, div)
            del raw_ba
            if len(upload_bytes) != dw * dh * 4:
                continue

            # Invalidate overlapping strip CRCs so a subsequent Ctrl+Z strip scan detects changes.
            for strip_y in list(crc_map.keys()):
                if strip_y < sy + sh and strip_y + STRIP_HEIGHT_PX > sy:
                    crc_map.pop(strip_y, None)

            self.rectUpdated.emit(
                doc_id, tex_w, tex_h, dx, dy, dw, dh, upload_bytes, True
            )
            last_dw, last_dh = dw, dh
            uploaded_count += 1

        if uploaded_count == 0:
            return False

        node_info = _active_node_key_and_bounds(doc)
        if node_info is not None:
            self._last_node_bounds[doc_id] = (node_info[0], node_info[1])

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        suffix = f" x{uploaded_count}" if uploaded_count > 1 else ""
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
        if len(raw_ba) != sw * sh * 4:
            del raw_ba
            return False
        upload_bytes = self._downscale_raw_bgra(raw_ba, sw, sh, dw, dh, div)
        del raw_ba
        if len(upload_bytes) != dw * dh * 4:
            return False

        crc_map = self._strip_crcs.setdefault(doc_id, {})
        for strip_y in list(crc_map.keys()):
            if strip_y < sy + sh and strip_y + STRIP_HEIGHT_PX > sy:
                crc_map.pop(strip_y, None)

        self.rectUpdated.emit(doc_id, tex_w, tex_h, dx, dy, dw, dh, upload_bytes, True)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        self.syncFinished.emit(doc_id, tex_w, tex_h, f"layer {dw}x{dh}", elapsed_ms)
        return True

    def _on_strip_tick(self) -> None:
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
        crc_map = self._strip_crcs.setdefault(job.doc_id, {})
        skips = 0

        while job.cursor < len(job.strips):
            y, strip_h = job.strips[job.cursor]
            raw_ba = root_node.projectionPixelData(0, y, job.doc_w, strip_h)
            if len(raw_ba) != job.doc_w * strip_h * 4:
                del raw_ba
                job.cursor += 1
                continue

            crc = fast_strip_crc(raw_ba)
            prev_crc = crc_map.get(y)
            if not job.force and prev_crc == crc:
                del raw_ba
                job.cursor += 1
                skips += 1
                if skips >= MAX_SKIPPED_STRIPS_PER_TICK:
                    return
                continue

            if job.div > 1:
                aligned = align_rect_to_divisor(
                    0, y, job.doc_w, strip_h, job.doc_w, job.doc_h, job.div
                )
                if aligned is None:
                    del raw_ba
                    job.cursor += 1
                    continue
                sx, sy, sw, sh, dx, dy, dw, dh = aligned
                if sx != 0 or sy != y or sw != job.doc_w or sh != strip_h:
                    raw_ba = root_node.projectionPixelData(sx, sy, sw, sh)
                upload_bytes = self._downscale_raw_bgra(raw_ba, sw, sh, dw, dh, job.div)
            else:
                dx, dy, dw, dh = 0, y, job.doc_w, strip_h
                upload_bytes = bytes(raw_ba)
            del raw_ba

            if len(upload_bytes) != dw * dh * 4:
                job.cursor += 1
                continue

            crc_map[y] = crc
            job.changed_count += 1
            job.cursor += 1
            self.rectUpdated.emit(
                job.doc_id,
                job.tex_w,
                job.tex_h,
                dx,
                dy,
                dw,
                dh,
                upload_bytes,
                True,
            )
            if job.cursor < len(job.strips):
                return

        elapsed_ms = int((time.perf_counter() - job.start_time) * 1000)
        self._initialized_tex_dims[job.doc_id] = (job.tex_w, job.tex_h)
        node_info = _active_node_key_and_bounds(doc)
        if node_info is not None:
            self._last_node_bounds[job.doc_id] = (node_info[0], node_info[1])
        self._pending_jobs.pop(0)
        self.syncFinished.emit(
            job.doc_id,
            job.tex_w,
            job.tex_h,
            f"{job.changed_count}/{len(job.strips)} strips",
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
            EVENT_KEY_RELEASE,
        ):
            return False

        if self._ignored_widget is not None and isinstance(obj, QWidget):
            if obj is self._ignored_widget or self._ignored_widget.isAncestorOf(obj):
                return False

        if ev_type in (EVENT_MOUSE_PRESS, EVENT_TABLET_PRESS):
            self._debounce_timer.stop()
            self._strip_timer.stop()
            if _is_canvas_widget(obj) and hasattr(event, "pos"):
                p = event.pos()
                px, py = float(p.x()), float(p.y())
                self._stroke_active = True
                self._stroke_on_canvas = True
                self._stroke_bbox = _PendingStroke(px, py, px, py)
            else:
                self._stroke_active = False
                self._stroke_on_canvas = False
                self._stroke_bbox = None
            return False

        if ev_type in (EVENT_MOUSE_MOVE, EVENT_TABLET_MOVE):
            if self._stroke_active and self._stroke_bbox is not None and _is_canvas_widget(obj):
                if hasattr(event, "pos"):
                    p = event.pos()
                    px, py = float(p.x()), float(p.y())
                    b = self._stroke_bbox
                    if px < b.min_x:
                        b.min_x = px
                    if py < b.min_y:
                        b.min_y = py
                    if px > b.max_x:
                        b.max_x = px
                    if py > b.max_y:
                        b.max_y = py
            return False

        if ev_type in (EVENT_MOUSE_RELEASE, EVENT_TABLET_RELEASE):
            if self._stroke_on_canvas and self._stroke_bbox is not None:
                if hasattr(event, "pos"):
                    p = event.pos()
                    px, py = float(p.x()), float(p.y())
                    b = self._stroke_bbox
                    if px < b.min_x:
                        b.min_x = px
                    if py < b.min_y:
                        b.min_y = py
                    if px > b.max_x:
                        b.max_x = px
                    if py > b.max_y:
                        b.max_y = py
                if self._pending_stroke is not None and not self._force_strip_scan:
                    # Merge consecutive rapid brush strokes within the debounce window.
                    prev = self._pending_stroke
                    cur = self._stroke_bbox
                    self._pending_stroke = _PendingStroke(
                        min(prev.min_x, cur.min_x),
                        min(prev.min_y, cur.min_y),
                        max(prev.max_x, cur.max_x),
                        max(prev.max_y, cur.max_y),
                    )
                else:
                    self._pending_stroke = self._stroke_bbox
                self._stroke_active = False
                self._stroke_on_canvas = False
                self._stroke_bbox = None
                self._debounce_timer.start(self._brush_debounce_ms)
            else:
                self._stroke_active = False
                self._stroke_on_canvas = False
                self._stroke_bbox = None
                self._pending_stroke = None
                self._force_strip_scan = True
                self._debounce_timer.start(self._strip_debounce_ms)
            return False

        # Key release (e.g. Ctrl+Z Undo, Del, Fill)
        self._pending_stroke = None
        self._force_strip_scan = True
        self._debounce_timer.start(self._strip_debounce_ms)
        return False

    def _on_debounce_fire(self) -> None:
        if not self._auto_sync or not self._watched_doc_ids:
            return
        if QApplication.mouseButtons() != NO_BUTTON:
            return

        stroke = self._pending_stroke
        force_strips = self._force_strip_scan
        self._pending_stroke = None
        self._force_strip_scan = False

        active = Krita.instance().activeDocument()
        if active is not None:
            active_id = document_stable_id(active)
            if active_id in self._watched_doc_ids:
                if stroke is not None and not force_strips:
                    if self._try_sync_brush_rects(active_id, stroke):
                        return
                if force_strips and self._try_sync_active_node_bounds(active_id):
                    return
                self._enqueue_doc_job(active_id, force=False)
                return

        for doc_id in list(self._watched_doc_ids):
            self._enqueue_doc_job(doc_id, force=False)
