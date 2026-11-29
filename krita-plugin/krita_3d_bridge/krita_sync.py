# SPDX-License-Identifier: GPL-3.0-or-later
"""Zero-lag release-triggered Krita document sync manager."""

import time
from typing import Dict, List, Optional, Set, Tuple

from krita import Krita

from .qt_compat import (
    EVENT_KEY_RELEASE,
    EVENT_MOUSE_RELEASE,
    EVENT_TABLET_RELEASE,
    IMAGE_FORMAT_ARGB32,
    NO_BUTTON,
    QApplication,
    QImage,
    QObject,
    QTimer,
    pyqtSignal,
)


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


class KritaSyncManager(QObject):
    syncRequested = pyqtSignal(str, QImage, int)  # doc_id, qimage, elapsed_ms
    documentsChanged = pyqtSignal()

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._auto_sync = True
        self._max_dim = 2048  # 2048 = 2K Fast, 0 = 4K Full
        self._watched_doc_ids: Set[str] = set()
        self._filter_installed = False

        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(120)
        self._debounce_timer.timeout.connect(self._on_debounce_fire)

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
        app = QApplication.instance()
        if app is not None and self._filter_installed:
            app.removeEventFilter(self)
            self._filter_installed = False

    def set_auto_sync(self, enabled: bool) -> None:
        self._auto_sync = enabled
        if not enabled:
            self._debounce_timer.stop()

    def set_max_dim(self, max_dim: int) -> None:
        self._max_dim = max(0, max_dim)

    def set_watched_doc_ids(self, doc_ids: Set[str]) -> None:
        self._watched_doc_ids = set(doc_ids)
        if not self._watched_doc_ids:
            self._debounce_timer.stop()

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

    def read_document_image(self, doc_id: str) -> Optional[Tuple[QImage, int]]:
        t0 = time.perf_counter()
        target_doc = None
        for doc in Krita.instance().documents():
            if document_stable_id(doc) == doc_id:
                target_doc = doc
                break
        if target_doc is None:
            return None

        w = int(target_doc.width())
        h = int(target_doc.height())
        if w <= 0 or h <= 0:
            return None

        color_model = str(target_doc.colorModel()).upper()
        color_depth = str(target_doc.colorDepth()).upper()
        use_full_projection = (
            color_model == "RGBA"
            and color_depth == "U8"
            and (self._max_dim == 0 or max(w, h) <= self._max_dim)
        )

        if use_full_projection:
            # Keep backing QByteArray alive until .copy() produces an owned QImage!
            raw_ba = target_doc.rootNode().projectionPixelData(0, 0, w, h)
            if len(raw_ba) != w * h * 4:
                return None
            wrapped = QImage(raw_ba, w, h, w * 4, IMAGE_FORMAT_ARGB32)
            owned = wrapped.copy()
            del raw_ba
        else:
            limit = self._max_dim if self._max_dim > 0 else 4096
            tw, th = _scaled_dimensions(w, h, limit)
            thumb = target_doc.thumbnail(tw, th)
            if thumb is None or thumb.isNull():
                return None
            owned = thumb.copy()

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return owned, elapsed_ms

    def sync_all_watched_now(self) -> None:
        if not self._watched_doc_ids:
            return
        for doc_id in list(self._watched_doc_ids):
            res = self.read_document_image(doc_id)
            if res is not None:
                img, elapsed_ms = res
                self.syncRequested.emit(doc_id, img, elapsed_ms)

    def eventFilter(self, _obj, event) -> bool:
        if self._auto_sync and self._watched_doc_ids:
            ev_type = event.type()
            if ev_type in (EVENT_MOUSE_RELEASE, EVENT_TABLET_RELEASE, EVENT_KEY_RELEASE):
                self._debounce_timer.start()
        return False

    def _on_debounce_fire(self) -> None:
        if not self._auto_sync or not self._watched_doc_ids:
            return
        # Guard: never read pixels while a mouse/pen button is held down mid-stroke.
        if QApplication.mouseButtons() != NO_BUTTON:
            return

        active = Krita.instance().activeDocument()
        if active is not None:
            active_id = document_stable_id(active)
            if active_id in self._watched_doc_ids:
                res = self.read_document_image(active_id)
                if res is not None:
                    img, elapsed_ms = res
                    self.syncRequested.emit(active_id, img, elapsed_ms)
                return

        self.sync_all_watched_now()
