# SPDX-License-Identifier: GPL-3.0-or-later
"""Native in-Krita 3D Model Preview DockWidget."""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from krita import DockWidget

from .krita_sync import KritaSyncManager
from .mesh_data import SceneData, load_model_via_helper
from .qt_compat import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QImage,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    VERTICAL_ORIENTATION,
)
from .viewport_gl import ViewportGLWidget


@dataclass
class _ObjectRowRefs:
    obj_id: int
    name: str
    removed: bool
    container: QWidget
    visible_chk: QCheckBox


@dataclass
class _MaterialBinding:
    kind: str  # "none" | "krita" | "file"
    source: str = ""  # doc_id or file_path
    double_sided: bool = False
    alpha_clip: bool = False


@dataclass
class _MaterialCardRefs:
    mat_id: int
    combo: QComboBox
    double_sided_chk: QCheckBox
    alpha_clip_chk: QCheckBox


class Krita3DViewerDocker(DockWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("3D Model Preview")

        self._scene: Optional[SceneData] = None
        self._obj_rows: Dict[int, _ObjectRowRefs] = {}
        self._mat_bindings: Dict[int, _MaterialBinding] = {}
        self._mat_cards: Dict[int, _MaterialCardRefs] = {}
        self._populating_combos = False

        self._sync = KritaSyncManager(parent=self)
        self._sync.syncRequested.connect(self._on_krita_image_synced)
        self._sync.documentsChanged.connect(self._refresh_material_combos)

        root = QWidget(self)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        # --- Top toolbar ---
        bar1 = QHBoxLayout()
        bar1.setSpacing(4)
        self._load_btn = QPushButton("Load Model")
        self._load_btn.clicked.connect(self._on_open_model_dialog)

        self._shade_combo = QComboBox()
        self._shade_combo.addItem("Unlit", 0)
        self._shade_combo.addItem("Lit", 1)
        self._shade_combo.addItem("Clay", 2)
        self._shade_combo.currentIndexChanged.connect(self._on_shade_changed)

        self._wire_btn = QPushButton("Wire")
        self._wire_btn.setCheckable(True)
        self._wire_btn.toggled.connect(self._on_wire_toggled)

        self._grid_btn = QPushButton("Grid")
        self._grid_btn.setCheckable(True)
        self._grid_btn.setChecked(True)
        self._grid_btn.toggled.connect(self._on_grid_toggled)

        bar1.addWidget(self._load_btn)
        bar1.addWidget(self._shade_combo)
        bar1.addWidget(self._wire_btn)
        bar1.addWidget(self._grid_btn)
        root_layout.addLayout(bar1)

        bar2 = QHBoxLayout()
        bar2.setSpacing(4)
        self._reset_btn = QPushButton("Reset")
        self._reset_btn.clicked.connect(self._on_reset_camera)

        self._panel_btn = QPushButton("Panel")
        self._panel_btn.setCheckable(True)
        self._panel_btn.setChecked(True)
        self._panel_btn.toggled.connect(self._on_toggle_panel)

        self._quality_combo = QComboBox()
        self._quality_combo.addItem("2K Fast", 2048)
        self._quality_combo.addItem("4K Full", 0)
        self._quality_combo.currentIndexChanged.connect(self._on_quality_changed)

        bar2.addWidget(self._reset_btn)
        bar2.addWidget(self._panel_btn)
        bar2.addWidget(QLabel("Quality:"))
        bar2.addWidget(self._quality_combo, 1)
        root_layout.addLayout(bar2)

        # --- Vertical QSplitter: Viewport + Tabs ---
        self._splitter = QSplitter(VERTICAL_ORIENTATION)
        self._viewport = ViewportGLWidget(self)
        self._viewport.modelDropped.connect(self.load_model_from_path)
        self._viewport.glError.connect(self._set_status_error)
        self._splitter.addWidget(self._viewport)

        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_objects_tab(), "Objects")
        self._tabs.addTab(self._build_materials_tab(), "Materials")
        self._splitter.addWidget(self._tabs)
        self._splitter.setStretchFactor(0, 3)
        self._splitter.setStretchFactor(1, 2)
        root_layout.addWidget(self._splitter, 1)

        # --- Bottom 1-line status bar ---
        self._status_label = QLabel("Ready · Drop .fbx / .glb / .obj or click 'Load Model'")
        self._status_label.setWordWrap(False)
        root_layout.addWidget(self._status_label)

        self.setWidget(root)

    def _build_objects_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(4)
        self._obj_filter = QLineEdit()
        self._obj_filter.setPlaceholderText("Filter objects...")
        self._obj_filter.textChanged.connect(self._apply_object_filter)

        show_all_btn = QPushButton("Show All")
        show_all_btn.setToolTip("Show all hidden objects")
        show_all_btn.clicked.connect(self._on_show_all_objects)

        restore_btn = QPushButton("Restore")
        restore_btn.setToolTip("Restore all removed objects")
        restore_btn.clicked.connect(self._on_restore_all_objects)

        top.addWidget(self._obj_filter, 1)
        top.addWidget(show_all_btn)
        top.addWidget(restore_btn)
        layout.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._obj_list_host = QWidget()
        self._obj_list_layout = QVBoxLayout(self._obj_list_host)
        self._obj_list_layout.setContentsMargins(2, 2, 2, 2)
        self._obj_list_layout.setSpacing(3)
        self._obj_list_layout.addStretch(1)
        scroll.setWidget(self._obj_list_host)
        layout.addWidget(scroll, 1)
        return tab

    def _build_materials_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(4)
        self._auto_sync_chk = QCheckBox("Sync on pen release")
        self._auto_sync_chk.setChecked(True)
        self._auto_sync_chk.toggled.connect(self._sync.set_auto_sync)

        sync_now_btn = QPushButton("Sync Now")
        sync_now_btn.clicked.connect(self._sync.sync_all_watched_now)

        refresh_docs_btn = QPushButton("Refresh")
        refresh_docs_btn.setToolTip("Refresh open Krita documents")
        refresh_docs_btn.clicked.connect(self._refresh_material_combos)

        top.addWidget(self._auto_sync_chk, 1)
        top.addWidget(sync_now_btn)
        top.addWidget(refresh_docs_btn)
        layout.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._mat_list_host = QWidget()
        self._mat_list_layout = QVBoxLayout(self._mat_list_host)
        self._mat_list_layout.setContentsMargins(2, 2, 2, 2)
        self._mat_list_layout.setSpacing(6)
        self._mat_list_layout.addStretch(1)
        scroll.setWidget(self._mat_list_host)
        layout.addWidget(scroll, 1)
        return tab

    def canvasChanged(self, _canvas) -> None:
        self._refresh_material_combos()

    # --- Model loading ---

    def _on_open_model_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open 3D Model",
            "",
            "3D Models (*.fbx *.glb *.gltf *.obj)",
        )
        if path:
            self.load_model_from_path(path)

    def load_model_from_path(self, path: str) -> None:
        self._set_status_info(f"Loading: {os.path.basename(path)}...")
        try:
            scene = load_model_via_helper(path)
        except Exception as exc:
            self._set_status_error(f"Failed to load model: {exc}")
            return

        self._scene = scene
        self._viewport.set_scene(scene)
        self._rebuild_objects_list(scene)
        self._rebuild_materials_list(scene)
        self._update_watched_docs()

        total_tris = sum(o.triangle_count for o in scene.objects)
        self._set_status_info(
            f"{scene.file_name} · {len(scene.objects)} objects · {len(scene.materials)} mats · {total_tris:,} tris"
        )

    # --- Objects (Outliner) ---

    def _clear_layout_items(self, layout: QVBoxLayout) -> None:
        while layout.count() > 0:
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _rebuild_objects_list(self, scene: SceneData) -> None:
        self._clear_layout_items(self._obj_list_layout)
        self._obj_rows.clear()

        for obj in scene.objects:
            row_w = QWidget()
            row = QHBoxLayout(row_w)
            row.setContentsMargins(2, 1, 2, 1)
            row.setSpacing(4)

            chk = QCheckBox(f"{obj.name} ({obj.triangle_count:,})")
            chk.setChecked(True)
            chk.toggled.connect(
                lambda checked, oid=obj.id: self._viewport.set_object_visible(oid, checked)
            )

            solo_btn = QPushButton("Solo")
            solo_btn.setMaximumWidth(42)
            solo_btn.clicked.connect(lambda _=False, oid=obj.id: self._on_solo_object(oid))

            rm_btn = QPushButton("×")
            rm_btn.setMaximumWidth(26)
            rm_btn.setToolTip("Remove from scene")
            rm_btn.clicked.connect(lambda _=False, oid=obj.id: self._on_remove_object(oid))

            row.addWidget(chk, 1)
            row.addWidget(solo_btn)
            row.addWidget(rm_btn)
            self._obj_list_layout.addWidget(row_w)

            self._obj_rows[obj.id] = _ObjectRowRefs(
                obj_id=obj.id,
                name=obj.name.lower(),
                removed=False,
                container=row_w,
                visible_chk=chk,
            )

        self._obj_list_layout.addStretch(1)
        self._apply_object_filter(self._obj_filter.text())

    def _apply_object_filter(self, query: str) -> None:
        q = query.strip().lower()
        for row in self._obj_rows.values():
            matches = (not q) or (q in row.name)
            row.container.setVisible((not row.removed) and matches)

    def _on_solo_object(self, obj_id: int) -> None:
        self._viewport.set_solo_object(obj_id)
        for oid, row in self._obj_rows.items():
            if not row.removed:
                row.visible_chk.blockSignals(True)
                row.visible_chk.setChecked(oid == obj_id)
                row.visible_chk.blockSignals(False)

    def _on_remove_object(self, obj_id: int) -> None:
        self._viewport.set_object_removed(obj_id, True)
        row = self._obj_rows.get(obj_id)
        if row is not None:
            row.removed = True
            row.container.setVisible(False)

    def _on_show_all_objects(self) -> None:
        self._viewport.show_all_objects()
        for row in self._obj_rows.values():
            if not row.removed:
                row.visible_chk.blockSignals(True)
                row.visible_chk.setChecked(True)
                row.visible_chk.blockSignals(False)

    def _on_restore_all_objects(self) -> None:
        self._viewport.restore_all_objects()
        for row in self._obj_rows.values():
            row.removed = False
            row.visible_chk.blockSignals(True)
            row.visible_chk.setChecked(True)
            row.visible_chk.blockSignals(False)
        self._apply_object_filter(self._obj_filter.text())

    # --- Materials & Manual Texture Assignment (Zero auto-matching!) ---

    def _rebuild_materials_list(self, scene: SceneData) -> None:
        self._clear_layout_items(self._mat_list_layout)
        self._mat_bindings.clear()
        self._mat_cards.clear()

        obj_count_by_mat: Dict[int, int] = {}
        for obj in scene.objects:
            for mid in obj.material_ids:
                obj_count_by_mat[mid] = obj_count_by_mat.get(mid, 0) + 1

        for mat in scene.materials:
            # Explicit default: unbound ("none"). Never auto-match!
            self._mat_bindings[mat.id] = _MaterialBinding(kind="none")

            card = QFrame()
            card.setFrameShape(QFrame.Shape.StyledPanel if hasattr(QFrame, "Shape") else QFrame.StyledPanel)
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(6, 5, 6, 5)
            card_layout.setSpacing(4)

            hdr = QHBoxLayout()
            name_lbl = QLabel(f"<b>{mat.name}</b>")
            cnt = obj_count_by_mat.get(mat.id, 0)
            cnt_lbl = QLabel(f"{cnt} obj" if cnt == 1 else f"{cnt} objs")
            hdr.addWidget(name_lbl, 1)
            hdr.addWidget(cnt_lbl)
            card_layout.addLayout(hdr)

            src_row = QHBoxLayout()
            src_row.setSpacing(4)
            combo = QComboBox()
            combo.currentIndexChanged.connect(
                lambda _idx, mid=mat.id: self._on_material_combo_changed(mid)
            )
            png_btn = QPushButton("PNG...")
            png_btn.setMaximumWidth(56)
            png_btn.clicked.connect(lambda _=False, mid=mat.id: self._on_pick_texture_file(mid))
            src_row.addWidget(combo, 1)
            src_row.addWidget(png_btn)
            card_layout.addLayout(src_row)

            flags_row = QHBoxLayout()
            ds_chk = QCheckBox("2-Sided")
            ac_chk = QCheckBox("Alpha Clip")
            ds_chk.toggled.connect(lambda _=False, mid=mat.id: self._on_material_flags_changed(mid))
            ac_chk.toggled.connect(lambda _=False, mid=mat.id: self._on_material_flags_changed(mid))
            flags_row.addWidget(ds_chk)
            flags_row.addWidget(ac_chk)
            flags_row.addStretch(1)
            card_layout.addLayout(flags_row)

            self._mat_list_layout.addWidget(card)
            self._mat_cards[mat.id] = _MaterialCardRefs(
                mat_id=mat.id,
                combo=combo,
                double_sided_chk=ds_chk,
                alpha_clip_chk=ac_chk,
            )

        self._mat_list_layout.addStretch(1)
        self._refresh_material_combos()

    def _refresh_material_combos(self) -> None:
        if not self._mat_cards:
            return
        open_docs = self._sync.list_open_documents()
        self._populating_combos = True
        try:
            for mat_id, card in self._mat_cards.items():
                binding = self._mat_bindings.get(mat_id, _MaterialBinding(kind="none"))
                combo = card.combo
                combo.clear()
                combo.addItem("None", ("none", ""))
                for doc_id, doc_name, w, h in open_docs:
                    combo.addItem(f"[Krita] {doc_name} ({w}x{h})", ("krita", doc_id))
                if binding.kind == "file" and binding.source:
                    combo.addItem(
                        f"[File] {os.path.basename(binding.source)}",
                        ("file", binding.source),
                    )

                target_data = (binding.kind, binding.source)
                selected_idx = 0
                for idx in range(combo.count()):
                    if combo.itemData(idx) == target_data:
                        selected_idx = idx
                        break
                combo.setCurrentIndex(selected_idx)
        finally:
            self._populating_combos = False

    def _on_material_combo_changed(self, mat_id: int) -> None:
        if self._populating_combos:
            return
        card = self._mat_cards.get(mat_id)
        if card is None:
            return
        data = card.combo.currentData()
        if not isinstance(data, tuple) or len(data) != 2:
            return
        kind, source = str(data[0]), str(data[1])
        binding = self._mat_bindings.setdefault(mat_id, _MaterialBinding(kind="none"))
        binding.kind = kind
        binding.source = source
        self._update_watched_docs()

        if kind == "none":
            self._viewport.set_material_image(mat_id, None)
        elif kind == "krita":
            res = self._sync.read_document_image(source)
            if res is not None:
                img, elapsed_ms = res
                self._viewport.set_material_image(mat_id, img)
                self._set_status_info(f"Texture assigned ({img.width()}x{img.height()}) · {elapsed_ms} ms")
        elif kind == "file":
            img = QImage(source)
            if not img.isNull():
                self._viewport.set_material_image(mat_id, img)

    def _on_pick_texture_file(self, mat_id: int) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Texture Image",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tga)",
        )
        if not path:
            return
        img = QImage(path)
        if img.isNull():
            self._set_status_error(f"Failed to read image: {os.path.basename(path)}")
            return

        binding = self._mat_bindings.setdefault(mat_id, _MaterialBinding(kind="none"))
        binding.kind = "file"
        binding.source = path
        self._update_watched_docs()
        self._refresh_material_combos()
        self._viewport.set_material_image(mat_id, img)
        self._set_status_info(f"File texture: {os.path.basename(path)} ({img.width()}x{img.height()})")

    def _on_material_flags_changed(self, mat_id: int) -> None:
        card = self._mat_cards.get(mat_id)
        if card is None:
            return
        ds = card.double_sided_chk.isChecked()
        ac = card.alpha_clip_chk.isChecked()
        binding = self._mat_bindings.setdefault(mat_id, _MaterialBinding(kind="none"))
        binding.double_sided = ds
        binding.alpha_clip = ac
        self._viewport.set_material_flags(mat_id, ds, ac)

    def _update_watched_docs(self) -> None:
        watched: Set[str] = {
            b.source for b in self._mat_bindings.values() if b.kind == "krita" and b.source
        }
        self._sync.set_watched_doc_ids(watched)

    def _on_krita_image_synced(self, doc_id: str, image: QImage, elapsed_ms: int) -> None:
        updated_any = False
        for mat_id, binding in self._mat_bindings.items():
            if binding.kind == "krita" and binding.source == doc_id:
                self._viewport.set_material_image(mat_id, image)
                updated_any = True
        if updated_any:
            self._set_status_info(
                f"Sync: {image.width()}x{image.height()} · {elapsed_ms} ms"
            )

    # --- Toolbar actions ---

    def _on_shade_changed(self, idx: int) -> None:
        mode = self._shade_combo.itemData(idx)
        if isinstance(mode, int):
            self._viewport.set_shading_mode(mode)

    def _on_wire_toggled(self, checked: bool) -> None:
        self._viewport.set_show_wireframe(checked)

    def _on_grid_toggled(self, checked: bool) -> None:
        self._viewport.set_show_grid(checked)

    def _on_reset_camera(self) -> None:
        self._viewport.reset_camera()

    def _on_toggle_panel(self, checked: bool) -> None:
        self._tabs.setVisible(checked)

    def _on_quality_changed(self, idx: int) -> None:
        val = self._quality_combo.itemData(idx)
        if isinstance(val, int):
            self._sync.set_max_dim(val)
            self._sync.sync_all_watched_now()

    def _set_status_info(self, text: str) -> None:
        self._status_label.setStyleSheet("")
        self._status_label.setText(text)

    def _set_status_error(self, text: str) -> None:
        self._status_label.setStyleSheet("color: #f87171;")
        self._status_label.setText(text)

    def closeEvent(self, event) -> None:
        self._sync.shutdown()
        self._viewport.cleanup_gl()
        super().closeEvent(event)
