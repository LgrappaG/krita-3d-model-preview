# SPDX-License-Identifier: GPL-3.0-or-later
"""Native in-Krita 3D Model Preview DockWidget with Objects, Materials, and Blendshapes."""

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

from krita import DockWidget, Krita

from .krita_sync import KritaSyncManager
from .mesh_data import (
    ObjectData,
    SceneData,
    compute_visible_material_counts,
    extract_material_uv_edges,
    load_model_via_helper,
)
from .presets import delete_model_preset, load_model_preset, save_model_preset
from .qt_compat import (
    HORIZONTAL_ORIENTATION,
    IMAGE_FORMAT_ARGB32,
    NO_FOCUS,
    PAINTER_ANTIALIASING,
    QApplication,
    QCheckBox,
    QColor,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QImage,
    QLabel,
    QLineEdit,
    QLineF,
    QPainter,
    QPen,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTabWidget,
    QThread,
    QTimer,
    QVBoxLayout,
    QWidget,
    VERTICAL_ORIENTATION,
    pyqtSignal,
    qimage_argb32_tight_bytes,
)
from .viewport_gl import ViewportGLWidget


class _ModelLoadWorker(QThread):
    loaded = pyqtSignal(str, object)
    failed = pyqtSignal(str)

    def __init__(self, path: str, parent=None) -> None:
        super().__init__(parent)
        self._path = path

    def run(self) -> None:
        try:
            scene = load_model_via_helper(self._path)
            self.loaded.emit(self._path, scene)
        except Exception as exc:
            self.failed.emit(str(exc))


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
    em_kind: str = "none"  # "none" | "krita" | "file"
    em_source: str = ""
    em_strength: float = 1.0


@dataclass
class _MaterialCardRefs:
    mat_id: int
    name_lower: str
    container: QWidget
    count_label: QLabel
    combo: QComboBox
    em_combo: QComboBox
    em_strength_combo: QComboBox
    double_sided_chk: QCheckBox
    alpha_clip_chk: QCheckBox


@dataclass
class _BlendShapeRowRefs:
    bs_index: int
    name_lower: str
    container: QWidget
    slider: QSlider
    pct_label: QLabel


class Krita3DViewerDocker(DockWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("3D Model Preview")

        self._scene: Optional[SceneData] = None
        self._obj_rows: Dict[int, _ObjectRowRefs] = {}
        self._mat_bindings: Dict[int, _MaterialBinding] = {}
        self._mat_cards: Dict[int, _MaterialCardRefs] = {}
        self._mat_images: Dict[int, QImage] = {}
        self._mat_em_images: Dict[int, QImage] = {}
        self._bs_rows: Dict[int, _BlendShapeRowRefs] = {}
        self._bs_weights_by_obj: Dict[int, Dict[int, float]] = {}
        self._populating_combos = False
        self._restoring_preset = False
        self._current_model_path = ""
        self._load_seq = 0
        self._active_workers: Set[_ModelLoadWorker] = set()

        self._preset_save_timer = QTimer(self)
        self._preset_save_timer.setSingleShot(True)
        self._preset_save_timer.timeout.connect(self._save_current_preset)

        self._sync = KritaSyncManager(parent=self, ignored_widget=self)
        self._sync.rectsBatchUpdated.connect(self._on_krita_rects_batch_updated)
        self._sync.syncFinished.connect(self._on_krita_sync_finished)
        self._sync.syncRequested.connect(self._on_krita_image_synced)
        self._sync.documentsChanged.connect(self._refresh_material_combos)

        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._on_app_quit)

        root = QWidget(self)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        # --- Top toolbar ---
        bar1 = QHBoxLayout()
        bar1.setSpacing(4)
        self._load_btn = QPushButton("Load Model")
        self._load_btn.setFocusPolicy(NO_FOCUS)
        self._load_btn.clicked.connect(self._on_open_model_dialog)

        self._shade_combo = QComboBox()
        self._shade_combo.setFocusPolicy(NO_FOCUS)
        self._shade_combo.setToolTip("Shading mode (Alt+Drag viewport to rotate light)")
        self._shade_combo.addItem("Unlit", 0)
        self._shade_combo.addItem("Toon (VRC)", 1)
        self._shade_combo.addItem("Lit", 2)
        self._shade_combo.addItem("Clay", 3)
        self._shade_combo.currentIndexChanged.connect(self._on_shade_changed)

        self._night_btn = QPushButton("Night")
        self._night_btn.setFocusPolicy(NO_FOCUS)
        self._night_btn.setCheckable(True)
        self._night_btn.setToolTip("Dim ambient light to preview emission glow")
        self._night_btn.toggled.connect(self._on_night_toggled)

        self._bg_combo = QComboBox()
        self._bg_combo.setFocusPolicy(NO_FOCUS)
        self._bg_combo.setToolTip("Viewport background tone")
        self._bg_combo.addItem("BG: Dark", "dark")
        self._bg_combo.addItem("BG: Gray", "gray")
        self._bg_combo.addItem("BG: Light", "light")
        self._bg_combo.currentIndexChanged.connect(self._on_bg_changed)

        self._wire_btn = QPushButton("Wire")
        self._wire_btn.setFocusPolicy(NO_FOCUS)
        self._wire_btn.setCheckable(True)
        self._wire_btn.toggled.connect(self._on_wire_toggled)

        self._grid_btn = QPushButton("Grid")
        self._grid_btn.setFocusPolicy(NO_FOCUS)
        self._grid_btn.setCheckable(True)
        self._grid_btn.setChecked(True)
        self._grid_btn.toggled.connect(self._on_grid_toggled)

        bar1.addWidget(self._load_btn)
        bar1.addWidget(self._shade_combo)
        bar1.addWidget(self._night_btn)
        bar1.addWidget(self._bg_combo)
        bar1.addWidget(self._wire_btn)
        bar1.addWidget(self._grid_btn)
        root_layout.addLayout(bar1)

        bar2 = QHBoxLayout()
        bar2.setSpacing(4)
        self._reset_btn = QPushButton("Reset")
        self._reset_btn.setFocusPolicy(NO_FOCUS)
        self._reset_btn.clicked.connect(self._on_reset_camera)

        self._panel_btn = QPushButton("Panel")
        self._panel_btn.setFocusPolicy(NO_FOCUS)
        self._panel_btn.setCheckable(True)
        self._panel_btn.setChecked(True)
        self._panel_btn.toggled.connect(self._on_toggle_panel)

        self._msaa_btn = QPushButton("MSAA")
        self._msaa_btn.setFocusPolicy(NO_FOCUS)
        self._msaa_btn.setCheckable(True)
        self._msaa_btn.setToolTip("Toggle 4x MSAA anti-aliasing")
        self._msaa_btn.toggled.connect(self._on_toggle_msaa)

        self._viewport_cap_combo = QComboBox()
        self._viewport_cap_combo.setFocusPolicy(NO_FOCUS)
        self._viewport_cap_combo.setToolTip("Viewport render resolution cap")
        self._viewport_cap_combo.addItem("VP: Native", "native")
        self._viewport_cap_combo.addItem("VP: 1080p", "1080p")
        self._viewport_cap_combo.addItem("VP: 720p", "720p")
        self._viewport_cap_combo.addItem("VP: 50%", "50%")
        self._viewport_cap_combo.currentIndexChanged.connect(self._on_viewport_cap_changed)

        self._tex_cap_combo = QComboBox()
        self._tex_cap_combo.setFocusPolicy(NO_FOCUS)
        self._tex_cap_combo.setToolTip("Max 3D texture resolution (lower saves VRAM)")
        self._tex_cap_combo.addItem("Tex: Native", 0)
        self._tex_cap_combo.addItem("Tex: 2K", 2048)
        self._tex_cap_combo.addItem("Tex: 1K", 1024)
        self._tex_cap_combo.currentIndexChanged.connect(self._on_tex_cap_changed)

        bar2.addWidget(self._reset_btn)
        bar2.addWidget(self._panel_btn)
        bar2.addWidget(self._msaa_btn)
        bar2.addWidget(self._viewport_cap_combo, 1)
        bar2.addWidget(self._tex_cap_combo, 1)
        root_layout.addLayout(bar2)

        # --- Vertical QSplitter: Viewport + Tabs ---
        self._splitter = QSplitter(VERTICAL_ORIENTATION)
        self._viewport = self._create_viewport(msaa_samples=0)
        self._sync.set_visibility_widget(self._viewport)
        self._splitter.addWidget(self._viewport)

        self._tabs = QTabWidget()
        self._tabs.setFocusPolicy(NO_FOCUS)
        self._tabs.addTab(self._build_objects_tab(), "Objects")
        self._tabs.addTab(self._build_materials_tab(), "Materials")
        self._tabs.addTab(self._build_blendshapes_tab(), "Blendshapes")
        self._splitter.addWidget(self._tabs)
        self._splitter.setStretchFactor(0, 3)
        self._splitter.setStretchFactor(1, 2)
        root_layout.addWidget(self._splitter, 1)

        # --- Bottom 1-line status bar ---
        self._status_label = QLabel("Ready · Drop .fbx / .glb / .obj or click 'Load Model'")
        self._status_label.setWordWrap(False)
        root_layout.addWidget(self._status_label)

        self.setWidget(root)

    def _create_viewport(self, msaa_samples: int) -> ViewportGLWidget:
        vp = ViewportGLWidget(self, msaa_samples=msaa_samples)
        vp.modelDropped.connect(self.load_model_from_path)
        vp.glError.connect(self._set_status_error)
        vp.visibilityChanged.connect(self._sync.on_visibility_changed)
        vp.lightChanged.connect(self._schedule_preset_save)
        vp.contextReinitialized.connect(self._on_viewport_context_reinitialized)
        return vp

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
        show_all_btn.setFocusPolicy(NO_FOCUS)
        show_all_btn.setToolTip("Show all hidden objects")
        show_all_btn.clicked.connect(self._on_show_all_objects)

        restore_btn = QPushButton("Restore")
        restore_btn.setFocusPolicy(NO_FOCUS)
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
        self._sync_mode_combo = QComboBox()
        self._sync_mode_combo.setFocusPolicy(NO_FOCUS)
        self._sync_mode_combo.setToolTip("Krita texture sync behavior")
        self._sync_mode_combo.addItem("Auto (Brush Rect)", (80, 250))
        self._sync_mode_combo.addItem("Relaxed (600ms)", (250, 600))
        self._sync_mode_combo.addItem("Manual Only", (0, 0))
        self._sync_mode_combo.currentIndexChanged.connect(self._on_sync_mode_changed)

        sync_now_btn = QPushButton("Sync Now")
        sync_now_btn.setFocusPolicy(NO_FOCUS)
        sync_now_btn.clicked.connect(lambda: self._sync.sync_all_watched_now(force=True))

        refresh_docs_btn = QPushButton("Refresh")
        refresh_docs_btn.setFocusPolicy(NO_FOCUS)
        refresh_docs_btn.setToolTip("Refresh open Krita documents")
        refresh_docs_btn.clicked.connect(self._refresh_material_combos)

        reset_preset_btn = QPushButton("Reset Preset")
        reset_preset_btn.setFocusPolicy(NO_FOCUS)
        reset_preset_btn.setToolTip("Delete saved preset for current model")
        reset_preset_btn.clicked.connect(self._on_reset_preset)

        top.addWidget(self._sync_mode_combo, 1)
        top.addWidget(sync_now_btn)
        top.addWidget(refresh_docs_btn)
        top.addWidget(reset_preset_btn)
        layout.addLayout(top)

        flt = QHBoxLayout()
        flt.setSpacing(4)
        self._mat_filter = QLineEdit()
        self._mat_filter.setPlaceholderText("Filter materials...")
        self._mat_filter.textChanged.connect(self._apply_material_filter)

        self._mat_visible_only_chk = QCheckBox("Visible Only")
        self._mat_visible_only_chk.setFocusPolicy(NO_FOCUS)
        self._mat_visible_only_chk.setChecked(True)
        self._mat_visible_only_chk.setToolTip("Show only materials used by checked objects in Objects tab")
        self._mat_visible_only_chk.toggled.connect(self._apply_material_filter)

        flt.addWidget(self._mat_filter, 1)
        flt.addWidget(self._mat_visible_only_chk)
        layout.addLayout(flt)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._mat_list_host = QWidget()
        self._mat_list_layout = QVBoxLayout(self._mat_list_host)
        self._mat_list_layout.setContentsMargins(2, 2, 2, 2)
        self._mat_list_layout.setSpacing(6)
        self._mat_empty_label = QLabel("No visible materials.")
        self._mat_empty_label.hide()
        self._mat_list_layout.addWidget(self._mat_empty_label)
        self._mat_list_layout.addStretch(1)
        scroll.setWidget(self._mat_list_host)
        layout.addWidget(scroll, 1)
        return tab

    def _build_blendshapes_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(4)
        self._bs_obj_combo = QComboBox()
        self._bs_obj_combo.setFocusPolicy(NO_FOCUS)
        self._bs_obj_combo.currentIndexChanged.connect(self._on_bs_object_changed)

        reset_all_btn = QPushButton("Reset All")
        reset_all_btn.setFocusPolicy(NO_FOCUS)
        reset_all_btn.clicked.connect(self._on_reset_all_blendshapes)

        top.addWidget(self._bs_obj_combo, 1)
        top.addWidget(reset_all_btn)
        layout.addLayout(top)

        flt = QHBoxLayout()
        flt.setSpacing(4)
        self._bs_filter = QLineEdit()
        self._bs_filter.setPlaceholderText("Filter blendshapes...")
        self._bs_filter.textChanged.connect(self._apply_blendshape_filter)

        self._bs_active_only_chk = QCheckBox("Active Only")
        self._bs_active_only_chk.setFocusPolicy(NO_FOCUS)
        self._bs_active_only_chk.toggled.connect(self._apply_blendshape_filter)

        flt.addWidget(self._bs_filter, 1)
        flt.addWidget(self._bs_active_only_chk)
        layout.addLayout(flt)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._bs_list_host = QWidget()
        self._bs_list_layout = QVBoxLayout(self._bs_list_host)
        self._bs_list_layout.setContentsMargins(2, 2, 2, 2)
        self._bs_list_layout.setSpacing(4)
        self._bs_empty_label = QLabel("No blendshapes on loaded model.")
        self._bs_list_layout.addWidget(self._bs_empty_label)
        self._bs_list_layout.addStretch(1)
        scroll.setWidget(self._bs_list_host)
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
        self._load_seq += 1
        seq = self._load_seq
        self._load_btn.setEnabled(False)
        self._set_status_info(f"Loading: {os.path.basename(path)}...")

        worker = _ModelLoadWorker(path, self)
        self._active_workers.add(worker)
        worker.loaded.connect(lambda model_path, scene, s=seq: self._on_model_loaded(s, model_path, scene))
        worker.failed.connect(lambda err, s=seq: self._on_model_load_failed(s, err))
        worker.finished.connect(lambda w=worker: self._on_worker_finished(w))
        worker.start()

    def _on_worker_finished(self, worker: _ModelLoadWorker) -> None:
        self._active_workers.discard(worker)
        worker.deleteLater()

    def _on_model_load_failed(self, seq: int, err: str) -> None:
        if seq != self._load_seq:
            return
        self._load_btn.setEnabled(True)
        self._set_status_error(f"Failed to load model: {err}")

    def _on_model_loaded(self, seq: int, model_path: str, scene: SceneData) -> None:
        if seq != self._load_seq:
            return
        self._load_btn.setEnabled(True)
        self._current_model_path = model_path
        self._scene = scene
        self._mat_images.clear()
        self._mat_em_images.clear()
        self._bs_weights_by_obj = {
            obj.id: {
                bs.index: bs.default_weight
                for bs in obj.blendshapes
                if abs(bs.default_weight) > 1e-6
            }
            for obj in scene.objects
        }
        self._viewport.set_scene(scene)
        self._rebuild_objects_list(scene)
        self._rebuild_materials_list(scene)
        preset_loaded = self._apply_saved_preset(scene)
        self._sync_visibility_dependent_tabs()
        self._update_watched_docs()

        total_tris = sum(o.triangle_count for o in scene.objects)
        total_bs = sum(len(o.blendshapes) for o in scene.objects)
        bs_part = f" · {total_bs} shapes" if total_bs > 0 else ""
        preset_part = " · preset" if preset_loaded else ""
        self._set_status_info(
            f"{scene.file_name} · {len(scene.objects)} objects · {len(scene.materials)} mats · {total_tris:,} tris{bs_part}{preset_part}"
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
            chk.setFocusPolicy(NO_FOCUS)
            chk.setChecked(True)
            chk.toggled.connect(
                lambda checked, oid=obj.id: self._on_object_visibility_toggled(oid, checked)
            )

            solo_btn = QPushButton("Solo")
            solo_btn.setFocusPolicy(NO_FOCUS)
            solo_btn.setMaximumWidth(42)
            solo_btn.clicked.connect(lambda _=False, oid=obj.id: self._on_solo_object(oid))

            rm_btn = QPushButton("×")
            rm_btn.setFocusPolicy(NO_FOCUS)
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

    def _get_visible_object_ids(self) -> Set[int]:
        return {
            oid
            for oid, row in self._obj_rows.items()
            if (not row.removed) and row.visible_chk.isChecked()
        }

    def _sync_visibility_dependent_tabs(self) -> None:
        self._apply_material_filter()
        if self._scene is not None:
            self._rebuild_blendshape_objects(self._scene, preserve_selection=True)

    def _on_object_visibility_toggled(self, obj_id: int, checked: bool) -> None:
        self._viewport.set_object_visible(obj_id, checked)
        self._sync_visibility_dependent_tabs()
        self._schedule_preset_save()

    def _on_solo_object(self, obj_id: int) -> None:
        self._viewport.set_solo_object(obj_id)
        for oid, row in self._obj_rows.items():
            if not row.removed:
                row.visible_chk.blockSignals(True)
                row.visible_chk.setChecked(oid == obj_id)
                row.visible_chk.blockSignals(False)
        self._sync_visibility_dependent_tabs()
        self._schedule_preset_save()

    def _on_remove_object(self, obj_id: int) -> None:
        self._viewport.set_object_removed(obj_id, True)
        row = self._obj_rows.get(obj_id)
        if row is not None:
            row.removed = True
            row.container.setVisible(False)
        self._sync_visibility_dependent_tabs()
        self._schedule_preset_save()

    def _on_show_all_objects(self) -> None:
        self._viewport.show_all_objects()
        for row in self._obj_rows.values():
            if not row.removed:
                row.visible_chk.blockSignals(True)
                row.visible_chk.setChecked(True)
                row.visible_chk.blockSignals(False)
        self._sync_visibility_dependent_tabs()
        self._schedule_preset_save()

    def _on_restore_all_objects(self) -> None:
        self._viewport.restore_all_objects()
        for row in self._obj_rows.values():
            row.removed = False
            row.visible_chk.blockSignals(True)
            row.visible_chk.setChecked(True)
            row.visible_chk.blockSignals(False)
        self._apply_object_filter(self._obj_filter.text())
        self._sync_visibility_dependent_tabs()
        self._schedule_preset_save()

    # --- Materials & Manual Texture Assignment ---

    def _rebuild_materials_list(self, scene: SceneData) -> None:
        self._clear_layout_items(self._mat_list_layout)
        self._mat_bindings.clear()
        self._mat_cards.clear()

        obj_count_by_mat: Dict[int, int] = {}
        for obj in scene.objects:
            for mid in obj.material_ids:
                obj_count_by_mat[mid] = obj_count_by_mat.get(mid, 0) + 1

        for mat in scene.materials:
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
            uv_btn = QPushButton("UV Layer")
            uv_btn.setFocusPolicy(NO_FOCUS)
            uv_btn.setMaximumWidth(68)
            uv_btn.setToolTip("Create a transparent UV wireframe paint layer in Krita")
            uv_btn.clicked.connect(lambda _=False, mid=mat.id: self._on_add_uv_layer(mid))
            hdr.addWidget(name_lbl, 1)
            hdr.addWidget(cnt_lbl)
            hdr.addWidget(uv_btn)
            card_layout.addLayout(hdr)

            src_row = QHBoxLayout()
            src_row.setSpacing(4)
            combo = QComboBox()
            combo.setFocusPolicy(NO_FOCUS)
            combo.currentIndexChanged.connect(
                lambda _idx, mid=mat.id: self._on_material_combo_changed(mid)
            )
            png_btn = QPushButton("PNG...")
            png_btn.setFocusPolicy(NO_FOCUS)
            png_btn.setMaximumWidth(56)
            png_btn.clicked.connect(lambda _=False, mid=mat.id: self._on_pick_texture_file(mid))
            src_row.addWidget(combo, 1)
            src_row.addWidget(png_btn)
            card_layout.addLayout(src_row)

            em_row = QHBoxLayout()
            em_row.setSpacing(4)
            em_lbl = QLabel("Em")
            em_lbl.setMinimumWidth(20)
            em_combo = QComboBox()
            em_combo.setFocusPolicy(NO_FOCUS)
            em_combo.setToolTip("Emission mask/color texture for Night mode")
            em_combo.currentIndexChanged.connect(
                lambda _idx, mid=mat.id: self._on_em_combo_changed(mid)
            )
            em_png_btn = QPushButton("PNG...")
            em_png_btn.setFocusPolicy(NO_FOCUS)
            em_png_btn.setMaximumWidth(56)
            em_png_btn.clicked.connect(lambda _=False, mid=mat.id: self._on_pick_emission_file(mid))
            em_strength_combo = QComboBox()
            em_strength_combo.setFocusPolicy(NO_FOCUS)
            em_strength_combo.setMaximumWidth(54)
            em_strength_combo.setToolTip("Emission glow intensity")
            for label, sval in (("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0), ("3x", 3.0)):
                em_strength_combo.addItem(label, sval)
            em_strength_combo.setCurrentIndex(1)
            em_strength_combo.currentIndexChanged.connect(
                lambda _idx, mid=mat.id: self._on_em_strength_changed(mid)
            )
            em_row.addWidget(em_lbl)
            em_row.addWidget(em_combo, 1)
            em_row.addWidget(em_png_btn)
            em_row.addWidget(em_strength_combo)
            card_layout.addLayout(em_row)

            flags_row = QHBoxLayout()
            ds_chk = QCheckBox("2-Sided")
            ds_chk.setFocusPolicy(NO_FOCUS)
            ac_chk = QCheckBox("Alpha Clip")
            ac_chk.setFocusPolicy(NO_FOCUS)
            ds_chk.toggled.connect(lambda _=False, mid=mat.id: self._on_material_flags_changed(mid))
            ac_chk.toggled.connect(lambda _=False, mid=mat.id: self._on_material_flags_changed(mid))
            flags_row.addWidget(ds_chk)
            flags_row.addWidget(ac_chk)
            flags_row.addStretch(1)
            card_layout.addLayout(flags_row)

            self._mat_list_layout.addWidget(card)
            self._mat_cards[mat.id] = _MaterialCardRefs(
                mat_id=mat.id,
                name_lower=mat.name.lower(),
                container=card,
                count_label=cnt_lbl,
                combo=combo,
                em_combo=em_combo,
                em_strength_combo=em_strength_combo,
                double_sided_chk=ds_chk,
                alpha_clip_chk=ac_chk,
            )

        self._mat_empty_label = QLabel("No visible materials.")
        self._mat_empty_label.hide()
        self._mat_list_layout.addWidget(self._mat_empty_label)
        self._mat_list_layout.addStretch(1)
        self._refresh_material_combos()
        self._apply_material_filter()

    def _apply_material_filter(self, *_args) -> None:
        if self._scene is None or not self._mat_cards:
            return
        visible_ids = self._get_visible_object_ids()
        vis_counts = compute_visible_material_counts(self._scene, visible_ids)
        q = self._mat_filter.text().strip().lower()
        visible_only = self._mat_visible_only_chk.isChecked()

        shown = 0
        for mat_id, card in self._mat_cards.items():
            vc = vis_counts.get(mat_id, 0)
            card.count_label.setText(
                "1 obj" if vc == 1 else f"{vc} objs" if vc > 0 else "hidden"
            )
            matches_q = (not q) or (q in card.name_lower)
            matches_vis = (not visible_only) or (vc > 0)
            show_card = matches_q and matches_vis
            card.container.setVisible(show_card)
            if show_card:
                shown += 1

        self._mat_empty_label.setVisible(shown == 0)

    def _populate_tex_combo(
        self,
        combo: QComboBox,
        open_docs: List[tuple],
        kind: str,
        source: str,
    ) -> None:
        combo.clear()
        combo.addItem("None", ("none", ""))
        for doc_id, doc_name, w, h in open_docs:
            combo.addItem(f"[Krita] {doc_name} ({w}x{h})", ("krita", doc_id))
        if kind == "file" and source:
            combo.addItem(
                f"[File] {os.path.basename(source)}",
                ("file", source),
            )

        target_data = (kind, source)
        selected_idx = 0
        for idx in range(combo.count()):
            if combo.itemData(idx) == target_data:
                selected_idx = idx
                break
        combo.setCurrentIndex(selected_idx)

    def _refresh_material_combos(self) -> None:
        if not self._mat_cards:
            return
        open_docs = self._sync.list_open_documents()
        self._populating_combos = True
        try:
            for mat_id, card in self._mat_cards.items():
                binding = self._mat_bindings.get(mat_id, _MaterialBinding(kind="none"))
                self._populate_tex_combo(card.combo, open_docs, binding.kind, binding.source)
                self._populate_tex_combo(
                    card.em_combo, open_docs, binding.em_kind, binding.em_source
                )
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
            self._mat_images.pop(mat_id, None)
            self._viewport.bind_material_to_doc(mat_id, None)
            self._viewport.set_material_image(mat_id, None)
        elif kind == "krita":
            self._mat_images.pop(mat_id, None)
            self._viewport.bind_material_to_doc(mat_id, source)
            self._sync.sync_doc_now(source, force=not self._viewport.has_doc_texture(source))
        elif kind == "file":
            self._viewport.bind_material_to_doc(mat_id, None)
            img = QImage(source)
            if not img.isNull():
                self._mat_images[mat_id] = img
                self._viewport.set_material_image(mat_id, img)
        self._schedule_preset_save()

    def _on_em_combo_changed(self, mat_id: int) -> None:
        if self._populating_combos:
            return
        card = self._mat_cards.get(mat_id)
        if card is None:
            return
        data = card.em_combo.currentData()
        if not isinstance(data, tuple) or len(data) != 2:
            return
        kind, source = str(data[0]), str(data[1])
        binding = self._mat_bindings.setdefault(mat_id, _MaterialBinding(kind="none"))
        binding.em_kind = kind
        binding.em_source = source
        self._update_watched_docs()

        if kind == "none":
            self._mat_em_images.pop(mat_id, None)
            self._viewport.bind_material_emission_doc(mat_id, None)
            self._viewport.set_material_emission_image(mat_id, None)
        elif kind == "krita":
            self._mat_em_images.pop(mat_id, None)
            self._viewport.bind_material_emission_doc(mat_id, source)
            self._sync.sync_doc_now(source, force=not self._viewport.has_doc_texture(source))
        elif kind == "file":
            self._viewport.bind_material_emission_doc(mat_id, None)
            img = QImage(source)
            if not img.isNull():
                self._mat_em_images[mat_id] = img
                self._viewport.set_material_emission_image(mat_id, img)
        self._schedule_preset_save()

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
        self._mat_images[mat_id] = img
        self._update_watched_docs()
        self._refresh_material_combos()
        self._viewport.bind_material_to_doc(mat_id, None)
        self._viewport.set_material_image(mat_id, img)
        self._set_status_info(f"File texture: {os.path.basename(path)} ({img.width()}x{img.height()})")
        self._schedule_preset_save()

    def _on_pick_emission_file(self, mat_id: int) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Emission Texture Image",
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
        binding.em_kind = "file"
        binding.em_source = path
        self._mat_em_images[mat_id] = img
        self._update_watched_docs()
        self._refresh_material_combos()
        self._viewport.bind_material_emission_doc(mat_id, None)
        self._viewport.set_material_emission_image(mat_id, img)
        self._set_status_info(f"Emission texture: {os.path.basename(path)} ({img.width()}x{img.height()})")
        self._schedule_preset_save()

    def _on_em_strength_changed(self, mat_id: int) -> None:
        card = self._mat_cards.get(mat_id)
        if card is None:
            return
        val = card.em_strength_combo.currentData()
        strength = float(val) if isinstance(val, (int, float)) else 1.0
        binding = self._mat_bindings.setdefault(mat_id, _MaterialBinding(kind="none"))
        binding.em_strength = strength
        self._viewport.set_material_emission_strength(mat_id, strength)
        self._schedule_preset_save()

    def _on_material_flags_changed(self, mat_id: int) -> None:
        card = self._mat_cards.get(mat_id)
        if card is None:
            return
        ds = card.double_sided_chk.isChecked()
        ac = card.alpha_clip_chk.isChecked()
        binding = self._mat_bindings.setdefault(mat_id, _MaterialBinding(kind="none"))
        binding.double_sided = ds
        binding.alpha_clip = ac
        self._viewport.set_material_flags(mat_id, ds, ac, binding.em_strength)
        self._schedule_preset_save()

    def _on_add_uv_layer(self, mat_id: int) -> None:
        if self._scene is None:
            return
        binding = self._mat_bindings.get(mat_id, _MaterialBinding(kind="none"))
        doc = None
        if binding.kind == "krita" and binding.source:
            doc = self._sync.find_document_by_id(binding.source)
        if doc is None:
            doc = Krita.instance().activeDocument()
        if doc is None:
            self._set_status_error("Open or bind a Krita document first to add a UV layer.")
            return

        doc_w = int(doc.width())
        doc_h = int(doc.height())
        if doc_w <= 0 or doc_h <= 0:
            return
        if str(doc.colorModel()).upper() != "RGBA" or str(doc.colorDepth()).upper() != "U8":
            self._set_status_error("UV Layer requires an 8-bit RGBA Krita document.")
            return

        excluded_ids = {
            row.obj_id
            for row in self._obj_rows.values()
            if row.removed or not row.visible_chk.isChecked()
        }
        edges = extract_material_uv_edges(self._scene, mat_id, removed_obj_ids=excluded_ids)
        if not edges:
            self._set_status_error("No UV wireframe edges found for this material.")
            return

        mat_name = next((m.name for m in self._scene.materials if m.id == mat_id), f"Mat {mat_id}")
        img = QImage(doc_w, doc_h, IMAGE_FORMAT_ARGB32)
        img.fill(QColor(0, 0, 0, 0))

        painter = QPainter(img)
        painter.setRenderHint(PAINTER_ANTIALIASING, True)
        pen = QPen(QColor(0, 220, 255, 220))
        pen.setWidthF(max(1.0, doc_w / 2048.0))
        painter.setPen(pen)

        lines = [
            QLineF(u0 * doc_w, (1.0 - v0) * doc_h, u1 * doc_w, (1.0 - v1) * doc_h)
            for u0, v0, u1, v1 in edges
        ]
        painter.drawLines(lines)
        painter.end()

        tight = qimage_argb32_tight_bytes(img)
        if len(tight) != doc_w * doc_h * 4:
            self._set_status_error("Failed to build UV layer pixel buffer.")
            return

        layer = doc.createNode(f"UV - {mat_name}", "paintlayer")
        doc.rootNode().addChildNode(layer, None)
        layer.setPixelData(tight, 0, 0, doc_w, doc_h)
        layer.setOpacity(180)
        doc.refreshProjection()
        self._set_status_info(f"Added 'UV - {mat_name}' ({len(edges):,} edges)")

    def _update_watched_docs(self) -> None:
        watched: Set[str] = set()
        for b in self._mat_bindings.values():
            if b.kind == "krita" and b.source:
                watched.add(b.source)
            if b.em_kind == "krita" and b.em_source:
                watched.add(b.em_source)
        self._sync.set_watched_doc_ids(watched)
        self._viewport.prune_unused_doc_textures(watched)

    def _on_krita_rects_batch_updated(
        self,
        doc_id: str,
        tex_w: int,
        tex_h: int,
        batch: object,
        is_bgra: bool,
    ) -> None:
        if isinstance(batch, list) and batch:
            self._viewport.update_doc_rects_batch(
                doc_id,
                tex_w,
                tex_h,
                batch,
                is_bgra=is_bgra,
                redraw=False,
            )

    def _on_krita_sync_finished(
        self,
        _doc_id: str,
        tex_w: int,
        tex_h: int,
        summary_label: str,
        elapsed_ms: int,
    ) -> None:
        if summary_label.startswith("0/"):
            return
        self._viewport.update()
        self._set_status_info(f"Sync: {tex_w}x{tex_h} ({summary_label}) · {elapsed_ms} ms")

    def _on_krita_image_synced(self, doc_id: str, image: QImage, elapsed_ms: int) -> None:
        updated_any = False
        for mat_id, binding in self._mat_bindings.items():
            if binding.kind == "krita" and binding.source == doc_id:
                self._mat_images[mat_id] = image
                self._viewport.set_material_image(mat_id, image)
                updated_any = True
            if binding.em_kind == "krita" and binding.em_source == doc_id:
                self._mat_em_images[mat_id] = image
                self._viewport.set_material_emission_image(mat_id, image)
                updated_any = True
        if updated_any:
            self._set_status_info(
                f"Sync: {image.width()}x{image.height()} · {elapsed_ms} ms"
            )

    # --- Per-Model Presets ---

    def _schedule_preset_save(self) -> None:
        if self._restoring_preset or self._scene is None or not self._current_model_path:
            return
        self._preset_save_timer.start(500)

    def _save_current_preset(self) -> None:
        if self._restoring_preset or self._scene is None or not self._current_model_path:
            return

        mat_name_by_id = {m.id: m.name for m in self._scene.materials}
        obj_name_by_id = {o.id: o.name for o in self._scene.objects}

        materials_data: Dict[str, Dict[str, Any]] = {}
        for mid, b in self._mat_bindings.items():
            mname = mat_name_by_id.get(mid)
            if not mname:
                continue
            materials_data[mname] = {
                "kind": b.kind,
                "source": b.source,
                "em_kind": b.em_kind,
                "em_source": b.em_source,
                "em_strength": b.em_strength,
                "double_sided": b.double_sided,
                "alpha_clip": b.alpha_clip,
            }

        hidden_objects: List[str] = []
        removed_objects: List[str] = []
        for oid, row in self._obj_rows.items():
            oname = obj_name_by_id.get(oid)
            if not oname:
                continue
            if row.removed:
                removed_objects.append(oname)
            elif not row.visible_chk.isChecked():
                hidden_objects.append(oname)

        blendshapes_data: Dict[str, Dict[str, float]] = {}
        for obj in self._scene.objects:
            weights = self._bs_weights_by_obj.get(obj.id, {})
            if not weights:
                continue
            bs_name_by_idx = {bs.index: bs.name for bs in obj.blendshapes}
            named_weights = {
                bs_name_by_idx[idx]: w
                for idx, w in weights.items()
                if idx in bs_name_by_idx and abs(w) > 1e-6
            }
            if named_weights:
                blendshapes_data[obj.name] = named_weights

        ly, lp = self._viewport.get_light_angles()
        shade_val = self._shade_combo.currentData()
        bg_val = self._bg_combo.currentData()
        data: Dict[str, Any] = {
            "version": 1,
            "materials": materials_data,
            "hidden_objects": hidden_objects,
            "removed_objects": removed_objects,
            "blendshapes": blendshapes_data,
            "lookdev": {
                "shade_mode": int(shade_val) if isinstance(shade_val, int) else 0,
                "night_mode": bool(self._night_btn.isChecked()),
                "bg_mode": str(bg_val) if isinstance(bg_val, str) else "dark",
                "wire": bool(self._wire_btn.isChecked()),
                "grid": bool(self._grid_btn.isChecked()),
                "light_yaw": ly,
                "light_pitch": lp,
            },
        }
        try:
            save_model_preset(self._current_model_path, data)
        except Exception:
            pass

    def _resolve_saved_doc_id(self, saved_source: str, open_docs: List[tuple]) -> Optional[str]:
        if not saved_source:
            return None
        for doc_id, _label, _w, _h in open_docs:
            if doc_id == saved_source:
                return doc_id
        saved_base = os.path.basename(saved_source).lower()
        if saved_base:
            for doc_id, label, _w, _h in open_docs:
                if os.path.basename(doc_id).lower() == saved_base or label.lower() == saved_base:
                    return doc_id
        return None

    def _apply_saved_preset(self, scene: SceneData) -> bool:
        if not self._current_model_path:
            return False
        data = load_model_preset(self._current_model_path)
        if not data:
            return False

        self._restoring_preset = True
        try:
            open_docs = self._sync.list_open_documents()

            hidden_set = set(str(x) for x in data.get("hidden_objects", []) if isinstance(x, str))
            removed_set = set(str(x) for x in data.get("removed_objects", []) if isinstance(x, str))
            for obj in scene.objects:
                row = self._obj_rows.get(obj.id)
                if row is None:
                    continue
                if obj.name in removed_set:
                    self._viewport.set_object_removed(obj.id, True)
                    row.removed = True
                    row.container.setVisible(False)
                elif obj.name in hidden_set:
                    self._viewport.set_object_visible(obj.id, False)
                    row.visible_chk.blockSignals(True)
                    row.visible_chk.setChecked(False)
                    row.visible_chk.blockSignals(False)

            mats_data = data.get("materials", {})
            if isinstance(mats_data, dict):
                self._populating_combos = True
                try:
                    for mat in scene.materials:
                        entry = mats_data.get(mat.name)
                        if not isinstance(entry, dict):
                            continue
                        binding = self._mat_bindings.setdefault(mat.id, _MaterialBinding(kind="none"))
                        card = self._mat_cards.get(mat.id)

                        ds = bool(entry.get("double_sided", False))
                        ac = bool(entry.get("alpha_clip", False))
                        em_str = float(entry.get("em_strength", 1.0))
                        binding.double_sided = ds
                        binding.alpha_clip = ac
                        binding.em_strength = em_str
                        self._viewport.set_material_flags(mat.id, ds, ac, em_str)

                        if card is not None:
                            card.double_sided_chk.blockSignals(True)
                            card.alpha_clip_chk.blockSignals(True)
                            card.double_sided_chk.setChecked(ds)
                            card.alpha_clip_chk.setChecked(ac)
                            card.double_sided_chk.blockSignals(False)
                            card.alpha_clip_chk.blockSignals(False)
                            for i in range(card.em_strength_combo.count()):
                                sv = card.em_strength_combo.itemData(i)
                                if isinstance(sv, (int, float)) and abs(float(sv) - em_str) < 0.05:
                                    card.em_strength_combo.blockSignals(True)
                                    card.em_strength_combo.setCurrentIndex(i)
                                    card.em_strength_combo.blockSignals(False)
                                    break

                        kind = str(entry.get("kind", "none"))
                        src = str(entry.get("source", ""))
                        if kind == "krita":
                            resolved = self._resolve_saved_doc_id(src, open_docs)
                            if resolved is not None:
                                binding.kind = "krita"
                                binding.source = resolved
                                self._viewport.bind_material_to_doc(mat.id, resolved)
                        elif kind == "file" and src and os.path.isfile(src):
                            img = QImage(src)
                            if not img.isNull():
                                binding.kind = "file"
                                binding.source = src
                                self._mat_images[mat.id] = img
                                self._viewport.set_material_image(mat.id, img)

                        em_kind = str(entry.get("em_kind", "none"))
                        em_src = str(entry.get("em_source", ""))
                        if em_kind == "krita":
                            resolved_em = self._resolve_saved_doc_id(em_src, open_docs)
                            if resolved_em is not None:
                                binding.em_kind = "krita"
                                binding.em_source = resolved_em
                                self._viewport.bind_material_emission_doc(mat.id, resolved_em)
                        elif em_kind == "file" and em_src and os.path.isfile(em_src):
                            em_img = QImage(em_src)
                            if not em_img.isNull():
                                binding.em_kind = "file"
                                binding.em_source = em_src
                                self._mat_em_images[mat.id] = em_img
                                self._viewport.set_material_emission_image(mat.id, em_img)
                finally:
                    self._populating_combos = False
                self._refresh_material_combos()

            bs_data = data.get("blendshapes", {})
            if isinstance(bs_data, dict):
                for obj in scene.objects:
                    named = bs_data.get(obj.name)
                    if not isinstance(named, dict):
                        continue
                    idx_by_name = {bs.name: bs.index for bs in obj.blendshapes}
                    weights = self._bs_weights_by_obj.setdefault(obj.id, {})
                    for bs_name, w_val in named.items():
                        bs_idx = idx_by_name.get(str(bs_name))
                        if bs_idx is None:
                            continue
                        w = max(0.0, min(1.0, float(w_val)))
                        if w > 1e-6:
                            weights[bs_idx] = w
                        else:
                            weights.pop(bs_idx, None)
                        self._viewport.set_blendshape_weight(obj.id, bs_idx, w)
                self._rebuild_blendshape_sliders()

            look = data.get("lookdev", {})
            if isinstance(look, dict):
                sm = int(look.get("shade_mode", 0))
                for i in range(self._shade_combo.count()):
                    if self._shade_combo.itemData(i) == sm:
                        self._shade_combo.blockSignals(True)
                        self._shade_combo.setCurrentIndex(i)
                        self._shade_combo.blockSignals(False)
                        self._viewport.set_shading_mode(sm)
                        break

                nm = bool(look.get("night_mode", False))
                self._night_btn.blockSignals(True)
                self._night_btn.setChecked(nm)
                self._night_btn.blockSignals(False)
                self._viewport.set_night_mode(nm)

                bg = str(look.get("bg_mode", "dark"))
                for i in range(self._bg_combo.count()):
                    if self._bg_combo.itemData(i) == bg:
                        self._bg_combo.blockSignals(True)
                        self._bg_combo.setCurrentIndex(i)
                        self._bg_combo.blockSignals(False)
                        self._viewport.set_bg_mode(bg)
                        break

                wire = bool(look.get("wire", False))
                self._wire_btn.blockSignals(True)
                self._wire_btn.setChecked(wire)
                self._wire_btn.blockSignals(False)
                self._viewport.set_show_wireframe(wire)

                grid = bool(look.get("grid", True))
                self._grid_btn.blockSignals(True)
                self._grid_btn.setChecked(grid)
                self._grid_btn.blockSignals(False)
                self._viewport.set_show_grid(grid)

                ly = float(look.get("light_yaw", 35.0))
                lp = float(look.get("light_pitch", 42.0))
                self._viewport.set_light_angles(ly, lp)

            self._update_watched_docs()
            self._sync.sync_all_watched_now(force=True)
            return True
        finally:
            self._restoring_preset = False

    def _on_reset_preset(self) -> None:
        if not self._current_model_path:
            self._set_status_info("No model loaded.")
            return
        self._preset_save_timer.stop()
        removed = delete_model_preset(self._current_model_path)
        self._set_status_info("Saved preset cleared." if removed else "No saved preset for this model.")

    # --- Blendshapes ---

    def _rebuild_blendshape_objects(
        self, scene: SceneData, preserve_selection: bool = False
    ) -> None:
        prev_obj_id = self._bs_obj_combo.currentData() if preserve_selection else None
        had_rows = bool(self._bs_rows)
        visible_ids = self._get_visible_object_ids()

        self._bs_obj_combo.blockSignals(True)
        self._bs_obj_combo.clear()
        selected_idx = 0
        for obj in scene.objects:
            if obj.blendshapes and obj.id in visible_ids:
                idx = self._bs_obj_combo.count()
                self._bs_obj_combo.addItem(f"{obj.name} ({len(obj.blendshapes)})", obj.id)
                if preserve_selection and obj.id == prev_obj_id:
                    selected_idx = idx
        if self._bs_obj_combo.count() > 0:
            self._bs_obj_combo.setCurrentIndex(selected_idx)
        self._bs_obj_combo.blockSignals(False)

        new_obj_id = self._bs_obj_combo.currentData()
        needs_slider_rebuild = (
            (not preserve_selection)
            or (new_obj_id != prev_obj_id)
            or (new_obj_id is None and had_rows)
            or (new_obj_id is not None and not had_rows)
        )
        if needs_slider_rebuild:
            self._rebuild_blendshape_sliders()

    def _get_selected_bs_object(self) -> Optional[ObjectData]:
        if self._scene is None or self._bs_obj_combo.count() == 0:
            return None
        obj_id = self._bs_obj_combo.currentData()
        for obj in self._scene.objects:
            if obj.id == obj_id:
                return obj
        return None

    def _on_bs_object_changed(self, _idx: int) -> None:
        self._rebuild_blendshape_sliders()

    def _rebuild_blendshape_sliders(self) -> None:
        self._clear_layout_items(self._bs_list_layout)
        self._bs_rows.clear()

        obj = self._get_selected_bs_object()
        if obj is None or not obj.blendshapes:
            msg = (
                "No blendshapes on visible objects."
                if self._scene is not None
                else "No blendshapes on loaded model."
            )
            lbl = QLabel(msg)
            self._bs_list_layout.addWidget(lbl)
            self._bs_list_layout.addStretch(1)
            return

        weights = self._bs_weights_by_obj.setdefault(obj.id, {})
        for bs in obj.blendshapes:
            row_w = QWidget()
            row = QHBoxLayout(row_w)
            row.setContentsMargins(2, 1, 2, 1)
            row.setSpacing(6)

            name_lbl = QLabel(bs.name)
            name_lbl.setMinimumWidth(95)
            name_lbl.setMaximumWidth(140)
            name_lbl.setToolTip(bs.name)

            pct_val = int(round(weights.get(bs.index, 0.0) * 100.0))
            slider = QSlider(HORIZONTAL_ORIENTATION)
            slider.setFocusPolicy(NO_FOCUS)
            slider.setRange(0, 100)
            slider.setValue(pct_val)

            pct_lbl = QLabel(f"{pct_val}%")
            pct_lbl.setMinimumWidth(36)

            slider.valueChanged.connect(
                lambda val, oid=obj.id, bidx=bs.index, pl=pct_lbl: self._on_bs_slider_changed(
                    oid, bidx, val, pl
                )
            )

            row.addWidget(name_lbl)
            row.addWidget(slider, 1)
            row.addWidget(pct_lbl)
            self._bs_list_layout.addWidget(row_w)

            self._bs_rows[bs.index] = _BlendShapeRowRefs(
                bs_index=bs.index,
                name_lower=bs.name.lower(),
                container=row_w,
                slider=slider,
                pct_label=pct_lbl,
            )

        self._bs_list_layout.addStretch(1)
        self._apply_blendshape_filter()

    def _on_bs_slider_changed(
        self, obj_id: int, bs_index: int, value: int, pct_label: QLabel
    ) -> None:
        pct_label.setText(f"{value}%")
        w = value / 100.0
        weights = self._bs_weights_by_obj.setdefault(obj_id, {})
        if value == 0:
            weights.pop(bs_index, None)
        else:
            weights[bs_index] = w
        self._viewport.set_blendshape_weight(obj_id, bs_index, w)
        if self._bs_active_only_chk.isChecked():
            self._apply_blendshape_filter()
        self._schedule_preset_save()

    def _on_reset_all_blendshapes(self) -> None:
        obj = self._get_selected_bs_object()
        if obj is None:
            return
        self._bs_weights_by_obj[obj.id] = {}
        for row in self._bs_rows.values():
            row.slider.blockSignals(True)
            row.slider.setValue(0)
            row.slider.blockSignals(False)
            row.pct_label.setText("0%")
        self._viewport.reset_object_blendshapes(obj.id)
        self._apply_blendshape_filter()
        self._schedule_preset_save()

    def _apply_blendshape_filter(self, *_args) -> None:
        q = self._bs_filter.text().strip().lower()
        active_only = self._bs_active_only_chk.isChecked()
        for row in self._bs_rows.values():
            matches_q = (not q) or (q in row.name_lower)
            matches_active = (not active_only) or (row.slider.value() > 0)
            row.container.setVisible(matches_q and matches_active)

    # --- Toolbar & Performance Controls ---

    def _on_shade_changed(self, idx: int) -> None:
        mode = self._shade_combo.itemData(idx)
        if isinstance(mode, int):
            self._viewport.set_shading_mode(mode)
            self._schedule_preset_save()

    def _on_night_toggled(self, checked: bool) -> None:
        self._viewport.set_night_mode(checked)
        self._schedule_preset_save()

    def _on_bg_changed(self, idx: int) -> None:
        mode = self._bg_combo.itemData(idx)
        if isinstance(mode, str):
            self._viewport.set_bg_mode(mode)
            self._schedule_preset_save()

    def _on_wire_toggled(self, checked: bool) -> None:
        self._viewport.set_show_wireframe(checked)
        self._schedule_preset_save()

    def _on_grid_toggled(self, checked: bool) -> None:
        self._viewport.set_show_grid(checked)
        self._schedule_preset_save()

    def _on_reset_camera(self) -> None:
        self._viewport.reset_camera()
        self._schedule_preset_save()

    def _on_toggle_panel(self, checked: bool) -> None:
        self._tabs.setVisible(checked)

    def _on_viewport_cap_changed(self, idx: int) -> None:
        val = self._viewport_cap_combo.itemData(idx)
        if isinstance(val, str):
            self._viewport.set_viewport_res_mode(val)

    def _on_tex_cap_changed(self, idx: int) -> None:
        val = self._tex_cap_combo.itemData(idx)
        if isinstance(val, int):
            self._sync.set_max_tex_dim(val)

    def _on_sync_mode_changed(self, idx: int) -> None:
        val = self._sync_mode_combo.itemData(idx)
        if isinstance(val, tuple) and len(val) == 2:
            brush_ms, strip_ms = int(val[0]), int(val[1])
            if brush_ms <= 0:
                self._sync.set_auto_sync(False)
            else:
                self._sync.set_auto_sync(True)
                self._sync.set_sync_delays(brush_ms, strip_ms)

    def _on_toggle_msaa(self, checked: bool) -> None:
        samples = 4 if checked else 0
        snap = self._viewport.export_snapshot()
        old_vp = self._viewport
        old_vp.cleanup_gl()

        new_vp = self._create_viewport(msaa_samples=samples)
        if self._scene is not None:
            new_vp.set_scene(self._scene)
            for mat_id, binding in self._mat_bindings.items():
                new_vp.set_material_flags(
                    mat_id, binding.double_sided, binding.alpha_clip, binding.em_strength
                )
                if binding.kind == "krita" and binding.source:
                    new_vp.bind_material_to_doc(mat_id, binding.source)
                if binding.em_kind == "krita" and binding.em_source:
                    new_vp.bind_material_emission_doc(mat_id, binding.em_source)
            for mat_id, img in self._mat_images.items():
                new_vp.set_material_image(mat_id, img)
            for mat_id, em_img in self._mat_em_images.items():
                new_vp.set_material_emission_image(mat_id, em_img)
        new_vp.restore_snapshot(snap)

        self._splitter.replaceWidget(0, new_vp)
        old_vp.setParent(None)
        old_vp.deleteLater()
        self._viewport = new_vp
        self._sync.set_visibility_widget(new_vp)

        QTimer.singleShot(50, lambda: self._sync.sync_all_watched_now(force=True))

    def _on_viewport_context_reinitialized(self) -> None:
        if self._scene is None:
            return
        for mat_id, binding in self._mat_bindings.items():
            self._viewport.set_material_flags(
                mat_id, binding.double_sided, binding.alpha_clip, binding.em_strength
            )
            if binding.kind == "krita" and binding.source:
                self._viewport.bind_material_to_doc(mat_id, binding.source)
            if binding.em_kind == "krita" and binding.em_source:
                self._viewport.bind_material_emission_doc(mat_id, binding.em_source)
        for mat_id, img in self._mat_images.items():
            self._viewport.set_material_image(mat_id, img)
        for mat_id, em_img in self._mat_em_images.items():
            self._viewport.set_material_emission_image(mat_id, em_img)
        QTimer.singleShot(50, lambda: self._sync.sync_all_watched_now(force=True))

    def _set_status_info(self, text: str) -> None:
        self._status_label.setStyleSheet("")
        self._status_label.setText(text)

    def _set_status_error(self, text: str) -> None:
        self._status_label.setStyleSheet("color: #f87171;")
        self._status_label.setText(text)

    def closeEvent(self, event) -> None:
        if self._preset_save_timer.isActive():
            self._preset_save_timer.stop()
            self._save_current_preset()
        # Closing a QDockWidget only hides it; keep GL & sync alive for reopen.
        self._sync.pause()
        super().closeEvent(event)

    def _on_app_quit(self) -> None:
        if self._preset_save_timer.isActive():
            self._preset_save_timer.stop()
            self._save_current_preset()
        self._load_seq += 1
        for worker in list(self._active_workers):
            worker.wait(2000)
        self._active_workers.clear()
        self._sync.shutdown()
        self._viewport.cleanup_gl()
