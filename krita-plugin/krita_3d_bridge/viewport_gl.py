# SPDX-License-Identifier: GPL-3.0-or-later
"""Optimized PyQt5/PyQt6 QOpenGLWidget 3D viewport with render scale, MSAA, and sparse blendshapes."""

from array import array
import ctypes
import math
import os
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .gl_backend import (
    GL_BACK,
    GL_BLEND,
    GL_CLAMP_TO_EDGE,
    GL_COLOR_BUFFER_BIT,
    GL_CULL_FACE,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_FRAMEBUFFER,
    GL_LEQUAL,
    GL_LINEAR,
    GL_LINES,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_POLYGON_OFFSET_FILL,
    GL_REPEAT,
    GL_RGBA,
    GL_SRC_ALPHA,
    GL_TEXTURE0,
    GL_TEXTURE1,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_TRIANGLES,
    GL_UNPACK_ALIGNMENT,
    GL_UNSIGNED_BYTE,
    GL_UNSIGNED_SHORT,
    GLDrawBackend,
    create_gl_backend,
    resolve_gl_pixel_data,
)
from .mesh_data import (
    SUPPORTED_MODEL_EXTS,
    SceneData,
    apply_sparse_blendshapes,
    build_wireframe_indices_u16,
    compute_viewport_target_size,
    unpack_morph_delta_entries,
)
from .qt_compat import (
    ALT_MODIFIER,
    EVENT_TABLET_MOVE,
    EVENT_TABLET_PRESS,
    EVENT_TABLET_RELEASE,
    FBO_COMBINED_DEPTH_STENCIL,
    GL_BUFFER_INDEX,
    GL_BUFFER_VERTEX,
    GL_FRAGMENT_SHADER,
    GL_TEX_LINEAR,
    GL_TEX_LINEAR_MIPMAP,
    GL_TEX_REPEAT,
    GL_USAGE_DYNAMIC_DRAW,
    GL_USAGE_STATIC_DRAW,
    GL_VERTEX_SHADER,
    LEFT_BUTTON,
    MIDDLE_BUTTON,
    NO_FOCUS,
    QApplication,
    QImage,
    QMatrix4x4,
    QOpenGLBuffer,
    QOpenGLContext,
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QOpenGLWidget,
    QPoint,
    QSurfaceFormat,
    QVector3D,
    QWidget,
    RIGHT_BUTTON,
    SHIFT_MODIFIER,
    pyqtSignal,
)


def _event_pos(event) -> QPoint:
    if hasattr(event, "position"):
        return event.position().toPoint()
    return event.pos()


def clear_dock_focus(widget: QWidget) -> None:
    """Clear focus only if a widget inside our own dock holds focus (e.g. a filter input).

    Never calls setFocus() on Krita's QMdiArea or canvas subwindows, preventing any
    possibility of Qt switching between open document tabs.
    """
    try:
        focused = QApplication.focusWidget()
        if focused is None:
            return
        dock: QWidget = widget
        parent = widget.parentWidget()
        while parent is not None:
            dock = parent
            if "dock" in parent.metaObject().className().lower():
                break
            parent = parent.parentWidget()
        if focused is dock or dock.isAncestorOf(focused):
            focused.clearFocus()
    except Exception:
        pass

GL_FLOAT = 0x1406
VERTEX_STRIDE = 32  # 8 * f32 (pos3 + normal3 + uv2)

MESH_VERTEX_SHADER = """
attribute vec3 a_pos;
attribute vec3 a_normal;
attribute vec2 a_uv;

uniform mat4 u_mvp;
uniform mat4 u_normalMat;

varying vec3 v_normal;
varying vec2 v_uv;

void main() {
    gl_Position = u_mvp * vec4(a_pos, 1.0);
    v_normal = normalize((u_normalMat * vec4(a_normal, 0.0)).xyz);
    // QOpenGLTexture(QImage) uploads top-left row 0 to GL t=0, so flip V from bottom-left mesh UVs.
    v_uv = vec2(a_uv.x, 1.0 - a_uv.y);
}
"""

MESH_FRAGMENT_SHADER = """
#ifdef GL_ES
precision mediump float;
#endif

uniform sampler2D u_tex;
uniform float u_hasTex;
uniform float u_swizzleBgra;
uniform sampler2D u_emTex;
uniform float u_hasEmTex;
uniform float u_emSwizzleBgra;
uniform float u_emStrength;
uniform float u_alphaClip;
uniform int u_shadeMode;
uniform float u_envLight;
uniform vec3 u_lightDir;
uniform vec3 u_viewDir;

varying vec3 v_normal;
varying vec2 v_uv;

void main() {
    vec4 rawTex = (u_hasTex > 0.5) ? texture2D(u_tex, v_uv) : vec4(0.76, 0.78, 0.82, 1.0);
    vec4 base = (u_hasTex > 0.5 && u_swizzleBgra > 0.5) ? rawTex.bgra : rawTex;
    if (u_alphaClip > 0.5 && base.a < 0.5) {
        discard;
    }

    vec3 n = normalize(v_normal);
    if (!gl_FrontFacing) {
        n = -n;
    }

    vec3 lDir = normalize(u_lightDir);
    vec3 finalRgb = base.rgb;
    if (u_shadeMode == 1) {
        float ndotl = dot(n, lDir);
        float ramp = smoothstep(-0.08, 0.14, ndotl);
        vec3 shadowTint = base.rgb * vec3(0.68, 0.65, 0.78);
        float ndotv = max(dot(n, normalize(u_viewDir)), 0.0);
        float rim = smoothstep(0.58, 0.92, 1.0 - ndotv) * (0.35 + 0.65 * max(ndotl, 0.0)) * 0.24;
        finalRgb = mix(shadowTint, base.rgb * 1.04, ramp) + vec3(rim);
    } else if (u_shadeMode == 2) {
        vec3 fillDir = normalize(vec3(-lDir.x, 0.35, -lDir.z));
        float keyL = max(dot(n, lDir), 0.0);
        float fillL = max(dot(n, fillDir), 0.0);
        float hemi = 0.5 + 0.5 * n.y;
        vec3 light = vec3(0.28, 0.30, 0.34) * hemi
                   + vec3(0.88, 0.85, 0.80) * keyL
                   + vec3(0.22, 0.28, 0.38) * fillL;
        finalRgb = base.rgb * clamp(light + vec3(0.22), 0.0, 1.35);
    } else if (u_shadeMode == 3) {
        float ndotl = max(dot(n, lDir), 0.0);
        float ndotv = max(dot(n, normalize(u_viewDir)), 0.0);
        float rim = pow(1.0 - ndotv, 2.5) * 0.28;
        float shade = 0.44 + ndotl * 0.56 + rim;
        finalRgb = vec3(0.76, 0.77, 0.80) * shade;
    }

    vec3 emRgb = vec3(0.0);
    if (u_hasEmTex > 0.5) {
        vec4 rawEm = texture2D(u_emTex, v_uv);
        vec4 em = (u_emSwizzleBgra > 0.5) ? rawEm.bgra : rawEm;
        emRgb = em.rgb * em.a * u_emStrength;
    }

    finalRgb = finalRgb * u_envLight + emRgb;
    gl_FragColor = vec4(finalRgb, base.a);
}
"""

LINE_VERTEX_SHADER = """
attribute vec3 a_pos;
uniform mat4 u_mvp;
void main() {
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

LINE_FRAGMENT_SHADER = """
#ifdef GL_ES
precision mediump float;
#endif
uniform vec4 u_color;
void main() {
    gl_FragColor = u_color;
}
"""

QUAD_VERTEX_SHADER = """
attribute vec2 a_pos;
attribute vec2 a_uv;
varying vec2 v_uv;
void main() {
    gl_Position = vec4(a_pos, 0.0, 1.0);
    v_uv = a_uv;
}
"""

QUAD_FRAGMENT_SHADER = """
#ifdef GL_ES
precision mediump float;
#endif
uniform sampler2D u_tex;
varying vec2 v_uv;
void main() {
    gl_FragColor = texture2D(u_tex, v_uv);
}
"""


@dataclass
class _ChunkGL:
    material_id: int
    index_count: int
    vbo: QOpenGLBuffer
    ibo: QOpenGLBuffer
    tri_index_bytes: bytes
    wire_index_bytes: bytes
    wire_ibo: Optional[QOpenGLBuffer] = None
    wire_index_count: int = 0
    base_floats: Optional[array] = None
    work_floats: Optional[array] = None
    dirty_indices: Set[int] = field(default_factory=set)
    morph_map: Dict[int, List[Tuple[int, float, float, float]]] = field(default_factory=dict)


@dataclass
class _ObjectGL:
    id: int
    name: str
    visible: bool
    removed: bool
    chunks: List[_ChunkGL]
    blendshape_weights: Dict[int, float] = field(default_factory=dict)


@dataclass
class _MaterialFlags:
    double_sided: bool = False
    alpha_clip: bool = False
    emission_strength: float = 1.0


@dataclass
class _RawTextureGL:
    tex_id: int
    width: int
    height: int
    is_bgra: bool


@dataclass
class ViewportSnapshot:
    yaw_deg: float
    pitch_deg: float
    distance: float
    target: QVector3D
    shade_mode: int
    night_mode: bool
    bg_mode: str
    light_yaw_deg: float
    light_pitch_deg: float
    show_wire: bool
    show_grid: bool
    viewport_res_mode: str
    object_visibility: Dict[int, bool]
    object_removed: Dict[int, bool]
    material_flags: Dict[int, Tuple[bool, bool, float]]
    blendshape_weights: Dict[int, Dict[int, float]]


class ViewportGLWidget(QOpenGLWidget):
    modelDropped = pyqtSignal(str)
    glError = pyqtSignal(str)
    visibilityChanged = pyqtSignal(bool)
    lightChanged = pyqtSignal()
    contextReinitialized = pyqtSignal()

    def __init__(self, parent=None, msaa_samples: int = 0) -> None:
        super().__init__(parent)
        if msaa_samples > 0:
            fmt = QSurfaceFormat(self.format())
            fmt.setSamples(msaa_samples)
            self.setFormat(fmt)

        self.setAcceptDrops(True)
        self.setFocusPolicy(NO_FOCUS)
        self.setMinimumHeight(200)

        self._gl: Optional[GLDrawBackend] = None
        self._mesh_prog: Optional[QOpenGLShaderProgram] = None
        self._line_prog: Optional[QOpenGLShaderProgram] = None
        self._quad_prog: Optional[QOpenGLShaderProgram] = None
        self._quad_vbo: Optional[QOpenGLBuffer] = None
        self._quad_ibo: Optional[QOpenGLBuffer] = None
        self._grid_vbo: Optional[QOpenGLBuffer] = None
        self._grid_ibo: Optional[QOpenGLBuffer] = None
        self._grid_vertex_count = 0
        self._scale_fbo: Optional[QOpenGLFramebufferObject] = None
        self._gl_ready = False
        self._had_gl_context = False
        self._bound_ctx: Optional[QOpenGLContext] = None

        self._objects: List[_ObjectGL] = []
        self._sorted_chunks: List[Tuple[_ObjectGL, _ChunkGL]] = []
        self._pending_scene: Optional[SceneData] = None
        self._last_scene: Optional[SceneData] = None
        self._pending_snapshot: Optional[ViewportSnapshot] = None
        self._textures: Dict[int, QOpenGLTexture] = {}
        self._raw_textures: Dict[int, _RawTextureGL] = {}
        self._doc_textures: Dict[str, _RawTextureGL] = {}
        self._mat_to_doc: Dict[int, str] = {}
        self._em_textures: Dict[int, QOpenGLTexture] = {}
        self._mat_to_em_doc: Dict[int, str] = {}
        self._pending_images: Dict[int, Optional[QImage]] = {}
        self._pending_em_images: Dict[int, Optional[QImage]] = {}
        self._material_flags: Dict[int, _MaterialFlags] = {}

        # View & performance state
        self._shade_mode = 0  # 0=unlit, 1=toon, 2=lit, 3=clay
        self._night_mode = False
        self._bg_mode = "dark"
        self._light_yaw_deg = 35.0
        self._light_pitch_deg = 42.0
        self._show_wire = False
        self._show_grid = True
        self._viewport_res_mode = "native"

        # Orbit camera
        self._yaw_deg = 25.0
        self._pitch_deg = 16.0
        self._distance = 3.2
        self._target = QVector3D(0.0, 0.9, 0.0)
        self._last_mouse_pos = QPoint()
        self._drag_mode = "none"

    def set_shading_mode(self, mode: int) -> None:
        self._shade_mode = mode
        self.update()

    def set_night_mode(self, enabled: bool) -> None:
        self._night_mode = bool(enabled)
        self.update()

    def set_bg_mode(self, mode: str) -> None:
        self._bg_mode = mode if mode in ("dark", "gray", "light") else "dark"
        self.update()

    def set_light_angles(self, yaw_deg: float, pitch_deg: float) -> None:
        self._light_yaw_deg = float(yaw_deg)
        self._light_pitch_deg = max(-80.0, min(85.0, float(pitch_deg)))
        self.update()

    def get_light_angles(self) -> Tuple[float, float]:
        return (self._light_yaw_deg, self._light_pitch_deg)

    def set_show_wireframe(self, enabled: bool) -> None:
        self._show_wire = enabled
        self.update()

    def set_show_grid(self, enabled: bool) -> None:
        self._show_grid = enabled
        self.update()

    def set_viewport_res_mode(self, mode: str) -> None:
        self._viewport_res_mode = mode
        self.update()

    def reset_camera(self) -> None:
        self._yaw_deg = 25.0
        self._pitch_deg = 16.0
        self._distance = 3.2
        self._target = QVector3D(0.0, 0.9, 0.0)
        self._light_yaw_deg = 35.0
        self._light_pitch_deg = 42.0
        self.update()

    def export_snapshot(self) -> ViewportSnapshot:
        return ViewportSnapshot(
            yaw_deg=self._yaw_deg,
            pitch_deg=self._pitch_deg,
            distance=self._distance,
            target=QVector3D(self._target),
            shade_mode=self._shade_mode,
            night_mode=self._night_mode,
            bg_mode=self._bg_mode,
            light_yaw_deg=self._light_yaw_deg,
            light_pitch_deg=self._light_pitch_deg,
            show_wire=self._show_wire,
            show_grid=self._show_grid,
            viewport_res_mode=self._viewport_res_mode,
            object_visibility={o.id: o.visible for o in self._objects},
            object_removed={o.id: o.removed for o in self._objects},
            material_flags={
                mid: (f.double_sided, f.alpha_clip, f.emission_strength)
                for mid, f in self._material_flags.items()
            },
            blendshape_weights={
                o.id: dict(o.blendshape_weights) for o in self._objects if o.blendshape_weights
            },
        )

    def restore_snapshot(self, snap: ViewportSnapshot) -> None:
        self._yaw_deg = snap.yaw_deg
        self._pitch_deg = snap.pitch_deg
        self._distance = snap.distance
        self._target = QVector3D(snap.target)
        self._shade_mode = snap.shade_mode
        self._night_mode = snap.night_mode
        self._bg_mode = snap.bg_mode
        self._light_yaw_deg = snap.light_yaw_deg
        self._light_pitch_deg = snap.light_pitch_deg
        self._show_wire = snap.show_wire
        self._show_grid = snap.show_grid
        self._viewport_res_mode = snap.viewport_res_mode

        if not self._gl_ready:
            self._pending_snapshot = snap
            return

        for mid, (ds, ac, em_str) in snap.material_flags.items():
            self._material_flags[mid] = _MaterialFlags(
                double_sided=ds, alpha_clip=ac, emission_strength=em_str
            )

        for obj in self._objects:
            if obj.id in snap.object_visibility:
                obj.visible = snap.object_visibility[obj.id]
            if obj.id in snap.object_removed:
                obj.removed = snap.object_removed[obj.id]
            weights = snap.blendshape_weights.get(obj.id)
            if weights:
                obj.blendshape_weights = dict(weights)
                self._apply_object_blendshapes(obj)

        self.update()

    def set_scene(self, scene: SceneData) -> None:
        self._last_scene = scene
        self._material_flags = {m.id: _MaterialFlags() for m in scene.materials}
        self._pending_images.clear()
        self._pending_em_images.clear()

        if not self._gl_ready:
            self._pending_scene = scene
            return

        self.makeCurrent()
        try:
            self._dispose_scene_gl()
            self._upload_scene_gl(scene)
        finally:
            self.doneCurrent()
        self.reset_camera()
        self.update()

    def set_object_visible(self, obj_id: int, visible: bool) -> None:
        for obj in self._objects:
            if obj.id == obj_id:
                obj.visible = visible
                break
        self.update()

    def set_object_removed(self, obj_id: int, removed: bool) -> None:
        for obj in self._objects:
            if obj.id == obj_id:
                obj.removed = removed
                if not removed:
                    obj.visible = True
                break
        self.update()

    def set_solo_object(self, obj_id: int) -> None:
        for obj in self._objects:
            if not obj.removed:
                obj.visible = obj.id == obj_id
        self.update()

    def show_all_objects(self) -> None:
        for obj in self._objects:
            if not obj.removed:
                obj.visible = True
        self.update()

    def restore_all_objects(self) -> None:
        for obj in self._objects:
            obj.removed = False
            obj.visible = True
        self.update()

    def set_material_flags(
        self,
        mat_id: int,
        double_sided: bool,
        alpha_clip: bool,
        emission_strength: Optional[float] = None,
    ) -> None:
        cur = self._material_flags.get(mat_id, _MaterialFlags())
        self._material_flags[mat_id] = _MaterialFlags(
            double_sided=double_sided,
            alpha_clip=alpha_clip,
            emission_strength=(
                max(0.0, float(emission_strength))
                if emission_strength is not None
                else cur.emission_strength
            ),
        )
        self.update()

    def set_material_emission_strength(self, mat_id: int, strength: float) -> None:
        cur = self._material_flags.get(mat_id, _MaterialFlags())
        cur.emission_strength = max(0.0, float(strength))
        self._material_flags[mat_id] = cur
        self.update()

    def bind_material_emission_doc(self, mat_id: int, doc_id: Optional[str]) -> None:
        if doc_id:
            self._mat_to_em_doc[mat_id] = doc_id
            self._pending_em_images.pop(mat_id, None)
            if self._gl_ready:
                self.makeCurrent()
                try:
                    old_em = self._em_textures.pop(mat_id, None)
                    if old_em is not None:
                        old_em.destroy()
                finally:
                    self.doneCurrent()
        else:
            self._mat_to_em_doc.pop(mat_id, None)
        self.update()

    def set_material_emission_image(self, mat_id: int, image: Optional[QImage]) -> None:
        self._mat_to_em_doc.pop(mat_id, None)
        if not self._gl_ready:
            self._pending_em_images[mat_id] = image.copy() if image is not None else None
            return
        self.makeCurrent()
        try:
            self._upload_emission_texture_gl(mat_id, image)
        finally:
            self.doneCurrent()
        self.update()

    def set_material_image(self, mat_id: int, image: Optional[QImage]) -> None:
        self._mat_to_doc.pop(mat_id, None)
        if not self._gl_ready:
            self._pending_images[mat_id] = image.copy() if image is not None else None
            return

        self.makeCurrent()
        try:
            self._delete_raw_texture_gl(mat_id)
            self._upload_material_texture_gl(mat_id, image)
        finally:
            self.doneCurrent()
        self.update()

    def has_doc_texture(self, doc_id: str) -> bool:
        return doc_id in self._doc_textures

    def bind_material_to_doc(self, mat_id: int, doc_id: Optional[str]) -> None:
        if doc_id:
            self._mat_to_doc[mat_id] = doc_id
            self._pending_images.pop(mat_id, None)
            if self._gl_ready:
                self.makeCurrent()
                try:
                    old_qtex = self._textures.pop(mat_id, None)
                    if old_qtex is not None:
                        old_qtex.destroy()
                    self._delete_raw_texture_gl(mat_id)
                finally:
                    self.doneCurrent()
        else:
            self._mat_to_doc.pop(mat_id, None)
        self.update()

    def prune_unused_doc_textures(self, active_doc_ids: Set[str]) -> None:
        stale = [k for k in self._doc_textures.keys() if k not in active_doc_ids]
        if not stale:
            return
        if not self._gl_ready or self._gl is None:
            for k in stale:
                self._doc_textures.pop(k, None)
            return
        self.makeCurrent()
        try:
            ids: List[int] = []
            for k in stale:
                tex = self._doc_textures.pop(k, None)
                if tex is not None:
                    ids.append(tex.tex_id)
            if ids:
                arr = (ctypes.c_uint * len(ids))(*ids)
                self._gl.glDeleteTextures(len(ids), arr)
        finally:
            self.doneCurrent()

    def update_doc_rects_batch(
        self,
        doc_id: str,
        tex_w: int,
        tex_h: int,
        rects: List[Tuple[int, int, int, int, object]],
        is_bgra: bool = True,
        redraw: bool = False,
    ) -> None:
        if (
            not self._gl_ready
            or self._gl is None
            or tex_w <= 0
            or tex_h <= 0
            or not rects
        ):
            return
        gl = self._gl
        self.makeCurrent()
        try:
            raw_tex = self._doc_textures.get(doc_id)
            if raw_tex is None or raw_tex.width != tex_w or raw_tex.height != tex_h:
                if raw_tex is not None:
                    arr = (ctypes.c_uint * 1)(raw_tex.tex_id)
                    gl.glDeleteTextures(1, arr)
                tid = ctypes.c_uint(0)
                gl.glGenTextures(1, ctypes.byref(tid))
                tex_id = int(tid.value)
                gl.glBindTexture(GL_TEXTURE_2D, tex_id)
                gl.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
                gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
                gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
                is_pot = (tex_w & (tex_w - 1)) == 0 and (tex_h & (tex_h - 1)) == 0
                wrap = GL_REPEAT if is_pot else GL_CLAMP_TO_EDGE
                gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap)
                gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap)
                gl.glTexImage2D(
                    GL_TEXTURE_2D,
                    0,
                    GL_RGBA,
                    tex_w,
                    tex_h,
                    0,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    None,
                )
                raw_tex = _RawTextureGL(
                    tex_id=tex_id, width=tex_w, height=tex_h, is_bgra=is_bgra
                )
                self._doc_textures[doc_id] = raw_tex
            else:
                raw_tex.is_bgra = is_bgra
                gl.glBindTexture(GL_TEXTURE_2D, raw_tex.tex_id)
                gl.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)

            for x, y, w, h, pixel_obj in rects:
                gl_ptr, _keep_alive = resolve_gl_pixel_data(pixel_obj, w, h)
                if gl_ptr is None:
                    continue
                gl.glTexSubImage2D(
                    GL_TEXTURE_2D,
                    0,
                    x,
                    y,
                    w,
                    h,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    gl_ptr,
                )

            gl.glPixelStorei(GL_UNPACK_ALIGNMENT, 4)
            gl.glBindTexture(GL_TEXTURE_2D, 0)
        finally:
            self.doneCurrent()

        if redraw:
            self.update()

    def update_material_rect(
        self,
        mat_id: int,
        tex_w: int,
        tex_h: int,
        x: int,
        y: int,
        w: int,
        h: int,
        raw_bytes: bytes,
        is_bgra: bool = True,
        redraw: bool = False,
    ) -> None:
        if (
            not self._gl_ready
            or self._gl is None
            or tex_w <= 0
            or tex_h <= 0
            or w <= 0
            or h <= 0
        ):
            return
        gl = self._gl
        self.makeCurrent()
        try:
            raw_tex = self._raw_textures.get(mat_id)
            if raw_tex is None or raw_tex.width != tex_w or raw_tex.height != tex_h:
                old_qtex = self._textures.pop(mat_id, None)
                if old_qtex is not None:
                    old_qtex.destroy()
                self._delete_raw_texture_gl(mat_id)

                tid = ctypes.c_uint(0)
                gl.glGenTextures(1, ctypes.byref(tid))
                tex_id = int(tid.value)
                gl.glBindTexture(GL_TEXTURE_2D, tex_id)
                gl.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
                gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
                gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
                is_pot = (tex_w & (tex_w - 1)) == 0 and (tex_h & (tex_h - 1)) == 0
                wrap = GL_REPEAT if is_pot else GL_CLAMP_TO_EDGE
                gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap)
                gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap)
                gl.glTexImage2D(
                    GL_TEXTURE_2D,
                    0,
                    GL_RGBA,
                    tex_w,
                    tex_h,
                    0,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    None,
                )
                raw_tex = _RawTextureGL(
                    tex_id=tex_id, width=tex_w, height=tex_h, is_bgra=is_bgra
                )
                self._raw_textures[mat_id] = raw_tex
            else:
                raw_tex.is_bgra = is_bgra
                gl.glBindTexture(GL_TEXTURE_2D, raw_tex.tex_id)
                gl.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)

            gl.glTexSubImage2D(
                GL_TEXTURE_2D,
                0,
                x,
                y,
                w,
                h,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                raw_bytes,
            )
            gl.glPixelStorei(GL_UNPACK_ALIGNMENT, 4)
            gl.glBindTexture(GL_TEXTURE_2D, 0)
        finally:
            self.doneCurrent()

        if redraw:
            self.update()

    def set_blendshape_weight(self, obj_id: int, bs_index: int, weight: float) -> None:
        for obj in self._objects:
            if obj.id == obj_id:
                if abs(weight) <= 1e-6:
                    obj.blendshape_weights.pop(bs_index, None)
                else:
                    obj.blendshape_weights[bs_index] = max(0.0, min(1.0, float(weight)))
                self._apply_object_blendshapes(obj)
                self.update()
                return

    def reset_object_blendshapes(self, obj_id: int) -> None:
        for obj in self._objects:
            if obj.id == obj_id:
                obj.blendshape_weights.clear()
                self._apply_object_blendshapes(obj)
                self.update()
                return

    def _apply_object_blendshapes(self, obj: _ObjectGL) -> None:
        if not self._gl_ready:
            return
        self.makeCurrent()
        try:
            for ch in obj.chunks:
                if ch.base_floats is None or ch.work_floats is None:
                    continue
                if not ch.dirty_indices and not any(
                    bs_idx in ch.morph_map for bs_idx in obj.blendshape_weights
                ):
                    continue
                vert_range = apply_sparse_blendshapes(
                    ch.base_floats,
                    ch.work_floats,
                    ch.dirty_indices,
                    ch.morph_map,
                    obj.blendshape_weights,
                )
                if vert_range is None:
                    continue
                min_v, max_v = vert_range
                start_f = min_v * 8
                end_f = (max_v + 1) * 8
                raw_slice = ch.work_floats[start_f:end_f].tobytes()
                byte_offset = min_v * VERTEX_STRIDE
                ch.vbo.bind()
                ch.vbo.write(byte_offset, raw_slice, len(raw_slice))
                ch.vbo.release()
        finally:
            self.doneCurrent()

    def _on_context_about_to_be_destroyed(self) -> None:
        if self._objects and self._pending_snapshot is None:
            self._pending_snapshot = self.export_snapshot()
        self.cleanup_gl(preserve_bindings=True)

    def cleanup_gl(self, preserve_bindings: bool = False) -> None:
        if not self._gl_ready:
            return
        ctx = self.context()
        made_current = False
        if ctx is not None and ctx.isValid():
            try:
                self.makeCurrent()
                made_current = True
            except Exception:
                made_current = False
        try:
            if made_current:
                self._dispose_scene_gl(preserve_bindings=preserve_bindings)
                if self._scale_fbo is not None:
                    self._scale_fbo = None
                for buf in (self._grid_vbo, self._grid_ibo, self._quad_vbo, self._quad_ibo):
                    if buf is not None:
                        buf.destroy()
            else:
                self._textures.clear()
                self._em_textures.clear()
                self._raw_textures.clear()
                self._doc_textures.clear()
                if not preserve_bindings:
                    self._mat_to_doc.clear()
                    self._mat_to_em_doc.clear()
                self._objects.clear()
                self._sorted_chunks.clear()
                self._scale_fbo = None
            self._grid_vbo = None
            self._grid_ibo = None
            self._quad_vbo = None
            self._quad_ibo = None
            self._mesh_prog = None
            self._line_prog = None
            self._quad_prog = None
        finally:
            if made_current:
                try:
                    self.doneCurrent()
                except Exception:
                    pass
        self._gl_ready = False

    # --- QOpenGLWidget overrides ---

    def initializeGL(self) -> None:
        ctx = QOpenGLContext.currentContext()
        if ctx is not None and ctx is not self._bound_ctx:
            self._bound_ctx = ctx
            try:
                ctx.aboutToBeDestroyed.connect(self._on_context_about_to_be_destroyed)
            except Exception:
                pass
        is_gles = ctx.isOpenGLES() if ctx is not None else True
        try:
            self._gl = create_gl_backend(is_gles=is_gles)
        except Exception as exc:
            self.glError.emit(f"OpenGL backend error: {exc}")
            return

        mesh_prog = QOpenGLShaderProgram(self)
        if not mesh_prog.addShaderFromSourceCode(GL_VERTEX_SHADER, MESH_VERTEX_SHADER):
            self.glError.emit(f"Vertex shader error: {mesh_prog.log()}")
            return
        if not mesh_prog.addShaderFromSourceCode(GL_FRAGMENT_SHADER, MESH_FRAGMENT_SHADER):
            self.glError.emit(f"Fragment shader error: {mesh_prog.log()}")
            return
        mesh_prog.bindAttributeLocation("a_pos", 0)
        mesh_prog.bindAttributeLocation("a_normal", 1)
        mesh_prog.bindAttributeLocation("a_uv", 2)
        if not mesh_prog.link():
            self.glError.emit(f"Mesh shader link error: {mesh_prog.log()}")
            return

        line_prog = QOpenGLShaderProgram(self)
        if not line_prog.addShaderFromSourceCode(GL_VERTEX_SHADER, LINE_VERTEX_SHADER):
            self.glError.emit(f"Line vertex shader error: {line_prog.log()}")
            return
        if not line_prog.addShaderFromSourceCode(GL_FRAGMENT_SHADER, LINE_FRAGMENT_SHADER):
            self.glError.emit(f"Line fragment shader error: {line_prog.log()}")
            return
        line_prog.bindAttributeLocation("a_pos", 0)
        if not line_prog.link():
            self.glError.emit(f"Line shader link error: {line_prog.log()}")
            return

        quad_prog = QOpenGLShaderProgram(self)
        if not quad_prog.addShaderFromSourceCode(GL_VERTEX_SHADER, QUAD_VERTEX_SHADER):
            self.glError.emit(f"Quad vertex shader error: {quad_prog.log()}")
            return
        if not quad_prog.addShaderFromSourceCode(GL_FRAGMENT_SHADER, QUAD_FRAGMENT_SHADER):
            self.glError.emit(f"Quad fragment shader error: {quad_prog.log()}")
            return
        quad_prog.bindAttributeLocation("a_pos", 0)
        quad_prog.bindAttributeLocation("a_uv", 1)
        if not quad_prog.link():
            self.glError.emit(f"Quad shader link error: {quad_prog.log()}")
            return

        self._mesh_prog = mesh_prog
        self._line_prog = line_prog
        self._quad_prog = quad_prog
        self._init_grid_vbo()
        self._init_quad_vbo()
        self._gl_ready = True
        was_recreated = self._had_gl_context
        self._had_gl_context = True

        if self._pending_scene is not None:
            scene = self._pending_scene
            self._pending_scene = None
            self._upload_scene_gl(scene)
        elif self._last_scene is not None:
            self._upload_scene_gl(self._last_scene)

        if self._pending_snapshot is not None:
            snap = self._pending_snapshot
            self._pending_snapshot = None
            self.restore_snapshot(snap)

        if self._pending_images:
            pending = dict(self._pending_images)
            self._pending_images.clear()
            for mat_id, img in pending.items():
                self._upload_material_texture_gl(mat_id, img)

        if self._pending_em_images:
            pending_em = dict(self._pending_em_images)
            self._pending_em_images.clear()
            for mat_id, img in pending_em.items():
                self._upload_emission_texture_gl(mat_id, img)

        if was_recreated:
            self.contextReinitialized.emit()

    def resizeGL(self, w: int, h: int) -> None:
        if self._gl is None:
            return
        dpr = self.devicePixelRatioF()
        self._gl.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def paintGL(self) -> None:
        gl = self._gl
        if gl is None or self._mesh_prog is None or self._line_prog is None:
            return

        dpr = self.devicePixelRatioF()
        full_w = max(1, int(self.width() * dpr))
        full_h = max(1, int(self.height() * dpr))

        sw, sh = compute_viewport_target_size(full_w, full_h, self._viewport_res_mode)
        if self._drag_mode != "none" and self._viewport_res_mode in ("native", "1080p"):
            sw = max(1, int(sw * 0.75))
            sh = max(1, int(sh * 0.75))
        use_fbo = (sw != full_w or sh != full_h) and self._quad_prog is not None
        if use_fbo:
            if (
                self._scale_fbo is None
                or self._scale_fbo.width() != sw
                or self._scale_fbo.height() != sh
            ):
                fmt = QOpenGLFramebufferObjectFormat()
                fmt.setAttachment(FBO_COMBINED_DEPTH_STENCIL)
                self._scale_fbo = QOpenGLFramebufferObject(sw, sh, fmt)

            if self._scale_fbo.isValid():
                self._scale_fbo.bind()
                gl.glViewport(0, 0, sw, sh)
                self._render_scene_pass(gl, sw, sh)
                self._scale_fbo.release()

                # Restore QOpenGLWidget's own default FBO before blitting the scaled texture.
                if gl.glBindFramebuffer is not None:
                    gl.glBindFramebuffer(GL_FRAMEBUFFER, self.defaultFramebufferObject())
                gl.glViewport(0, 0, full_w, full_h)
                self._blit_fbo_quad(gl, self._scale_fbo.texture())
                return

        gl.glViewport(0, 0, full_w, full_h)
        self._render_scene_pass(gl, full_w, full_h)

    def _render_scene_pass(self, gl: GLDrawBackend, vp_w: int, vp_h: int) -> None:
        if self._night_mode:
            gl.glClearColor(0.03, 0.035, 0.05, 1.0)
        elif self._bg_mode == "gray":
            gl.glClearColor(0.36, 0.38, 0.42, 1.0)
        elif self._bg_mode == "light":
            gl.glClearColor(0.84, 0.86, 0.89, 1.0)
        else:
            gl.glClearColor(0.11, 0.12, 0.15, 1.0)
        gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        gl.glEnable(GL_DEPTH_TEST)
        gl.glDepthFunc(GL_LEQUAL)

        aspect = max(1, vp_w) / float(max(1, vp_h))
        proj = QMatrix4x4()
        proj.perspective(42.0, aspect, 0.05, 80.0)

        yaw = math.radians(self._yaw_deg)
        pitch = math.radians(self._pitch_deg)
        cam_x = self._target.x() + self._distance * math.cos(pitch) * math.sin(yaw)
        cam_y = self._target.y() + self._distance * math.sin(pitch)
        cam_z = self._target.z() + self._distance * math.cos(pitch) * math.cos(yaw)
        eye = QVector3D(cam_x, cam_y, cam_z)

        view = QMatrix4x4()
        view.lookAt(eye, self._target, QVector3D(0.0, 1.0, 0.0))
        mvp = proj * view
        normal_mat = QMatrix4x4()
        view_dir = (eye - self._target).normalized()

        ly = math.radians(self._light_yaw_deg)
        lp = math.radians(self._light_pitch_deg)
        light_dir = QVector3D(
            math.cos(lp) * math.sin(ly),
            math.sin(lp),
            math.cos(lp) * math.cos(ly),
        ).normalized()

        if self._show_grid and self._grid_vbo is not None:
            self._draw_grid(gl, mvp)

        if not self._sorted_chunks:
            return

        # Solid/alpha-clip pass: disable GL_BLEND to avoid blending overhead on opaque meshes.
        gl.glDisable(GL_BLEND)

        prog = self._mesh_prog
        assert prog is not None
        prog.bind()
        prog.setUniformValue("u_mvp", mvp)
        prog.setUniformValue("u_normalMat", normal_mat)
        prog.setUniformValue("u_shadeMode", self._shade_mode)
        prog.setUniformValue("u_envLight", 0.16 if self._night_mode else 1.0)
        prog.setUniformValue("u_lightDir", light_dir)
        prog.setUniformValue("u_viewDir", view_dir)
        prog.setUniformValue("u_tex", 0)
        prog.setUniformValue("u_emTex", 1)
        prog.enableAttributeArray(0)
        prog.enableAttributeArray(1)
        prog.enableAttributeArray(2)

        prev_mat_id = -1
        for obj, ch in self._sorted_chunks:
            if obj.removed or not obj.visible:
                continue

            if ch.material_id != prev_mat_id:
                prev_mat_id = ch.material_id
                flags = self._material_flags.get(ch.material_id, _MaterialFlags())
                if flags.double_sided:
                    gl.glDisable(GL_CULL_FACE)
                else:
                    gl.glEnable(GL_CULL_FACE)
                    gl.glCullFace(GL_BACK)

                if gl.glActiveTexture is not None:
                    gl.glActiveTexture(GL_TEXTURE0)
                doc_id = self._mat_to_doc.get(ch.material_id)
                raw_tex = (
                    self._doc_textures.get(doc_id)
                    if doc_id is not None
                    else self._raw_textures.get(ch.material_id)
                )
                if raw_tex is not None:
                    gl.glBindTexture(GL_TEXTURE_2D, raw_tex.tex_id)
                    prog.setUniformValue("u_hasTex", 1.0)
                    prog.setUniformValue("u_swizzleBgra", 1.0 if raw_tex.is_bgra else 0.0)
                else:
                    tex = self._textures.get(ch.material_id)
                    if tex is not None:
                        gl.glBindTexture(GL_TEXTURE_2D, tex.textureId())
                        prog.setUniformValue("u_hasTex", 1.0)
                        prog.setUniformValue("u_swizzleBgra", 0.0)
                    else:
                        gl.glBindTexture(GL_TEXTURE_2D, 0)
                        prog.setUniformValue("u_hasTex", 0.0)
                        prog.setUniformValue("u_swizzleBgra", 0.0)

                if gl.glActiveTexture is not None:
                    gl.glActiveTexture(GL_TEXTURE1)
                em_doc_id = self._mat_to_em_doc.get(ch.material_id)
                em_raw = self._doc_textures.get(em_doc_id) if em_doc_id is not None else None
                if em_raw is not None:
                    gl.glBindTexture(GL_TEXTURE_2D, em_raw.tex_id)
                    prog.setUniformValue("u_hasEmTex", 1.0)
                    prog.setUniformValue("u_emSwizzleBgra", 1.0 if em_raw.is_bgra else 0.0)
                else:
                    em_tex = self._em_textures.get(ch.material_id)
                    if em_tex is not None:
                        gl.glBindTexture(GL_TEXTURE_2D, em_tex.textureId())
                        prog.setUniformValue("u_hasEmTex", 1.0)
                        prog.setUniformValue("u_emSwizzleBgra", 0.0)
                    else:
                        gl.glBindTexture(GL_TEXTURE_2D, 0)
                        prog.setUniformValue("u_hasEmTex", 0.0)
                        prog.setUniformValue("u_emSwizzleBgra", 0.0)

                prog.setUniformValue("u_emStrength", flags.emission_strength)
                prog.setUniformValue("u_alphaClip", 1.0 if flags.alpha_clip else 0.0)

            ch.vbo.bind()
            ch.ibo.bind()
            prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, VERTEX_STRIDE)
            prog.setAttributeBuffer(1, GL_FLOAT, 12, 3, VERTEX_STRIDE)
            prog.setAttributeBuffer(2, GL_FLOAT, 24, 2, VERTEX_STRIDE)
            gl.glDrawElements(GL_TRIANGLES, ch.index_count, GL_UNSIGNED_SHORT, None)
            ch.ibo.release()
            ch.vbo.release()

        prog.disableAttributeArray(0)
        prog.disableAttributeArray(1)
        prog.disableAttributeArray(2)
        prog.release()
        if gl.glActiveTexture is not None:
            gl.glActiveTexture(GL_TEXTURE1)
        gl.glBindTexture(GL_TEXTURE_2D, 0)
        if gl.glActiveTexture is not None:
            gl.glActiveTexture(GL_TEXTURE0)
        gl.glBindTexture(GL_TEXTURE_2D, 0)
        gl.glDisable(GL_CULL_FACE)

        if self._show_wire:
            self._draw_wireframe(gl, mvp)

    def _blit_fbo_quad(self, gl: GLDrawBackend, tex_id: int) -> None:
        if self._quad_prog is None or self._quad_vbo is None or self._quad_ibo is None:
            return
        gl.glDisable(GL_DEPTH_TEST)
        gl.glDisable(GL_CULL_FACE)
        gl.glDisable(GL_BLEND)

        prog = self._quad_prog
        prog.bind()
        if gl.glActiveTexture is not None:
            gl.glActiveTexture(GL_TEXTURE0)
        gl.glBindTexture(GL_TEXTURE_2D, tex_id)
        prog.setUniformValue("u_tex", 0)

        self._quad_vbo.bind()
        self._quad_ibo.bind()
        prog.enableAttributeArray(0)
        prog.enableAttributeArray(1)
        prog.setAttributeBuffer(0, GL_FLOAT, 0, 2, 16)
        prog.setAttributeBuffer(1, GL_FLOAT, 8, 2, 16)
        gl.glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, None)
        prog.disableAttributeArray(0)
        prog.disableAttributeArray(1)
        self._quad_ibo.release()
        self._quad_vbo.release()
        prog.release()
        gl.glBindTexture(GL_TEXTURE_2D, 0)
        gl.glEnable(GL_DEPTH_TEST)

    def _draw_grid(self, gl: GLDrawBackend, mvp: QMatrix4x4) -> None:
        if self._line_prog is None or self._grid_vbo is None or self._grid_ibo is None:
            return
        gl.glDisable(GL_CULL_FACE)
        prog = self._line_prog
        prog.bind()
        prog.setUniformValue("u_mvp", mvp)
        prog.setUniformValue("u_color", 0.25, 0.28, 0.34, 1.0)
        self._grid_vbo.bind()
        self._grid_ibo.bind()
        prog.enableAttributeArray(0)
        prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, 12)
        gl.glDrawElements(GL_LINES, self._grid_vertex_count, GL_UNSIGNED_SHORT, None)
        prog.disableAttributeArray(0)
        self._grid_ibo.release()
        self._grid_vbo.release()
        prog.release()

    def _draw_wireframe(self, gl: GLDrawBackend, mvp: QMatrix4x4) -> None:
        if self._line_prog is None:
            return
        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glEnable(GL_POLYGON_OFFSET_FILL)
        gl.glPolygonOffset(-1.0, -1.0)

        prog = self._line_prog
        prog.bind()
        prog.setUniformValue("u_mvp", mvp)
        prog.setUniformValue("u_color", 0.22, 0.74, 0.97, 0.35)
        prog.enableAttributeArray(0)

        for obj, ch in self._sorted_chunks:
            if obj.removed or not obj.visible:
                continue
            if ch.wire_ibo is None:
                wire_bytes = (
                    ch.wire_index_bytes
                    if ch.wire_index_bytes
                    else build_wireframe_indices_u16(ch.tri_index_bytes)
                )
                w_ibo = QOpenGLBuffer(GL_BUFFER_INDEX)
                w_ibo.create()
                w_ibo.bind()
                w_ibo.setUsagePattern(GL_USAGE_STATIC_DRAW)
                w_ibo.allocate(wire_bytes, len(wire_bytes))
                w_ibo.release()
                ch.wire_ibo = w_ibo
                ch.wire_index_count = len(wire_bytes) // 2

            if ch.wire_index_count <= 0:
                continue

            ch.vbo.bind()
            ch.wire_ibo.bind()
            prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, VERTEX_STRIDE)
            gl.glDrawElements(GL_LINES, ch.wire_index_count, GL_UNSIGNED_SHORT, None)
            ch.wire_ibo.release()
            ch.vbo.release()

        prog.disableAttributeArray(0)
        prog.release()
        gl.glDisable(GL_POLYGON_OFFSET_FILL)
        gl.glDisable(GL_BLEND)

    def _init_grid_vbo(self) -> None:
        verts = bytearray()
        indices = bytearray()
        half = 3
        step = 0.5
        count = int((half * 2) / step)
        idx = 0
        for i in range(count + 1):
            coord = -half + i * step
            verts.extend(struct.pack("<fff", -half, 0.0, coord))
            verts.extend(struct.pack("<fff", half, 0.0, coord))
            indices.extend(struct.pack("<HH", idx, idx + 1))
            idx += 2
            verts.extend(struct.pack("<fff", coord, 0.0, -half))
            verts.extend(struct.pack("<fff", coord, 0.0, half))
            indices.extend(struct.pack("<HH", idx, idx + 1))
            idx += 2

        vbo = QOpenGLBuffer(GL_BUFFER_VERTEX)
        vbo.create()
        vbo.bind()
        vbo.setUsagePattern(GL_USAGE_STATIC_DRAW)
        vbo.allocate(bytes(verts), len(verts))
        vbo.release()

        ibo = QOpenGLBuffer(GL_BUFFER_INDEX)
        ibo.create()
        ibo.bind()
        ibo.setUsagePattern(GL_USAGE_STATIC_DRAW)
        ibo.allocate(bytes(indices), len(indices))
        ibo.release()

        self._grid_vbo = vbo
        self._grid_ibo = ibo
        self._grid_vertex_count = idx

    def _init_quad_vbo(self) -> None:
        verts = struct.pack(
            "<16f",
            -1.0, -1.0, 0.0, 0.0,
             1.0, -1.0, 1.0, 0.0,
             1.0,  1.0, 1.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        )
        indices = struct.pack("<6H", 0, 1, 2, 0, 2, 3)

        vbo = QOpenGLBuffer(GL_BUFFER_VERTEX)
        vbo.create()
        vbo.bind()
        vbo.setUsagePattern(GL_USAGE_STATIC_DRAW)
        vbo.allocate(verts, len(verts))
        vbo.release()

        ibo = QOpenGLBuffer(GL_BUFFER_INDEX)
        ibo.create()
        ibo.bind()
        ibo.setUsagePattern(GL_USAGE_STATIC_DRAW)
        ibo.allocate(indices, len(indices))
        ibo.release()

        self._quad_vbo = vbo
        self._quad_ibo = ibo

    def _upload_scene_gl(self, scene: SceneData) -> None:
        uploaded_objs: List[_ObjectGL] = []
        all_chunks: List[Tuple[_ObjectGL, _ChunkGL]] = []

        for obj in scene.objects:
            chunks_gl: List[_ChunkGL] = []
            default_weights: Dict[int, float] = {
                bs.index: bs.default_weight
                for bs in obj.blendshapes
                if abs(bs.default_weight) > 1e-6
            }

            for ch in obj.chunks:
                has_morphs = len(ch.morph_deltas) > 0
                base_floats: Optional[array] = None
                work_floats: Optional[array] = None
                dirty_indices: Set[int] = set()
                morph_map: Dict[int, List[Tuple[int, float, float, float]]] = {}

                if has_morphs:
                    base_floats = array("f")
                    base_floats.frombytes(ch.vertex_bytes)
                    work_floats = array("f")
                    work_floats.frombytes(ch.vertex_bytes)
                    for md in ch.morph_deltas:
                        morph_map[md.blendshape_index] = unpack_morph_delta_entries(md.delta_bytes)
                    if default_weights:
                        apply_sparse_blendshapes(
                            base_floats, work_floats, dirty_indices, morph_map, default_weights
                        )
                    init_vbo_bytes = work_floats.tobytes()
                else:
                    init_vbo_bytes = ch.vertex_bytes

                vbo = QOpenGLBuffer(GL_BUFFER_VERTEX)
                vbo.create()
                vbo.bind()
                vbo.setUsagePattern(GL_USAGE_DYNAMIC_DRAW if has_morphs else GL_USAGE_STATIC_DRAW)
                vbo.allocate(init_vbo_bytes, len(init_vbo_bytes))
                vbo.release()

                ibo = QOpenGLBuffer(GL_BUFFER_INDEX)
                ibo.create()
                ibo.bind()
                ibo.setUsagePattern(GL_USAGE_STATIC_DRAW)
                ibo.allocate(ch.index_bytes, len(ch.index_bytes))
                ibo.release()

                wire_ibo: Optional[QOpenGLBuffer] = None
                wire_cnt = 0
                if ch.wire_index_bytes:
                    wire_ibo = QOpenGLBuffer(GL_BUFFER_INDEX)
                    wire_ibo.create()
                    wire_ibo.bind()
                    wire_ibo.setUsagePattern(GL_USAGE_STATIC_DRAW)
                    wire_ibo.allocate(ch.wire_index_bytes, len(ch.wire_index_bytes))
                    wire_ibo.release()
                    wire_cnt = len(ch.wire_index_bytes) // 2

                chunks_gl.append(
                    _ChunkGL(
                        material_id=ch.material_id,
                        index_count=ch.index_count,
                        vbo=vbo,
                        ibo=ibo,
                        tri_index_bytes=ch.index_bytes,
                        wire_index_bytes=ch.wire_index_bytes,
                        wire_ibo=wire_ibo,
                        wire_index_count=wire_cnt,
                        base_floats=base_floats,
                        work_floats=work_floats,
                        dirty_indices=dirty_indices,
                        morph_map=morph_map,
                    )
                )

            obj_gl = _ObjectGL(
                id=obj.id,
                name=obj.name,
                visible=True,
                removed=False,
                chunks=chunks_gl,
                blendshape_weights=default_weights,
            )
            uploaded_objs.append(obj_gl)
            for ch_gl in chunks_gl:
                all_chunks.append((obj_gl, ch_gl))

        # Sort draw order by material_id to minimize GL texture & cull state switches.
        all_chunks.sort(key=lambda pair: pair[1].material_id)
        self._objects = uploaded_objs
        self._sorted_chunks = all_chunks

    def _upload_material_texture_gl(self, mat_id: int, image: Optional[QImage]) -> None:
        old = self._textures.pop(mat_id, None)
        if old is not None:
            old.destroy()
        if image is None or image.isNull():
            return
        tex = QOpenGLTexture(image)
        tex.setMinificationFilter(GL_TEX_LINEAR_MIPMAP)
        tex.setMagnificationFilter(GL_TEX_LINEAR)
        tex.setWrapMode(GL_TEX_REPEAT)
        self._textures[mat_id] = tex

    def _upload_emission_texture_gl(self, mat_id: int, image: Optional[QImage]) -> None:
        old = self._em_textures.pop(mat_id, None)
        if old is not None:
            old.destroy()
        if image is None or image.isNull():
            return
        tex = QOpenGLTexture(image)
        tex.setMinificationFilter(GL_TEX_LINEAR_MIPMAP)
        tex.setMagnificationFilter(GL_TEX_LINEAR)
        tex.setWrapMode(GL_TEX_REPEAT)
        self._em_textures[mat_id] = tex

    def _delete_raw_texture_gl(self, mat_id: int) -> None:
        raw_tex = self._raw_textures.pop(mat_id, None)
        if raw_tex is not None and self._gl is not None:
            arr = (ctypes.c_uint * 1)(raw_tex.tex_id)
            self._gl.glDeleteTextures(1, arr)

    def _dispose_scene_gl(self, preserve_bindings: bool = False) -> None:
        for tex in self._textures.values():
            tex.destroy()
        self._textures.clear()
        for em_tex in self._em_textures.values():
            em_tex.destroy()
        self._em_textures.clear()
        if (self._raw_textures or self._doc_textures) and self._gl is not None:
            ids = [t.tex_id for t in self._raw_textures.values()] + [
                t.tex_id for t in self._doc_textures.values()
            ]
            if ids:
                arr = (ctypes.c_uint * len(ids))(*ids)
                self._gl.glDeleteTextures(len(ids), arr)
        self._raw_textures.clear()
        self._doc_textures.clear()
        if not preserve_bindings:
            self._mat_to_doc.clear()
            self._mat_to_em_doc.clear()
        for obj in self._objects:
            for ch in obj.chunks:
                ch.vbo.destroy()
                ch.ibo.destroy()
                if ch.wire_ibo is not None:
                    ch.wire_ibo.destroy()
        self._objects.clear()
        self._sorted_chunks.clear()

    # --- Orbit / Pan / Zoom & Drag-and-Drop ---

    def _start_pointer_drag(self, pos: QPoint, btn, mods) -> None:
        self._last_mouse_pos = pos
        if btn == LEFT_BUTTON and bool(mods & ALT_MODIFIER):
            self._drag_mode = "light"
        elif btn == MIDDLE_BUTTON or (btn == LEFT_BUTTON and bool(mods & SHIFT_MODIFIER)) or btn == RIGHT_BUTTON:
            self._drag_mode = "pan"
        elif btn == LEFT_BUTTON:
            self._drag_mode = "orbit"
        else:
            self._drag_mode = "none"

    def _handle_pointer_move(self, pos: QPoint) -> None:
        delta = pos - self._last_mouse_pos
        self._last_mouse_pos = pos
        if self._drag_mode == "light":
            self._light_yaw_deg += delta.x() * 0.6
            self._light_pitch_deg = max(-80.0, min(85.0, self._light_pitch_deg - delta.y() * 0.6))
            self.update()
        elif self._drag_mode == "orbit":
            self._yaw_deg -= delta.x() * 0.45
            self._pitch_deg = max(-85.0, min(85.0, self._pitch_deg + delta.y() * 0.45))
            self.update()
        elif self._drag_mode == "pan":
            yaw = math.radians(self._yaw_deg)
            pitch = math.radians(self._pitch_deg)
            right = QVector3D(math.cos(yaw), 0.0, -math.sin(yaw))
            forward = QVector3D(
                -math.cos(pitch) * math.sin(yaw),
                -math.sin(pitch),
                -math.cos(pitch) * math.cos(yaw),
            )
            up = QVector3D.crossProduct(right, forward).normalized()
            pan_scale = self._distance * 0.0018
            self._target -= right * (delta.x() * pan_scale)
            self._target += up * (delta.y() * pan_scale)
            self.update()

    def _finish_pointer_drag(self) -> None:
        prev_mode = self._drag_mode
        self._drag_mode = "none"
        if prev_mode != "none":
            self.update()
        if prev_mode == "light":
            self.lightChanged.emit()
        clear_dock_focus(self)

    def mousePressEvent(self, event) -> None:
        self._start_pointer_drag(_event_pos(event), event.button(), event.modifiers())
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        self._handle_pointer_move(_event_pos(event))
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._finish_pointer_drag()
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        self.reset_camera()
        event.accept()
        clear_dock_focus(self)

    def wheelEvent(self, event) -> None:
        steps = event.angleDelta().y() / 120.0
        if steps != 0:
            self._distance = max(0.35, min(25.0, self._distance * (0.88 ** steps)))
            self.update()
        event.accept()

    def leaveEvent(self, event) -> None:
        if self._drag_mode != "none":
            self._drag_mode = "none"
            self.update()
        super().leaveEvent(event)

    def tabletEvent(self, event) -> None:
        ev_type = event.type()
        if ev_type == EVENT_TABLET_PRESS:
            self._start_pointer_drag(_event_pos(event), event.button(), event.modifiers())
            event.accept()
            return
        if ev_type == EVENT_TABLET_MOVE:
            self._handle_pointer_move(_event_pos(event))
            event.accept()
            return
        if ev_type == EVENT_TABLET_RELEASE:
            self._finish_pointer_drag()
            event.accept()
            return
        event.ignore()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.visibilityChanged.emit(True)
        self.update()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.visibilityChanged.emit(False)

    def dragEnterEvent(self, event) -> None:
        mime = event.mimeData()
        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    ext = os.path.splitext(url.toLocalFile())[1].lower()
                    if ext in SUPPORTED_MODEL_EXTS:
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event) -> None:
        mime = event.mimeData()
        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    path = url.toLocalFile()
                    ext = os.path.splitext(path)[1].lower()
                    if ext in SUPPORTED_MODEL_EXTS:
                        event.acceptProposedAction()
                        self.modelDropped.emit(path)
                        return
        event.ignore()
