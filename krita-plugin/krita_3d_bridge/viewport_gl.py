# SPDX-License-Identifier: GPL-3.0-or-later
"""PyQt5/PyQt6 QOpenGLWidget 3D viewport compatible with ANGLE (OpenGL ES) and Desktop GL."""

import ctypes
import math
import os
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from .gl_backend import (
    GL_BACK,
    GL_BLEND,
    GL_COLOR_BUFFER_BIT,
    GL_CULL_FACE,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_LEQUAL,
    GL_LINES,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_POLYGON_OFFSET_FILL,
    GL_SRC_ALPHA,
    GL_TEXTURE0,
    GL_TEXTURE_2D,
    GL_TRIANGLES,
    GL_UNSIGNED_SHORT,
    GLDrawBackend,
    create_gl_backend,
)
from .mesh_data import SUPPORTED_MODEL_EXTS, SceneData, build_wireframe_indices_u16
from .qt_compat import (
    GL_BUFFER_INDEX,
    GL_BUFFER_VERTEX,
    GL_FRAGMENT_SHADER,
    GL_TEX_LINEAR,
    GL_TEX_LINEAR_MIPMAP,
    GL_TEX_REPEAT,
    GL_USAGE_STATIC_DRAW,
    GL_VERTEX_SHADER,
    LEFT_BUTTON,
    MIDDLE_BUTTON,
    QImage,
    QMatrix4x4,
    QOpenGLBuffer,
    QOpenGLContext,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QOpenGLWidget,
    QPoint,
    QVector3D,
    RIGHT_BUTTON,
    SHIFT_MODIFIER,
    pyqtSignal,
)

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
uniform float u_alphaClip;
uniform int u_shadeMode;
uniform vec3 u_viewDir;

varying vec3 v_normal;
varying vec2 v_uv;

void main() {
    vec4 base = (u_hasTex > 0.5) ? texture2D(u_tex, v_uv) : vec4(0.76, 0.78, 0.82, 1.0);
    if (u_alphaClip > 0.5 && base.a < 0.5) {
        discard;
    }

    vec3 n = normalize(v_normal);
    if (!gl_FrontFacing) {
        n = -n;
    }

    vec3 finalRgb = base.rgb;
    if (u_shadeMode == 1) {
        // Stylized Lit: hemisphere + warm key + cool fill
        vec3 keyDir = normalize(vec3(0.55, 0.8, 0.6));
        vec3 fillDir = normalize(vec3(-0.6, 0.3, -0.5));
        float keyL = max(dot(n, keyDir), 0.0);
        float fillL = max(dot(n, fillDir), 0.0);
        float hemi = 0.5 + 0.5 * n.y;
        vec3 light = vec3(0.28, 0.30, 0.34) * hemi
                   + vec3(0.88, 0.85, 0.80) * keyL
                   + vec3(0.22, 0.28, 0.38) * fillL;
        finalRgb = base.rgb * clamp(light + vec3(0.22), 0.0, 1.35);
    } else if (u_shadeMode == 2) {
        // Clay / Rim shade
        vec3 keyDir = normalize(vec3(-0.35, 0.55, 0.75));
        float ndotl = max(dot(n, keyDir), 0.0);
        float ndotv = max(dot(n, normalize(u_viewDir)), 0.0);
        float rim = pow(1.0 - ndotv, 2.5) * 0.28;
        float shade = 0.46 + ndotl * 0.54 + rim;
        finalRgb = base.rgb * shade;
    }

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


@dataclass
class _ChunkGL:
    material_id: int
    index_count: int
    vbo: QOpenGLBuffer
    ibo: QOpenGLBuffer
    tri_index_bytes: bytes
    wire_ibo: Optional[QOpenGLBuffer] = None
    wire_index_count: int = 0


@dataclass
class _ObjectGL:
    id: int
    name: str
    visible: bool
    removed: bool
    chunks: List[_ChunkGL]


@dataclass
class _MaterialFlags:
    double_sided: bool = False
    alpha_clip: bool = False


class ViewportGLWidget(QOpenGLWidget):
    modelDropped = pyqtSignal(str)
    glError = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(200)

        self._gl: Optional[GLDrawBackend] = None
        self._mesh_prog: Optional[QOpenGLShaderProgram] = None
        self._line_prog: Optional[QOpenGLShaderProgram] = None
        self._grid_vbo: Optional[QOpenGLBuffer] = None
        self._grid_ibo: Optional[QOpenGLBuffer] = None
        self._grid_vertex_count = 0
        self._gl_ready = False

        self._objects: List[_ObjectGL] = []
        self._pending_scene: Optional[SceneData] = None
        self._textures: Dict[int, QOpenGLTexture] = {}
        self._pending_images: Dict[int, Optional[QImage]] = {}
        self._material_flags: Dict[int, _MaterialFlags] = {}

        # View & display state
        self._shade_mode = 0  # 0=unlit, 1=lit, 2=clay
        self._show_wire = False
        self._show_grid = True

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

    def set_show_wireframe(self, enabled: bool) -> None:
        self._show_wire = enabled
        self.update()

    def set_show_grid(self, enabled: bool) -> None:
        self._show_grid = enabled
        self.update()

    def reset_camera(self) -> None:
        self._yaw_deg = 25.0
        self._pitch_deg = 16.0
        self._distance = 3.2
        self._target = QVector3D(0.0, 0.9, 0.0)
        self.update()

    def set_scene(self, scene: SceneData) -> None:
        self._material_flags = {m.id: _MaterialFlags() for m in scene.materials}
        self._pending_images.clear()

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

    def set_material_flags(self, mat_id: int, double_sided: bool, alpha_clip: bool) -> None:
        self._material_flags[mat_id] = _MaterialFlags(
            double_sided=double_sided, alpha_clip=alpha_clip
        )
        self.update()

    def set_material_image(self, mat_id: int, image: Optional[QImage]) -> None:
        if not self._gl_ready:
            self._pending_images[mat_id] = image.copy() if image is not None else None
            return

        self.makeCurrent()
        try:
            self._upload_material_texture_gl(mat_id, image)
        finally:
            self.doneCurrent()
        self.update()

    def cleanup_gl(self) -> None:
        if not self._gl_ready:
            return
        self.makeCurrent()
        try:
            self._dispose_scene_gl()
            if self._grid_vbo is not None:
                self._grid_vbo.destroy()
                self._grid_vbo = None
            if self._grid_ibo is not None:
                self._grid_ibo.destroy()
                self._grid_ibo = None
            self._mesh_prog = None
            self._line_prog = None
        finally:
            self.doneCurrent()
        self._gl_ready = False

    # --- QOpenGLWidget overrides ---

    def initializeGL(self) -> None:
        ctx = QOpenGLContext.currentContext()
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

        self._mesh_prog = mesh_prog
        self._line_prog = line_prog
        self._init_grid_vbo()
        self._gl_ready = True

        if self._pending_scene is not None:
            scene = self._pending_scene
            self._pending_scene = None
            self._upload_scene_gl(scene)

        if self._pending_images:
            pending = dict(self._pending_images)
            self._pending_images.clear()
            for mat_id, img in pending.items():
                self._upload_material_texture_gl(mat_id, img)

    def resizeGL(self, w: int, h: int) -> None:
        if self._gl is None:
            return
        dpr = self.devicePixelRatioF()
        self._gl.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def paintGL(self) -> None:
        gl = self._gl
        if gl is None or self._mesh_prog is None or self._line_prog is None:
            return

        gl.glClearColor(0.11, 0.12, 0.15, 1.0)
        gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        gl.glEnable(GL_DEPTH_TEST)
        gl.glDepthFunc(GL_LEQUAL)

        aspect = max(1, self.width()) / float(max(1, self.height()))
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

        if self._show_grid and self._grid_vbo is not None:
            self._draw_grid(gl, mvp)

        if not self._objects:
            return

        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        prog = self._mesh_prog
        prog.bind()
        prog.setUniformValue("u_mvp", mvp)
        prog.setUniformValue("u_normalMat", normal_mat)
        prog.setUniformValue("u_shadeMode", self._shade_mode)
        prog.setUniformValue("u_viewDir", view_dir)
        prog.setUniformValue("u_tex", 0)

        for obj in self._objects:
            if obj.removed or not obj.visible:
                continue

            for ch in obj.chunks:
                flags = self._material_flags.get(ch.material_id, _MaterialFlags())
                if flags.double_sided:
                    gl.glDisable(GL_CULL_FACE)
                else:
                    gl.glEnable(GL_CULL_FACE)
                    gl.glCullFace(GL_BACK)

                tex = self._textures.get(ch.material_id)
                if tex is not None:
                    if gl.glActiveTexture is not None:
                        gl.glActiveTexture(GL_TEXTURE0)
                    gl.glBindTexture(GL_TEXTURE_2D, tex.textureId())
                    prog.setUniformValue("u_hasTex", 1.0)
                else:
                    gl.glBindTexture(GL_TEXTURE_2D, 0)
                    prog.setUniformValue("u_hasTex", 0.0)

                prog.setUniformValue("u_alphaClip", 1.0 if flags.alpha_clip else 0.0)

                ch.vbo.bind()
                ch.ibo.bind()
                prog.enableAttributeArray(0)
                prog.enableAttributeArray(1)
                prog.enableAttributeArray(2)
                prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, VERTEX_STRIDE)
                prog.setAttributeBuffer(1, GL_FLOAT, 12, 3, VERTEX_STRIDE)
                prog.setAttributeBuffer(2, GL_FLOAT, 24, 2, VERTEX_STRIDE)

                gl.glDrawElements(GL_TRIANGLES, ch.index_count, GL_UNSIGNED_SHORT, None)

                prog.disableAttributeArray(0)
                prog.disableAttributeArray(1)
                prog.disableAttributeArray(2)
                ch.ibo.release()
                ch.vbo.release()

        prog.release()
        gl.glDisable(GL_BLEND)

        if self._show_wire:
            self._draw_wireframe(gl, mvp)

    def _draw_grid(self, gl: GLDrawBackend, mvp: QMatrix4x4) -> None:
        if self._line_prog is None or self._grid_vbo is None:
            return
        gl.glDisable(GL_CULL_FACE)
        prog = self._line_prog
        prog.bind()
        prog.setUniformValue("u_mvp", mvp)
        prog.setUniformValue("u_color", 0.25, 0.28, 0.34, 1.0)
        self._grid_vbo.bind()
        prog.enableAttributeArray(0)
        prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, 12)
        # Draw via glDrawArrays? Use a small u16 index buffer on grid or glDrawElements!
        # Since gl_backend only binds glDrawElements, grid uses an index buffer created in _init_grid_vbo.
        if self._grid_ibo is not None:
            self._grid_ibo.bind()
            gl.glDrawElements(GL_LINES, self._grid_vertex_count, GL_UNSIGNED_SHORT, None)
            self._grid_ibo.release()
        prog.disableAttributeArray(0)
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

        for obj in self._objects:
            if obj.removed or not obj.visible:
                continue
            for ch in obj.chunks:
                if ch.wire_ibo is None:
                    wire_bytes = build_wireframe_indices_u16(ch.tri_index_bytes)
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
                prog.enableAttributeArray(0)
                prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, VERTEX_STRIDE)
                gl.glDrawElements(GL_LINES, ch.wire_index_count, GL_UNSIGNED_SHORT, None)
                prog.disableAttributeArray(0)
                ch.wire_ibo.release()
                ch.vbo.release()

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
            # X line
            verts.extend(struct.pack("<fff", -half, 0.0, coord))
            verts.extend(struct.pack("<fff", half, 0.0, coord))
            indices.extend(struct.pack("<HH", idx, idx + 1))
            idx += 2
            # Z line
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

    def _upload_scene_gl(self, scene: SceneData) -> None:
        uploaded_objs: List[_ObjectGL] = []
        for obj in scene.objects:
            chunks_gl: List[_ChunkGL] = []
            for ch in obj.chunks:
                vbo = QOpenGLBuffer(GL_BUFFER_VERTEX)
                vbo.create()
                vbo.bind()
                vbo.setUsagePattern(GL_USAGE_STATIC_DRAW)
                vbo.allocate(ch.vertex_bytes, len(ch.vertex_bytes))
                vbo.release()

                ibo = QOpenGLBuffer(GL_BUFFER_INDEX)
                ibo.create()
                ibo.bind()
                ibo.setUsagePattern(GL_USAGE_STATIC_DRAW)
                ibo.allocate(ch.index_bytes, len(ch.index_bytes))
                ibo.release()

                chunks_gl.append(
                    _ChunkGL(
                        material_id=ch.material_id,
                        index_count=ch.index_count,
                        vbo=vbo,
                        ibo=ibo,
                        tri_index_bytes=ch.index_bytes,
                    )
                )
            uploaded_objs.append(
                _ObjectGL(
                    id=obj.id,
                    name=obj.name,
                    visible=True,
                    removed=False,
                    chunks=chunks_gl,
                )
            )
        self._objects = uploaded_objs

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

    def _dispose_scene_gl(self) -> None:
        for tex in self._textures.values():
            tex.destroy()
        self._textures.clear()
        for obj in self._objects:
            for ch in obj.chunks:
                ch.vbo.destroy()
                ch.ibo.destroy()
                if ch.wire_ibo is not None:
                    ch.wire_ibo.destroy()
        self._objects.clear()

    # --- Orbit / Pan / Zoom & Drag-and-Drop ---

    def mousePressEvent(self, event) -> None:
        self._last_mouse_pos = event.pos()
        btn = event.button()
        mods = event.modifiers()
        if btn == MIDDLE_BUTTON or (btn == LEFT_BUTTON and bool(mods & SHIFT_MODIFIER)) or btn == RIGHT_BUTTON:
            self._drag_mode = "pan"
        elif btn == LEFT_BUTTON:
            self._drag_mode = "orbit"
        else:
            self._drag_mode = "none"

    def mouseMoveEvent(self, event) -> None:
        delta = event.pos() - self._last_mouse_pos
        self._last_mouse_pos = event.pos()
        if self._drag_mode == "orbit":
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

    def mouseReleaseEvent(self, _event) -> None:
        self._drag_mode = "none"

    def mouseDoubleClickEvent(self, _event) -> None:
        self.reset_camera()

    def wheelEvent(self, event) -> None:
        steps = event.angleDelta().y() / 120.0
        if steps != 0:
            self._distance = max(0.35, min(25.0, self._distance * (0.88 ** steps)))
            self.update()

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
