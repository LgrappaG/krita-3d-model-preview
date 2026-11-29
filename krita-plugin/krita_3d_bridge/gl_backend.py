# SPDX-License-Identifier: GPL-3.0-or-later
"""Minimal ctypes OpenGL draw wrapper supporting ANGLE (libGLESv2.dll) and Desktop GL."""

import ctypes
import os
import sys
from typing import Any, Optional

GL_COLOR_BUFFER_BIT = 0x00004000
GL_DEPTH_BUFFER_BIT = 0x00000100
GL_DEPTH_TEST = 0x0B71
GL_CULL_FACE = 0x0B44
GL_BACK = 0x0405
GL_BLEND = 0x0BE2
GL_SRC_ALPHA = 0x0302
GL_ONE_MINUS_SRC_ALPHA = 0x0303
GL_POLYGON_OFFSET_FILL = 0x8037
GL_TRIANGLES = 0x0004
GL_LINES = 0x0001
GL_UNSIGNED_SHORT = 0x1403
GL_TEXTURE0 = 0x84C0
GL_TEXTURE_2D = 0x0DE1
GL_LEQUAL = 0x0203


class GLDrawBackend:
    """Thin cross-backend wrapper for draw-loop GL calls not exposed on QOpenGLShaderProgram."""

    def __init__(self, lib: ctypes.CDLL, is_gles: bool) -> None:
        self._lib = lib
        self.is_gles = is_gles

        self.glViewport = self._bind("glViewport", [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int])
        self.glClearColor = self._bind(
            "glClearColor", [ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float]
        )
        self.glClear = self._bind("glClear", [ctypes.c_uint])
        self.glEnable = self._bind("glEnable", [ctypes.c_uint])
        self.glDisable = self._bind("glDisable", [ctypes.c_uint])
        self.glCullFace = self._bind("glCullFace", [ctypes.c_uint])
        self.glDepthFunc = self._bind("glDepthFunc", [ctypes.c_uint])
        self.glBlendFunc = self._bind("glBlendFunc", [ctypes.c_uint, ctypes.c_uint])
        self.glPolygonOffset = self._bind("glPolygonOffset", [ctypes.c_float, ctypes.c_float])
        self.glActiveTexture = self._bind_optional("glActiveTexture", [ctypes.c_uint])
        self.glBindTexture = self._bind("glBindTexture", [ctypes.c_uint, ctypes.c_uint])
        self.glDrawElements = self._bind(
            "glDrawElements", [ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p]
        )

    def _bind(self, name: str, argtypes: list[Any]) -> Any:
        fn = getattr(self._lib, name)
        fn.argtypes = argtypes
        fn.restype = None
        return fn

    def _bind_optional(self, name: str, argtypes: list[Any]) -> Any:
        fn = getattr(self._lib, name, None)
        if fn is None:
            return None
        fn.argtypes = argtypes
        fn.restype = None
        return fn


def _load_angle_library() -> Optional[ctypes.CDLL]:
    candidates = []
    exe_dir = os.path.dirname(sys.executable)
    if exe_dir:
        candidates.append(os.path.join(exe_dir, "libGLESv2.dll"))
    candidates.append(r"C:\Program Files\Krita (x64)\bin\libGLESv2.dll")
    candidates.append("libGLESv2.dll")

    for path in candidates:
        if os.path.sep in path and not os.path.exists(path):
            continue
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    return None


def _load_desktop_gl_library() -> Optional[ctypes.CDLL]:
    if sys.platform == "win32":
        try:
            return ctypes.CDLL("opengl32.dll")
        except OSError:
            return None
    for name in ("libGL.so.1", "libGL.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def create_gl_backend(is_gles: bool) -> GLDrawBackend:
    """Create GLDrawBackend matching the active Qt OpenGL context (ANGLE ES or Desktop GL)."""
    if is_gles:
        lib = _load_angle_library()
        if lib is not None:
            return GLDrawBackend(lib, is_gles=True)

    desktop = _load_desktop_gl_library()
    if desktop is not None:
        return GLDrawBackend(desktop, is_gles=False)

    angle_fallback = _load_angle_library()
    if angle_fallback is not None:
        return GLDrawBackend(angle_fallback, is_gles=True)

    raise RuntimeError("Could not load OpenGL or ANGLE libGLESv2 shared library")
