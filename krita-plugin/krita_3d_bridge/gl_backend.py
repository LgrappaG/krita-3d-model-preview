# SPDX-License-Identifier: GPL-3.0-or-later
"""Minimal ctypes OpenGL draw wrapper supporting ANGLE (libGLESv2.dll) and Desktop GL."""

import ctypes
import os
import sys
from typing import Any, Optional, Tuple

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
GL_TEXTURE1 = 0x84C1
GL_TEXTURE_2D = 0x0DE1
GL_LEQUAL = 0x0203
GL_FRAMEBUFFER = 0x8D40
GL_RGBA = 0x1908
GL_UNSIGNED_BYTE = 0x1401
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_LINEAR = 0x2601
GL_REPEAT = 0x2901
GL_CLAMP_TO_EDGE = 0x812F
GL_UNPACK_ALIGNMENT = 0x0CF5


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
        self.glGenTextures = self._bind("glGenTextures", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glDeleteTextures = self._bind(
            "glDeleteTextures", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
        )
        self.glTexParameteri = self._bind(
            "glTexParameteri", [ctypes.c_uint, ctypes.c_uint, ctypes.c_int]
        )
        self.glPixelStorei = self._bind("glPixelStorei", [ctypes.c_uint, ctypes.c_int])
        self.glTexImage2D = self._bind(
            "glTexImage2D",
            [
                ctypes.c_uint,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_void_p,
            ],
        )
        self.glTexSubImage2D = self._bind(
            "glTexSubImage2D",
            [
                ctypes.c_uint,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_void_p,
            ],
        )
        self.glBindFramebuffer = self._bind_optional(
            "glBindFramebuffer", [ctypes.c_uint, ctypes.c_uint]
        )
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


def resolve_gl_pixel_data(
    pixel_obj: object, width: int, height: int
) -> Tuple[Optional[object], Optional[object]]:
    """Return (ctypes-compatible glTexSubImage2D data arg, keep-alive ref) with zero-copy where possible."""
    expected = width * height * 4
    if expected <= 0 or pixel_obj is None:
        return (None, None)

    if isinstance(pixel_obj, bytes):
        if len(pixel_obj) != expected:
            return (None, None)
        return (pixel_obj, pixel_obj)

    if isinstance(pixel_obj, bytearray):
        if len(pixel_obj) != expected:
            return (None, None)
        arr = (ctypes.c_ubyte * expected).from_buffer(pixel_obj)
        return (arr, pixel_obj)

    if hasattr(pixel_obj, "constBits") and hasattr(pixel_obj, "bytesPerLine"):
        try:
            if (
                int(pixel_obj.width()) == width
                and int(pixel_obj.height()) == height
                and int(pixel_obj.bytesPerLine()) == width * 4
            ):
                addr = int(pixel_obj.constBits())
                if addr != 0:
                    return (ctypes.c_void_p(addr), pixel_obj)
        except Exception:
            pass
        try:
            from .qt_compat import qimage_argb32_tight_bytes

            raw = qimage_argb32_tight_bytes(pixel_obj)  # type: ignore[arg-type]
            if len(raw) == expected:
                return (raw, raw)
        except Exception:
            pass
        return (None, None)

    try:
        if len(pixel_obj) != expected:  # type: ignore[arg-type]
            return (None, None)
    except Exception:
        return (None, None)

    try:
        arr = (ctypes.c_ubyte * expected).from_buffer(pixel_obj)  # type: ignore[arg-type]
        return (arr, pixel_obj)
    except TypeError:
        pass

    try:
        from .qt_compat import IMAGE_FORMAT_ARGB32, QImage

        wrapped = QImage(pixel_obj, width, height, width * 4, IMAGE_FORMAT_ARGB32)
        addr = int(wrapped.constBits())
        if addr != 0:
            return (ctypes.c_void_p(addr), (pixel_obj, wrapped))
    except Exception:
        pass

    try:
        raw = bytes(pixel_obj)  # type: ignore[arg-type]
        if len(raw) == expected:
            return (raw, raw)
    except Exception:
        pass
    return (None, None)
