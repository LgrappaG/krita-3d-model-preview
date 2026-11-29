# SPDX-License-Identifier: GPL-3.0-or-later
"""Compatibility layer supporting PyQt5 (Krita 5.x) and PyQt6."""

try:
    from PyQt6.QtCore import QEvent, QLineF, QObject, QPoint, QPointF, QSize, QThread, QTimer, Qt, pyqtSignal
    from PyQt6.QtGui import (
        QColor,
        QImage,
        QMatrix4x4,
        QOpenGLBuffer,
        QOpenGLContext,
        QOpenGLFramebufferObject,
        QOpenGLFramebufferObjectFormat,
        QOpenGLShader,
        QOpenGLShaderProgram,
        QOpenGLTexture,
        QPainter,
        QPen,
        QSurfaceFormat,
        QVector3D,
    )
    from PyQt6.QtOpenGLWidgets import QOpenGLWidget
    from PyQt6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMdiArea,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QSplitter,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )

    QT_IS_PYQT6 = True
    IMAGE_FORMAT_ARGB32 = QImage.Format.Format_ARGB32
    NO_BUTTON = Qt.MouseButton.NoButton
    LEFT_BUTTON = Qt.MouseButton.LeftButton
    MIDDLE_BUTTON = Qt.MouseButton.MiddleButton
    RIGHT_BUTTON = Qt.MouseButton.RightButton
    NO_FOCUS = Qt.FocusPolicy.NoFocus
    SHIFT_MODIFIER = Qt.KeyboardModifier.ShiftModifier
    CTRL_MODIFIER = Qt.KeyboardModifier.ControlModifier
    ALT_MODIFIER = Qt.KeyboardModifier.AltModifier
    VERTICAL_ORIENTATION = Qt.Orientation.Vertical
    HORIZONTAL_ORIENTATION = Qt.Orientation.Horizontal
    EVENT_MOUSE_PRESS = QEvent.Type.MouseButtonPress
    EVENT_MOUSE_MOVE = QEvent.Type.MouseMove
    EVENT_MOUSE_RELEASE = QEvent.Type.MouseButtonRelease
    EVENT_TABLET_PRESS = QEvent.Type.TabletPress
    EVENT_TABLET_MOVE = QEvent.Type.TabletMove
    EVENT_TABLET_RELEASE = QEvent.Type.TabletRelease
    EVENT_KEY_PRESS = QEvent.Type.KeyPress
    EVENT_KEY_RELEASE = QEvent.Type.KeyRelease
    KEY_SPACE = int(Qt.Key.Key_Space)
    KEY_DELETE = int(Qt.Key.Key_Delete)
    KEY_BACKSPACE = int(Qt.Key.Key_Backspace)
    KEY_RETURN = int(Qt.Key.Key_Return)
    KEY_ENTER = int(Qt.Key.Key_Enter)
    KEY_Z = int(Qt.Key.Key_Z)
    KEY_Y = int(Qt.Key.Key_Y)
    KEY_X = int(Qt.Key.Key_X)
    KEY_V = int(Qt.Key.Key_V)
    KEY_E = int(Qt.Key.Key_E)
    KEY_M = int(Qt.Key.Key_M)
    KEY_L = int(Qt.Key.Key_L)
    KEY_U = int(Qt.Key.Key_U)
    KEY_I = int(Qt.Key.Key_I)
    KEY_T = int(Qt.Key.Key_T)
    IGNORE_ASPECT_RATIO = Qt.AspectRatioMode.IgnoreAspectRatio
    FAST_TRANSFORMATION = Qt.TransformationMode.FastTransformation
    GL_VERTEX_SHADER = QOpenGLShader.ShaderTypeBit.Vertex
    GL_FRAGMENT_SHADER = QOpenGLShader.ShaderTypeBit.Fragment
    GL_BUFFER_VERTEX = QOpenGLBuffer.Type.VertexBuffer
    GL_BUFFER_INDEX = QOpenGLBuffer.Type.IndexBuffer
    GL_USAGE_STATIC_DRAW = QOpenGLBuffer.UsagePattern.StaticDraw
    GL_USAGE_DYNAMIC_DRAW = QOpenGLBuffer.UsagePattern.DynamicDraw
    GL_TEX_REPEAT = QOpenGLTexture.WrapMode.Repeat
    GL_TEX_LINEAR_MIPMAP = QOpenGLTexture.Filter.LinearMipMapLinear
    GL_TEX_LINEAR = QOpenGLTexture.Filter.Linear
    FBO_COMBINED_DEPTH_STENCIL = QOpenGLFramebufferObject.Attachment.CombinedDepthStencil
    PAINTER_ANTIALIASING = QPainter.RenderHint.Antialiasing
except ImportError:
    from PyQt5.QtCore import QEvent, QLineF, QObject, QPoint, QPointF, QSize, QThread, QTimer, Qt, pyqtSignal  # type: ignore
    from PyQt5.QtGui import (  # type: ignore
        QColor,
        QImage,
        QMatrix4x4,
        QOpenGLBuffer,
        QOpenGLContext,
        QOpenGLFramebufferObject,
        QOpenGLFramebufferObjectFormat,
        QOpenGLShader,
        QOpenGLShaderProgram,
        QOpenGLTexture,
        QPainter,
        QPen,
        QSurfaceFormat,
        QVector3D,
    )
    from PyQt5.QtWidgets import (  # type: ignore
        QApplication,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMdiArea,
        QOpenGLWidget,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QSplitter,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )

    QT_IS_PYQT6 = False
    IMAGE_FORMAT_ARGB32 = QImage.Format_ARGB32
    NO_BUTTON = Qt.NoButton
    LEFT_BUTTON = Qt.LeftButton
    MIDDLE_BUTTON = Qt.MiddleButton
    RIGHT_BUTTON = Qt.RightButton
    NO_FOCUS = Qt.NoFocus
    SHIFT_MODIFIER = Qt.ShiftModifier
    CTRL_MODIFIER = Qt.ControlModifier
    ALT_MODIFIER = Qt.AltModifier
    VERTICAL_ORIENTATION = Qt.Vertical
    HORIZONTAL_ORIENTATION = Qt.Horizontal
    EVENT_MOUSE_PRESS = QEvent.MouseButtonPress
    EVENT_MOUSE_MOVE = QEvent.MouseMove
    EVENT_MOUSE_RELEASE = QEvent.MouseButtonRelease
    EVENT_TABLET_PRESS = QEvent.TabletPress
    EVENT_TABLET_MOVE = QEvent.TabletMove
    EVENT_TABLET_RELEASE = QEvent.TabletRelease
    EVENT_KEY_PRESS = QEvent.KeyPress
    EVENT_KEY_RELEASE = QEvent.KeyRelease
    KEY_SPACE = int(Qt.Key_Space)
    KEY_DELETE = int(Qt.Key_Delete)
    KEY_BACKSPACE = int(Qt.Key_Backspace)
    KEY_RETURN = int(Qt.Key_Return)
    KEY_ENTER = int(Qt.Key_Enter)
    KEY_Z = int(Qt.Key_Z)
    KEY_Y = int(Qt.Key_Y)
    KEY_X = int(Qt.Key_X)
    KEY_V = int(Qt.Key_V)
    KEY_E = int(Qt.Key_E)
    KEY_M = int(Qt.Key_M)
    KEY_L = int(Qt.Key_L)
    KEY_U = int(Qt.Key_U)
    KEY_I = int(Qt.Key_I)
    KEY_T = int(Qt.Key_T)
    IGNORE_ASPECT_RATIO = Qt.IgnoreAspectRatio
    FAST_TRANSFORMATION = Qt.FastTransformation
    GL_VERTEX_SHADER = QOpenGLShader.Vertex
    GL_FRAGMENT_SHADER = QOpenGLShader.Fragment
    GL_BUFFER_VERTEX = QOpenGLBuffer.VertexBuffer
    GL_BUFFER_INDEX = QOpenGLBuffer.IndexBuffer
    GL_USAGE_STATIC_DRAW = QOpenGLBuffer.StaticDraw
    GL_USAGE_DYNAMIC_DRAW = QOpenGLBuffer.DynamicDraw
    GL_TEX_REPEAT = QOpenGLTexture.Repeat
    GL_TEX_LINEAR_MIPMAP = QOpenGLTexture.LinearMipMapLinear
    GL_TEX_LINEAR = QOpenGLTexture.Linear
    FBO_COMBINED_DEPTH_STENCIL = QOpenGLFramebufferObject.CombinedDepthStencil
    PAINTER_ANTIALIASING = QPainter.Antialiasing


def qimage_argb32_tight_bytes(image: QImage) -> bytes:
    """Return tightly packed ARGB32/BGRA8 bytes from QImage without channel swizzling."""
    if image.isNull():
        return b""
    img = image if image.format() == IMAGE_FORMAT_ARGB32 else image.convertToFormat(IMAGE_FORMAT_ARGB32)
    w = img.width()
    h = img.height()
    if w <= 0 or h <= 0:
        return b""

    ptr = img.constBits()
    if QT_IS_PYQT6:
        byte_count = img.sizeInBytes()
        raw_bytes = bytes(ptr.asarray(byte_count))
    else:
        byte_count = img.byteCount()
        ptr.setsize(byte_count)
        raw_bytes = bytes(ptr)

    stride = img.bytesPerLine()
    row_bytes = w * 4
    if stride == row_bytes:
        return raw_bytes[: row_bytes * h]

    mv = memoryview(raw_bytes)
    return b"".join(bytes(mv[y * stride : y * stride + row_bytes]) for y in range(h))


_STANDALONE_MUTATING_KEYS = (KEY_DELETE, KEY_BACKSPACE, KEY_RETURN, KEY_ENTER)
_CTRL_MUTATING_KEYS = (
    KEY_Z,
    KEY_Y,
    KEY_X,
    KEY_V,
    KEY_E,
    KEY_M,
    KEY_L,
    KEY_U,
    KEY_I,
    KEY_T,
    KEY_BACKSPACE,
    KEY_DELETE,
)


def is_mutating_key_event(key: int, mods: object) -> bool:
    """Return True only for keys/shortcuts that can alter Krita canvas pixels."""
    if key in _STANDALONE_MUTATING_KEYS:
        return True
    try:
        has_ctrl = bool(mods & CTRL_MODIFIER)  # type: ignore[operator]
    except Exception:
        has_ctrl = False
    return has_ctrl and key in _CTRL_MUTATING_KEYS
