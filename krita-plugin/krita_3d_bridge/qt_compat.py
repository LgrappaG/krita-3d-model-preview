# SPDX-License-Identifier: GPL-3.0-or-later
"""Compatibility layer supporting PyQt5 (Krita 5.x) and PyQt6."""

try:
    from PyQt6.QtCore import QEvent, QObject, QPoint, QSize, QTimer, Qt, pyqtSignal
    from PyQt6.QtGui import (
        QColor,
        QImage,
        QMatrix4x4,
        QOpenGLBuffer,
        QOpenGLContext,
        QOpenGLShader,
        QOpenGLShaderProgram,
        QOpenGLTexture,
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
        QPushButton,
        QScrollArea,
        QSizePolicy,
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
    SHIFT_MODIFIER = Qt.KeyboardModifier.ShiftModifier
    VERTICAL_ORIENTATION = Qt.Orientation.Vertical
    EVENT_MOUSE_RELEASE = QEvent.Type.MouseButtonRelease
    EVENT_TABLET_RELEASE = QEvent.Type.TabletRelease
    EVENT_KEY_RELEASE = QEvent.Type.KeyRelease
    GL_VERTEX_SHADER = QOpenGLShader.ShaderTypeBit.Vertex
    GL_FRAGMENT_SHADER = QOpenGLShader.ShaderTypeBit.Fragment
    GL_BUFFER_VERTEX = QOpenGLBuffer.Type.VertexBuffer
    GL_BUFFER_INDEX = QOpenGLBuffer.Type.IndexBuffer
    GL_USAGE_STATIC_DRAW = QOpenGLBuffer.UsagePattern.StaticDraw
    GL_TEX_REPEAT = QOpenGLTexture.WrapMode.Repeat
    GL_TEX_LINEAR_MIPMAP = QOpenGLTexture.Filter.LinearMipMapLinear
    GL_TEX_LINEAR = QOpenGLTexture.Filter.Linear
except ImportError:
    from PyQt5.QtCore import QEvent, QObject, QPoint, QSize, QTimer, Qt, pyqtSignal  # type: ignore
    from PyQt5.QtGui import (  # type: ignore
        QColor,
        QImage,
        QMatrix4x4,
        QOpenGLBuffer,
        QOpenGLContext,
        QOpenGLShader,
        QOpenGLShaderProgram,
        QOpenGLTexture,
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
        QOpenGLWidget,
        QPushButton,
        QScrollArea,
        QSizePolicy,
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
    SHIFT_MODIFIER = Qt.ShiftModifier
    VERTICAL_ORIENTATION = Qt.Vertical
    EVENT_MOUSE_RELEASE = QEvent.MouseButtonRelease
    EVENT_TABLET_RELEASE = QEvent.TabletRelease
    EVENT_KEY_RELEASE = QEvent.KeyRelease
    GL_VERTEX_SHADER = QOpenGLShader.Vertex
    GL_FRAGMENT_SHADER = QOpenGLShader.Fragment
    GL_BUFFER_VERTEX = QOpenGLBuffer.VertexBuffer
    GL_BUFFER_INDEX = QOpenGLBuffer.IndexBuffer
    GL_USAGE_STATIC_DRAW = QOpenGLBuffer.StaticDraw
    GL_TEX_REPEAT = QOpenGLTexture.Repeat
    GL_TEX_LINEAR_MIPMAP = QOpenGLTexture.LinearMipMapLinear
    GL_TEX_LINEAR = QOpenGLTexture.Linear
