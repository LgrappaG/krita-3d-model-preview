# SPDX-License-Identifier: GPL-3.0-or-later
"""Krita Python Plugin entry point for Krita 3D Model Preview."""

try:
    import krita
except ImportError:
    krita = None  # Allows importing pure-Python submodules (e.g. mesh_data) in unit tests

if krita is not None:
    from .viewer_docker import Krita3DViewerDocker

    krita.Krita.instance().addDockWidgetFactory(
        krita.DockWidgetFactory(
            "krita_3d_bridge_docker",
            krita.DockWidgetFactoryBase.DockPosition.DockRight,
            Krita3DViewerDocker,
        )
    )
