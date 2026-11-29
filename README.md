# Krita 3D Model Preview

Native **in-Krita 3D viewport dock** (`PyQt5 QOpenGLWidget` + Rust `ufbx`/`gltf`/`tobj` mesh loader) for previewing `.fbx`, `.glb`, `.gltf`, and `.obj` models directly inside Krita with per-object visibility/removal and manual live texture assignment.

## Features
- **Runs directly inside Krita** (`Settings → Dockers → 3D Model Preview`) — no external companion app needed.
- **True Brush Dirty-Rect + 2D Tile & Zero-Copy Sync:** Splits long diagonal strokes into bounded chunks, merges overlapping/mirrored rects, skips navigation (`Space`/`Ctrl`/`Alt`/right-click) and non-mutating keys, shares a single GL texture per Krita document via zero-copy `glTexSubImage2D` uploads, pauses while hidden, adapts debounce latency on slow frames, and uses layer-bounds union or `512×512` 2D tile fallbacks for Undo (`Ctrl+Z`) and layer edits.
- **Responsive Viewport & Async Loading:** Loads large `.fbx`/`.glb`/`.obj` models on a background thread (`QThread`), uploads only changed vertex ranges during blendshape scrubbing, and dynamically scales orbit drag resolution (`0.75×` while dragging in `Native`/`1080p`, snapping back crisp on release).
- **Multi-format mesh support:** `.fbx`, `.glb`, `.gltf`, and `.obj` parsed via a fast Rust helper (`ufbx`, `gltf`, `tobj`) with vertex welding and precomputed wireframe edge buffers.
- **Object Outliner (`Objects` tab):** Search/filter objects in multi-mesh models, toggle visibility, **Solo**, **Remove (`×`)**, **Show All**, or **Restore**.
- **Manual Texture Assignment & Emission (`Materials` tab):** Zero auto-matching — every material slot defaults to `None`. Search materials and filter with **Visible Only** (default on, showing only materials used by checked objects in `Objects`), bind **Base** and **Emission** textures from open Krita documents (with real file names) or `PNG...`, toggle `2-Sided` / `Alpha Clip`, export a 1-click **`UV Layer`** for visible objects, and auto-save/restore per-model workspace presets.
- **Blendshapes (`Blendshapes` tab):** Automatically filters the object dropdown to visible objects with morph targets, with live `0–100%` sliders (blink, star eyes, facial expressions), search, **Active Only** filter, and **Reset All**.
- **Shading & Viewport Controls:** `Unlit`, `Toon (VRC)` (cel ramp + rim light), `Lit`, `Clay`, `Night` mode (dims ambient light to inspect emission glow), `BG` switcher (`Dark` / `Gray` / `Light`), `Alt + Drag` light rotation, `Wire` (UV wireframe overlay), `Grid`, `MSAA` (`4x`), **Viewport Cap** (`Native` / `1080p` / `720p` / `50%`), **Texture Cap** (`Native` / `2K` / `1K`), and **Sync Mode** (`Auto (Brush Rect)` / `Relaxed (600ms)` / `Manual Only`).

---

## Quick Install (Windows Release ZIP — No Rust Required)

1. Download `krita-3d-model-preview-vX.Y.Z-windows-x64.zip` from **Releases** and extract it.
2. Run the installer script inside the extracted folder:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\install_plugin.ps1
   ```
3. Open **Krita**:
   - Go to **Settings → Configure Krita... → Python Plugin Manager**, check **Krita 3D Texture Viewer**, and restart Krita.
   - Open **Settings → Dockers → 3D Model Preview**.

---

## Build & Install from Source (Windows)

Requirements: Rust (`cargo`), Python 3, and Krita 5.x.

```powershell
# 1. Build the Rust mesh loader
cd mesh-loader
cargo build --release
cd ..

# 2. Install plugin + helper binary into %APPDATA%\krita\pykrita
powershell -ExecutionPolicy Bypass -File .\krita-plugin\install_plugin.ps1
```

To package a redistributable Windows release ZIP:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\package_release.ps1 -Version v0.1.0
```

---

## Viewport Controls
- **Orbit:** Left-click + drag
- **Rotate Light:** `Alt` + Left-click + drag
- **Pan:** Middle-click + drag, Right-click + drag, or `Shift` + Left-click + drag
- **Zoom:** Mouse wheel
- **Reset Camera:** Double-click viewport or click **Reset**
- **Load Model:** Drag & drop `.fbx`, `.glb`, `.gltf`, or `.obj` into the viewport, or click **Load Model**

---

## License
GNU General Public License v3.0 or later (`GPL-3.0-or-later`). See [LICENSE](LICENSE).
