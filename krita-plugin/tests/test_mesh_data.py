from array import array
import ctypes
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from krita_3d_bridge.gl_backend import create_gl_backend, resolve_gl_pixel_data  # noqa: E402
from krita_3d_bridge.mesh_data import (  # noqa: E402
    VERTEX_STRIDE_FLOATS,
    MaterialSlotData,
    MeshChunkData,
    ObjectData,
    SceneData,
    align_rect_to_divisor,
    append_stroke_point,
    apply_sparse_blendshapes,
    build_wireframe_indices_u16,
    compute_adaptive_debounce_ms,
    compute_strip_ranges,
    compute_tex_divisor,
    compute_tile_grid,
    compute_union_bounds_rect,
    compute_viewport_target_size,
    compute_visible_material_counts,
    expand_mirrored_rects,
    extract_material_uv_edges,
    fast_strip_crc,
    find_loader_executable,
    format_open_document_labels,
    load_model_via_helper,
    merge_overlapping_rects,
)
from krita_3d_bridge.presets import (  # noqa: E402
    delete_model_preset,
    load_model_preset,
    save_model_preset,
)


class MeshDataAndGLTests(unittest.TestCase):
    def test_wireframe_deduplicates_shared_edges(self) -> None:
        # Two triangles sharing edge (1, 2): 0-1-2 and 2-1-3 => 5 unique edges
        tri_bytes = struct.pack("<HHHHHH", 0, 1, 2, 2, 1, 3)
        wire_bytes = build_wireframe_indices_u16(tri_bytes)
        self.assertEqual(len(wire_bytes), 5 * 2 * 2)  # 5 edges * 2 vertices * 2 bytes

    def test_end_to_end_rust_loader_and_python_k3m2_parser(self) -> None:
        exe = find_loader_executable()
        self.assertTrue(os.path.isfile(exe))

        with tempfile.TemporaryDirectory() as tmp:
            mtl_path = os.path.join(tmp, "avatar.mtl")
            obj_path = os.path.join(tmp, "avatar.obj")
            with open(mtl_path, "w", encoding="utf-8") as f:
                f.write("newmtl Body\nKd 1 1 1\nnewmtl Hair\nKd 0.5 0.5 1\n")
            with open(obj_path, "w", encoding="utf-8") as f:
                f.write(
                    "mtllib avatar.mtl\n"
                    "o BodyMesh\n"
                    "usemtl Body\n"
                    "v 0 0 0\nv 2 0 0\nv 2 2 0\nv 0 2 0\n"
                    "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
                    "f 1/1 2/2 3/3 4/4\n"
                    "o HairMesh\n"
                    "usemtl Hair\n"
                    "v 0 2 0\nv 1 2 0\nv 0.5 4 0\n"
                    "vt 0 0\nvt 1 0\nvt 0.5 1\n"
                    "f 5/5 6/6 7/7\n"
                )

            scene = load_model_via_helper(obj_path, helper_exe=exe)
            self.assertEqual(scene.file_name, "avatar.obj")
            self.assertEqual(len(scene.materials), 2)
            self.assertEqual([m.name for m in scene.materials], ["Body", "Hair"])
            self.assertEqual(len(scene.objects), 2)
            self.assertEqual(scene.objects[0].name, "BodyMesh")
            self.assertEqual(scene.objects[0].triangle_count, 2)
            # Quad welded to 4 vertices and precomputed 5 wireframe edges (10 indices)
            self.assertEqual(scene.objects[0].chunks[0].vertex_count, 4)
            self.assertEqual(scene.objects[0].chunks[0].wire_index_count, 10)
            self.assertEqual(scene.objects[1].name, "HairMesh")
            self.assertEqual(scene.objects[1].triangle_count, 1)

    def test_sparse_blendshapes_combine_and_reset_cleanly(self) -> None:
        base = array("f", [0.0] * (3 * VERTEX_STRIDE_FLOATS))
        base[0], base[1], base[2] = 1.0, 2.0, 3.0
        base[VERTEX_STRIDE_FLOATS + 0] = 4.0
        work = array("f", base)
        dirty = set()
        morph_map = {
            0: [(0, 0.0, -1.0, 0.0)],
            1: [(0, 0.5, 0.0, 0.0), (1, 0.0, 2.0, 0.0)],
        }

        rng1 = apply_sparse_blendshapes(base, work, dirty, morph_map, {0: 0.5, 1: 1.0})
        self.assertEqual(rng1, (0, 1))
        self.assertAlmostEqual(work[0], 1.5, places=5)
        self.assertAlmostEqual(work[1], 1.5, places=5)
        self.assertAlmostEqual(work[VERTEX_STRIDE_FLOATS + 1], 2.0, places=5)
        self.assertEqual(dirty, {0, 1})

        # Reset back to base touches previously dirty range, subsequent call returns None
        rng2 = apply_sparse_blendshapes(base, work, dirty, morph_map, {})
        self.assertEqual(rng2, (0, 1))
        self.assertAlmostEqual(work[0], 1.0, places=5)
        self.assertAlmostEqual(work[1], 2.0, places=5)
        self.assertAlmostEqual(work[VERTEX_STRIDE_FLOATS + 1], 0.0, places=5)
        self.assertEqual(dirty, set())

        rng3 = apply_sparse_blendshapes(base, work, dirty, morph_map, {})
        self.assertIsNone(rng3)

    def test_strip_ranges_and_dirty_crc_detection(self) -> None:
        self.assertEqual(
            compute_strip_ranges(4096, 512),
            [(y, 512) for y in range(0, 4096, 512)],
        )
        self.assertEqual(compute_strip_ranges(1000, 512), [(0, 512), (512, 488)])

        strip_a = bytearray(b"\x10" * (2048 * 4))
        strip_b = bytearray(strip_a)
        crc_bytes = fast_strip_crc(bytes(strip_a))
        self.assertEqual(crc_bytes, fast_strip_crc(strip_b))
        self.assertEqual(crc_bytes, fast_strip_crc(memoryview(strip_a)))
        self.assertEqual(fast_strip_crc(strip_a), fast_strip_crc(strip_b))

        # Mutate a single pixel aligned on stride boundary -> CRC changes
        strip_b[128] = 0x99
        self.assertNotEqual(fast_strip_crc(strip_a), fast_strip_crc(strip_b))

    def test_compute_union_bounds_rect_and_threshold(self) -> None:
        self.assertIsNone(compute_union_bounds_rect(None, None, 2048, 2048))
        self.assertEqual(
            compute_union_bounds_rect((100, 100, 40, 40), (150, 110, 30, 30), 2048, 2048, pad=32),
            (68, 68, 144, 104),
        )
        self.assertEqual(
            compute_union_bounds_rect((0, 0, 20, 20), None, 2048, 2048, pad=32),
            (0, 0, 52, 52),
        )
        # Union larger than 50% of canvas returns None -> strip fallback
        self.assertIsNone(
            compute_union_bounds_rect((0, 0, 1500, 1500), (0, 0, 1500, 1500), 2048, 2048)
        )

    def test_viewport_and_texture_caps_and_rect_alignment(self) -> None:
        self.assertEqual(compute_viewport_target_size(3840, 2160, "native"), (3840, 2160))
        self.assertEqual(compute_viewport_target_size(3840, 2160, "1080p"), (1920, 1080))
        self.assertEqual(compute_viewport_target_size(3840, 2160, "720p"), (1280, 720))
        self.assertEqual(compute_viewport_target_size(1200, 900, "1080p"), (1200, 900))  # never upscales
        self.assertEqual(compute_viewport_target_size(1000, 800, "50%"), (500, 400))

        self.assertEqual(compute_tex_divisor(4096, 4096, 0), 1)
        self.assertEqual(compute_tex_divisor(4096, 4096, 2048), 2)
        self.assertEqual(compute_tex_divisor(4096, 4096, 1024), 4)

        # 4K -> 2K alignment (div=2)
        aligned = align_rect_to_divisor(101, 203, 55, 71, 4096, 4096, 2)
        self.assertIsNotNone(aligned)
        sx, sy, sw, sh, dx, dy, dw, dh = aligned  # type: ignore[misc]
        self.assertEqual((sx % 2, sy % 2, sw % 2, sh % 2), (0, 0, 0, 0))
        self.assertEqual((dx, dy, dw, dh), (sx // 2, sy // 2, sw // 2, sh // 2))

        # Mirror expansion (X, Y, XY)
        self.assertEqual(expand_mirrored_rects((10, 20, 50, 40), 1000, 1000, False, False), [(10, 20, 50, 40)])
        self.assertEqual(
            expand_mirrored_rects((10, 20, 50, 40), 1000, 1000, True, False),
            [(10, 20, 50, 40), (940, 20, 50, 40)],
        )
        self.assertEqual(
            len(expand_mirrored_rects((10, 20, 50, 40), 1000, 1000, True, True)),
            4,
        )

    def test_angle_libglesv2_binds_required_symbols(self) -> None:
        angle_path = r"C:\Program Files\Krita (x64)\bin\libGLESv2.dll"
        if not os.path.exists(angle_path):
            self.skipTest("Krita ANGLE libGLESv2.dll not present")
        backend = create_gl_backend(is_gles=True)
        self.assertTrue(backend.is_gles)
        self.assertIsNotNone(backend.glViewport)
        self.assertIsNotNone(backend.glDrawElements)
        self.assertIsNotNone(backend.glBindTexture)
        self.assertIsNotNone(backend.glActiveTexture)
        self.assertIsNotNone(backend.glBindFramebuffer)
        self.assertIsNotNone(backend.glGenTextures)
        self.assertIsNotNone(backend.glDeleteTextures)
        self.assertIsNotNone(backend.glTexParameteri)
        self.assertIsNotNone(backend.glPixelStorei)
        self.assertIsNotNone(backend.glTexImage2D)
        self.assertIsNotNone(backend.glTexSubImage2D)

    def test_tile_grid_chunked_strokes_rect_merge_and_adaptive_debounce(self) -> None:
        self.assertEqual(
            compute_tile_grid(1024, 1024, 512),
            [(0, 0, 512, 512), (512, 0, 512, 512), (0, 512, 512, 512), (512, 512, 512, 512)],
        )
        self.assertEqual(
            compute_tile_grid(600, 300, 512),
            [(0, 0, 512, 300), (512, 0, 88, 300)],
        )
        self.assertEqual(compute_tile_grid(0, 512, 512), [])

        # Diagonal stroke splits into multiple overlapping small chunks capped at max_chunks
        chunks = []
        prev = None
        for step in range(0, 1800, 120):
            pt = (float(step), float(step))
            append_stroke_point(chunks, prev, pt[0], pt[1], max_span=256.0, max_chunks=6)
            prev = pt
        self.assertEqual(len(chunks), 6)
        self.assertLessEqual(chunks[0][2] - chunks[0][0], 256.0)
        self.assertGreater(chunks[-1][2] - chunks[-1][0], 256.0)
        self.assertEqual(chunks[1][0], chunks[0][2])

        # Overlapping & nearby rects merge cleanly, disjoint rects stay separate
        merged = merge_overlapping_rects(
            [(0, 0, 100, 100), (110, 20, 80, 80), (500, 500, 64, 64)],
            gap=16,
        )
        self.assertEqual(merged, [(0, 0, 190, 100), (500, 500, 64, 64)])

        self.assertEqual(compute_adaptive_debounce_ms(80, 15.0), 80)
        scaled = compute_adaptive_debounce_ms(80, 60.0)
        self.assertGreater(scaled, 80)
        self.assertLessEqual(scaled, 350)
        self.assertEqual(compute_adaptive_debounce_ms(80, 9999.0), 300)

    def test_resolve_gl_pixel_data_zero_copy_and_size_guards(self) -> None:
        raw_ba = bytearray(b"\x11\x22\x33\x44" * 16)
        gl_arg, keep_alive = resolve_gl_pixel_data(raw_ba, 4, 4)
        self.assertIs(keep_alive, raw_ba)
        self.assertIsNotNone(gl_arg)
        src_addr = ctypes.addressof((ctypes.c_ubyte * len(raw_ba)).from_buffer(raw_ba))
        self.assertEqual(ctypes.addressof(gl_arg), src_addr)  # type: ignore[arg-type]

        raw_bytes = bytes(raw_ba)
        gl_b, keep_b = resolve_gl_pixel_data(raw_bytes, 4, 4)
        self.assertIs(gl_b, raw_bytes)
        self.assertIs(keep_b, raw_bytes)

        self.assertEqual(resolve_gl_pixel_data(raw_ba, 8, 8), (None, None))
        self.assertEqual(resolve_gl_pixel_data(None, 4, 4), (None, None))

    def test_format_open_document_labels_and_disambiguation(self) -> None:
        raw_docs = [
            ("d1", r"C:\art\avatar_body.kra", "", 4096, 4096),
            ("d2", r"C:\art\v1\eye.png", "", 1024, 1024),
            ("d3", r"C:\art\v2\eye.png", "", 2048, 2048),
            ("d4", "", "", 2048, 2048),
            ("d5", "", "Untitled", 1024, 1024),
            ("d6", "", "Sketch Custom", 512, 512),
        ]
        formatted = format_open_document_labels(raw_docs)
        self.assertEqual(
            [label for _, label, _, _ in formatted],
            [
                "avatar_body.kra",
                "v1/eye.png",
                "v2/eye.png",
                "Untitled #1",
                "Untitled #2",
                "Sketch Custom",
            ],
        )

    def test_extract_material_uv_edges_and_presets_roundtrip(self) -> None:
        verts = struct.pack(
            "<" + "f" * (3 * VERTEX_STRIDE_FLOATS),
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.2,
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.8,
            0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.9, 0.4,
        )
        tri = struct.pack("<HHH", 0, 1, 2)
        chunk_body = MeshChunkData(material_id=0, vertex_count=3, index_count=3, vertex_bytes=verts, index_bytes=tri)
        chunk_other = MeshChunkData(material_id=1, vertex_count=3, index_count=3, vertex_bytes=verts, index_bytes=tri)
        scene = SceneData(
            file_name="test.fbx",
            materials=[MaterialSlotData(id=0, name="Body"), MaterialSlotData(id=1, name="Hair")],
            objects=[
                ObjectData(id=0, name="BodyMesh", triangle_count=1, chunks=[chunk_body, chunk_other], material_ids=[0, 1]),
                ObjectData(id=1, name="RemovedBody", triangle_count=1, chunks=[chunk_body], material_ids=[0]),
            ],
        )
        edges = extract_material_uv_edges(scene, mat_id=0, removed_obj_ids={1})
        self.assertEqual(len(edges), 3)
        self.assertAlmostEqual(edges[0][0], 0.1, places=5)
        self.assertAlmostEqual(edges[0][1], 0.2, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            model_path = os.path.join(tmp, "avatar.fbx")
            payload = {"version": 1, "materials": {"Body": {"kind": "krita", "source": "x.kra"}}}
            p = save_model_preset(model_path, payload, presets_dir=tmp)
            self.assertTrue(os.path.isfile(p))
            self.assertEqual(load_model_preset(model_path, presets_dir=tmp), payload)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write("{corrupt json")
            self.assertIsNone(load_model_preset(model_path, presets_dir=tmp))
            self.assertTrue(delete_model_preset(model_path, presets_dir=tmp))
            self.assertFalse(delete_model_preset(model_path, presets_dir=tmp))

    def test_compute_visible_material_counts(self) -> None:
        scene = SceneData(
            file_name="avatar.fbx",
            materials=[
                MaterialSlotData(id=0, name="body_skin"),
                MaterialSlotData(id=1, name="body_eyes"),
                MaterialSlotData(id=2, name="hair_main"),
            ],
            objects=[
                ObjectData(id=10, name="Body", triangle_count=2, material_ids=[0, 1, 0], chunks=[]),
                ObjectData(id=11, name="Hair", triangle_count=2, material_ids=[2, 0], chunks=[]),
            ],
        )
        self.assertEqual(compute_visible_material_counts(scene, {10, 11}), {0: 2, 1: 1, 2: 1})
        # Only Body visible -> Hair material hidden and shared count drops to 1
        self.assertEqual(compute_visible_material_counts(scene, {10}), {0: 1, 1: 1})
        self.assertEqual(compute_visible_material_counts(scene, set()), {})


if __name__ == "__main__":
    unittest.main()
