import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from krita_3d_bridge.gl_backend import create_gl_backend  # noqa: E402
from krita_3d_bridge.mesh_data import (  # noqa: E402
    build_wireframe_indices_u16,
    find_loader_executable,
    load_model_via_helper,
)


class MeshDataAndGLTests(unittest.TestCase):
    def test_wireframe_deduplicates_shared_edges(self) -> None:
        # Two triangles sharing edge (1, 2): 0-1-2 and 2-1-3 => 5 unique edges
        tri_bytes = struct.pack("<HHHHHH", 0, 1, 2, 2, 1, 3)
        wire_bytes = build_wireframe_indices_u16(tri_bytes)
        self.assertEqual(len(wire_bytes), 5 * 2 * 2)  # 5 edges * 2 vertices * 2 bytes

    def test_end_to_end_rust_loader_and_python_k3m_parser(self) -> None:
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
            self.assertEqual(scene.objects[1].name, "HairMesh")
            self.assertEqual(scene.objects[1].triangle_count, 1)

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


if __name__ == "__main__":
    unittest.main()
