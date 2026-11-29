mod k3m;
mod loaders;

use std::env;
use std::path::Path;
use std::process;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        eprintln!("Usage: krita_3d_loader <input_model_path> <output_k3m_path>");
        process::exit(2);
    }

    let input_path = Path::new(&args[1]);
    let output_path = Path::new(&args[2]);

    let scene = match loaders::load_model_to_scene(input_path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Error loading model: {err}");
            process::exit(1);
        }
    };

    if let Err(err) = k3m::write_k3m_file(&scene, output_path) {
        eprintln!("Error writing K3M output: {err}");
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::k3m::{
        split_triangles_into_chunks, write_k3m_file, K3M_MAGIC, MAX_CHUNK_VERTICES, Vertex,
    };
    use super::loaders::load_model_to_scene;
    use std::fs;

    #[test]
    fn parses_multi_object_multi_material_obj_and_writes_k3m() {
        let tmp_dir = std::env::temp_dir().join("krita_3d_loader_test_obj");
        let _ = fs::create_dir_all(&tmp_dir);
        let obj_path = tmp_dir.join("test_avatar.obj");
        let mtl_path = tmp_dir.join("test_avatar.mtl");
        let k3m_path = tmp_dir.join("test_avatar.k3m");

        fs::write(
            &mtl_path,
            "newmtl BodyMat\nKd 1 1 1\nnewmtl HairMat\nKd 0.5 0.5 1\n",
        )
        .unwrap();

        let obj_src = "\
mtllib test_avatar.mtl
o BodyMesh
usemtl BodyMat
v 0 0 0
v 4 0 0
v 4 4 0
v 0 4 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4

o HairMesh
usemtl HairMat
v 0 4 0
v 2 4 0
v 1 8 0
vt 0 0
vt 1 0
vt 0.5 1
f 5/5 6/6 7/7
";
        fs::write(&obj_path, obj_src).unwrap();

        let scene = load_model_to_scene(&obj_path).expect("OBJ should load cleanly");
        assert_eq!(scene.objects.len(), 2);
        assert_eq!(scene.materials.len(), 2);

        // Verify normalization: min.y == 0 and max extent == 2.0
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for obj in &scene.objects {
            for part in &obj.parts {
                for tri in &part.triangles {
                    for v in tri {
                        min_y = min_y.min(v.pos[1]);
                        max_y = max_y.max(v.pos[1]);
                    }
                }
            }
        }
        assert!((min_y - 0.0).abs() < 1e-4, "min_y was {min_y}");
        assert!((max_y - 2.0).abs() < 1e-4, "max_y was {max_y}");

        write_k3m_file(&scene, &k3m_path).expect("K3M write succeeds");
        let bytes = fs::read(&k3m_path).unwrap();
        assert_eq!(&bytes[0..4], K3M_MAGIC);
        let json_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let manifest: serde_json::Value =
            serde_json::from_slice(&bytes[8..8 + json_len]).unwrap();
        assert_eq!(manifest["objects"].as_array().unwrap().len(), 2);
        assert_eq!(manifest["materials"].as_array().unwrap().len(), 2);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn splits_meshes_exceeding_u16_vertex_limit() {
        // 25,000 triangles = 75,000 vertices > 65,535
        let tri = [
            Vertex {
                pos: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 0.0],
            },
            Vertex {
                pos: [1.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                uv: [1.0, 0.0],
            },
            Vertex {
                pos: [0.0, 1.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 1.0],
            },
        ];
        let tris = vec![tri; 25_000];
        let chunks = split_triangles_into_chunks(&tris, MAX_CHUNK_VERTICES);
        assert_eq!(chunks.len(), 2);
        for (verts, indices) in chunks {
            assert!(verts.len() <= MAX_CHUNK_VERTICES);
            assert!(indices.iter().all(|&idx| (idx as usize) < verts.len()));
        }
    }
}
