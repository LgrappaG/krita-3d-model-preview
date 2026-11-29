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
        normalize_scene, weld_and_split_triangles, write_k3m_file, K3M_MAGIC, MAX_CHUNK_VERTICES,
        RawBlendShape, RawObject, RawPart, RawScene, Vertex,
    };
    use super::loaders::load_model_to_scene;
    use std::collections::HashMap;
    use std::fs;

    #[test]
    fn parses_multi_object_multi_material_obj_and_welds_k3m2() {
        let tmp_dir = std::env::temp_dir().join("krita_3d_loader_test_obj_k3m2");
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

        write_k3m_file(&scene, &k3m_path).expect("K3M2 write succeeds");
        let bytes = fs::read(&k3m_path).unwrap();
        assert_eq!(&bytes[0..4], K3M_MAGIC);
        let json_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let manifest: serde_json::Value =
            serde_json::from_slice(&bytes[8..8 + json_len]).unwrap();
        assert_eq!(manifest["objects"].as_array().unwrap().len(), 2);
        assert_eq!(manifest["materials"].as_array().unwrap().len(), 2);

        // Quad has 2 triangles sharing 2 vertices -> must weld to 4 vertices and 5 edges (10 indices)
        let body_chunk = &manifest["objects"][0]["chunks"][0];
        assert_eq!(body_chunk["vertexCount"], 4);
        assert_eq!(body_chunk["indexCount"], 6);
        assert_eq!(body_chunk["wireIndexCount"], 10);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn scales_and_writes_sparse_blendshape_deltas_in_k3m2() {
        let tmp_dir = std::env::temp_dir().join("krita_3d_loader_test_bs");
        let _ = fs::create_dir_all(&tmp_dir);
        let k3m_path = tmp_dir.join("blink.k3m");

        let v0 = Vertex {
            pos: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            src_vertex_index: 10,
        };
        let v1 = Vertex {
            pos: [4.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [1.0, 0.0],
            src_vertex_index: 11,
        };
        let v2 = Vertex {
            pos: [4.0, 4.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [1.0, 1.0],
            src_vertex_index: 12,
        };
        let v3 = Vertex {
            pos: [0.0, 4.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 1.0],
            src_vertex_index: 13,
        };

        let mut deltas = HashMap::new();
        // Vertex 12 moves down by -2.0 in raw units -> -1.0 after scale (4.0 -> 2.0 => scale = 0.5)
        deltas.insert(12, [0.0, -2.0, 0.0]);

        let mut scene = RawScene {
            file_name: "face.fbx".to_string(),
            materials: vec!["Face".to_string()],
            objects: vec![RawObject {
                id: 0,
                name: "Body".to_string(),
                parts: vec![RawPart {
                    material_id: 0,
                    triangles: vec![[v0, v1, v2], [v0, v2, v3]],
                }],
                blendshapes: vec![RawBlendShape {
                    name: "Blink".to_string(),
                    default_weight: 0.0,
                    deltas,
                }],
            }],
        };

        normalize_scene(&mut scene);
        write_k3m_file(&scene, &k3m_path).expect("write succeeds");

        let bytes = fs::read(&k3m_path).unwrap();
        let json_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let blob = &bytes[8 + json_len..];
        let manifest: serde_json::Value =
            serde_json::from_slice(&bytes[8..8 + json_len]).unwrap();

        assert_eq!(manifest["objects"][0]["blendshapes"][0]["name"], "Blink");
        let md = &manifest["objects"][0]["chunks"][0]["morphDeltas"][0];
        assert_eq!(md["blendshapeIndex"], 0);
        assert_eq!(md["entryCount"], 1);
        assert_eq!(md["byteLen"], 16);

        let off = md["offset"].as_u64().unwrap() as usize;
        let chunk_v_idx = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap());
        let dy = f32::from_le_bytes(blob[off + 8..off + 12].try_into().unwrap());
        assert_eq!(chunk_v_idx, 2);
        assert!((dy - (-1.0)).abs() < 1e-5, "dy was {dy}");

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn splits_meshes_exceeding_u16_vertex_limit() {
        // Generate 25,000 triangles with unique positions -> 75,000 unique welded vertices
        let mut tris = Vec::with_capacity(25_000);
        for i in 0..25_000u32 {
            let x = i as f32;
            tris.push([
                Vertex {
                    pos: [x, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                    src_vertex_index: i * 3,
                },
                Vertex {
                    pos: [x + 0.5, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [1.0, 0.0],
                    src_vertex_index: i * 3 + 1,
                },
                Vertex {
                    pos: [x, 1.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 1.0],
                    src_vertex_index: i * 3 + 2,
                },
            ]);
        }
        let chunks = weld_and_split_triangles(&tris, MAX_CHUNK_VERTICES);
        assert_eq!(chunks.len(), 2);
        for chunk in chunks {
            assert!(chunk.vertices.len() <= MAX_CHUNK_VERTICES);
            assert!(chunk
                .indices
                .iter()
                .all(|&idx| (idx as usize) < chunk.vertices.len()));
        }
    }
}
