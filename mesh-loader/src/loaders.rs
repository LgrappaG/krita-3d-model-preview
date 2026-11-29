use crate::k3m::{
    compute_face_normal, normalize_scene, MaterialRegistry, RawBlendShape, RawObject, RawPart,
    RawScene, Vertex,
};
use std::collections::HashMap;
use std::path::Path;

pub fn load_model_to_scene(input_path: &Path) -> Result<RawScene, String> {
    let ext = input_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .ok_or_else(|| "Model file has no extension".to_string())?;

    let file_name = input_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model")
        .to_string();

    let mut scene = match ext.as_str() {
        "fbx" => load_fbx(input_path, file_name)?,
        "glb" | "gltf" => load_gltf(input_path, file_name)?,
        "obj" => load_obj(input_path, file_name)?,
        _ => {
            return Err(format!(
                "Unsupported model extension '.{ext}'. Supported: .fbx, .glb, .gltf, .obj"
            ))
        }
    };

    normalize_scene(&mut scene);
    Ok(scene)
}

fn transform_pos_ufbx(m: &ufbx::Matrix, v: ufbx::Vec3) -> [f32; 3] {
    let p = ufbx::transform_position(m, v);
    [p.x as f32, p.y as f32, p.z as f32]
}

fn transform_dir_ufbx(m: &ufbx::Matrix, v: ufbx::Vec3) -> [f32; 3] {
    let d = ufbx::transform_direction(m, v);
    [d.x as f32, d.y as f32, d.z as f32]
}

fn extract_fbx_blendshapes(mesh: &ufbx::Mesh, world_mat: &ufbx::Matrix) -> Vec<RawBlendShape> {
    let mut out: Vec<RawBlendShape> = Vec::new();
    let mut shape_counter = 0usize;

    for deformer in &mesh.blend_deformers {
        for channel in &deformer.channels {
            let shape_ref = channel
                .target_shape
                .as_ref()
                .or_else(|| channel.keyframes.last().map(|kf| &kf.shape));
            let Some(shape) = shape_ref else {
                continue;
            };

            shape_counter += 1;
            let ch_name = channel.element.name.trim();
            let sh_name = shape.element.name.trim();
            let name = if !ch_name.is_empty() {
                ch_name.to_string()
            } else if !sh_name.is_empty() {
                sh_name.to_string()
            } else {
                format!("Shape_{shape_counter}")
            };

            let count = shape.offset_vertices.len().min(shape.position_offsets.len());
            if count == 0 {
                continue;
            }

            let has_weights = shape.offset_weights.len() == count;
            let mut deltas: HashMap<u32, [f32; 3]> = HashMap::with_capacity(count);
            for i in 0..count {
                let src_v = shape.offset_vertices[i];
                let mut d = transform_dir_ufbx(world_mat, shape.position_offsets[i]);
                if has_weights {
                    let w = shape.offset_weights[i] as f32;
                    d[0] *= w;
                    d[1] *= w;
                    d[2] *= w;
                }
                let entry = deltas.entry(src_v).or_insert([0.0, 0.0, 0.0]);
                entry[0] += d[0];
                entry[1] += d[1];
                entry[2] += d[2];
            }

            if deltas.is_empty() {
                continue;
            }

            out.push(RawBlendShape {
                name,
                default_weight: (channel.weight as f32).clamp(0.0, 1.0),
                deltas,
            });
        }
    }

    out
}

fn load_fbx(path: &Path, file_name: String) -> Result<RawScene, String> {
    let path_str = path
        .to_str()
        .ok_or_else(|| "FBX path contains invalid UTF-8".to_string())?;

    let scene = ufbx::load_file(path_str, ufbx::LoadOpts::default())
        .map_err(|e| format!("Failed to load FBX: {}", e.description))?;

    let mut mat_reg = MaterialRegistry::default();
    let mut objects: Vec<RawObject> = Vec::new();
    let mut next_obj_id: u32 = 0;

    for node in &scene.nodes {
        let Some(mesh) = node.mesh.as_ref() else {
            continue;
        };

        let world_mat = node.geometry_to_world;
        let normal_mat = ufbx::matrix_for_normals(&world_mat);
        let has_uv = mesh.vertex_uv.exists;
        let has_normal = mesh.vertex_normal.exists;
        let has_vertex_indices = !mesh.vertex_indices.is_empty();

        let mut tris_by_mat: HashMap<u32, Vec<[Vertex; 3]>> = HashMap::new();
        let mut tri_indices: Vec<u32> = vec![0; mesh.max_face_triangles * 3];

        let mut resolve_mat_id = |face_idx: usize| -> u32 {
            let local_slot = if face_idx < mesh.face_material.len() {
                mesh.face_material[face_idx] as usize
            } else {
                0
            };

            let mat_name = node
                .materials
                .get(local_slot)
                .map(|m| m.element.name.as_ref())
                .or_else(|| mesh.materials.get(local_slot).map(|m| m.element.name.as_ref()))
                .unwrap_or("Default");

            mat_reg.get_or_insert(mat_name)
        };

        for (face_idx, face) in mesh.faces.iter().enumerate() {
            let num_tris = mesh.triangulate_face(&mut tri_indices, *face) as usize;
            if num_tris == 0 {
                continue;
            }
            let mat_id = resolve_mat_id(face_idx);
            let bucket = tris_by_mat.entry(mat_id).or_default();

            for t in 0..num_tris {
                let mut tri_verts = [Vertex {
                    pos: [0.0; 3],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                    src_vertex_index: 0,
                }; 3];

                for k in 0..3 {
                    let corner = tri_indices[t * 3 + k] as usize;
                    let raw_p = mesh.vertex_position[corner];
                    let pos = transform_pos_ufbx(&world_mat, raw_p);

                    let normal = if has_normal {
                        transform_dir_ufbx(&normal_mat, mesh.vertex_normal[corner])
                    } else {
                        [0.0, 0.0, 0.0]
                    };

                    let uv = if has_uv {
                        let raw_uv = mesh.vertex_uv[corner];
                        [raw_uv.x as f32, raw_uv.y as f32]
                    } else {
                        [0.0, 0.0]
                    };

                    let src_vertex_index = if has_vertex_indices && corner < mesh.vertex_indices.len() {
                        mesh.vertex_indices[corner]
                    } else {
                        corner as u32
                    };

                    tri_verts[k] = Vertex {
                        pos,
                        normal,
                        uv,
                        src_vertex_index,
                    };
                }

                if !has_normal {
                    let fnrm = compute_face_normal(
                        tri_verts[0].pos,
                        tri_verts[1].pos,
                        tri_verts[2].pos,
                    );
                    for v in &mut tri_verts {
                        v.normal = fnrm;
                    }
                }

                bucket.push(tri_verts);
            }
        }

        if tris_by_mat.is_empty() {
            continue;
        }

        let mut parts: Vec<RawPart> = tris_by_mat
            .into_iter()
            .map(|(material_id, triangles)| RawPart {
                material_id,
                triangles,
            })
            .collect();
        parts.sort_by_key(|p| p.material_id);

        let obj_name = {
            let n = node.element.name.trim();
            if n.is_empty() {
                format!("Object_{}", next_obj_id + 1)
            } else {
                n.to_string()
            }
        };

        let blendshapes = extract_fbx_blendshapes(mesh, &world_mat);

        objects.push(RawObject {
            id: next_obj_id,
            name: obj_name,
            parts,
            blendshapes,
        });
        next_obj_id += 1;
    }

    if objects.is_empty() {
        return Err("No mesh geometry found in FBX file".to_string());
    }

    Ok(RawScene {
        file_name,
        materials: mat_reg.into_vec(),
        objects,
    })
}

fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = a[0][r] * b[c][0]
                + a[1][r] * b[c][1]
                + a[2][r] * b[c][2]
                + a[3][r] * b[c][3];
        }
    }
    out
}

fn mat4_transform_pos(m: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

fn mat4_transform_dir(m: &[[f32; 4]; 4], d: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * d[0] + m[1][0] * d[1] + m[2][0] * d[2],
        m[0][1] * d[0] + m[1][1] * d[1] + m[2][1] * d[2],
        m[0][2] * d[0] + m[1][2] * d[1] + m[2][2] * d[2],
    ]
}

fn parse_gltf_target_names(mesh: &gltf::Mesh<'_>) -> Vec<String> {
    let Some(extras) = mesh.extras() else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(extras.get()) else {
        return Vec::new();
    };
    val.get("targetNames")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn load_gltf(path: &Path, file_name: String) -> Result<RawScene, String> {
    let (doc, buffers, _images) =
        gltf::import(path).map_err(|e| format!("Failed to load glTF/GLB: {e}"))?;

    let mut mat_reg = MaterialRegistry::default();
    let mut objects: Vec<RawObject> = Vec::new();
    let mut next_obj_id: u32 = 0;

    let identity: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    fn visit_node(
        node: gltf::Node<'_>,
        parent_xf: [[f32; 4]; 4],
        buffers: &[gltf::buffer::Data],
        mat_reg: &mut MaterialRegistry,
        objects: &mut Vec<RawObject>,
        next_obj_id: &mut u32,
    ) {
        let local_xf = node.transform().matrix();
        let world_xf = mat4_mul(parent_xf, local_xf);

        if let Some(mesh) = node.mesh() {
            let mut parts_by_mat: HashMap<u32, Vec<[Vertex; 3]>> = HashMap::new();
            let target_names = parse_gltf_target_names(&mesh);
            let default_weights: Vec<f32> = mesh.weights().map(|w| w.to_vec()).unwrap_or_default();
            let mut blendshapes: Vec<RawBlendShape> = Vec::new();
            let mut prim_vert_base: u32 = 0;

            for prim in mesh.primitives() {
                if prim.mode() != gltf::mesh::Mode::Triangles {
                    continue;
                }
                let reader = prim.reader(|b| Some(&buffers[b.index()]));
                let Some(positions_iter) = reader.read_positions() else {
                    continue;
                };
                let positions: Vec<[f32; 3]> = positions_iter
                    .map(|p| mat4_transform_pos(&world_xf, p))
                    .collect();

                let normals: Option<Vec<[f32; 3]>> = reader
                    .read_normals()
                    .map(|iter| iter.map(|n| mat4_transform_dir(&world_xf, n)).collect());

                // Flip glTF top-left UV (v = 1 - v) to canonical bottom-left OpenGL UV
                let uvs: Option<Vec<[f32; 2]>> = reader
                    .read_tex_coords(0)
                    .map(|tc| tc.into_f32().map(|uv| [uv[0], 1.0 - uv[1]]).collect());

                let indices: Vec<u32> = match reader.read_indices() {
                    Some(idx_reader) => idx_reader.into_u32().collect(),
                    None => (0..positions.len() as u32).collect(),
                };

                for (target_idx, (pos_opt, _, _)) in reader.read_morph_targets().enumerate() {
                    while blendshapes.len() <= target_idx {
                        let idx = blendshapes.len();
                        let name = target_names
                            .get(idx)
                            .cloned()
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or_else(|| format!("Shape_{}", idx + 1));
                        let dw = default_weights.get(idx).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                        blendshapes.push(RawBlendShape {
                            name,
                            default_weight: dw,
                            deltas: HashMap::new(),
                        });
                    }
                    if let Some(pos_deltas) = pos_opt {
                        let bs = &mut blendshapes[target_idx];
                        for (local_idx, raw_d) in pos_deltas.enumerate() {
                            if local_idx >= positions.len() {
                                break;
                            }
                            let d = mat4_transform_dir(&world_xf, raw_d);
                            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 1e-12 {
                                bs.deltas.insert(prim_vert_base + local_idx as u32, d);
                            }
                        }
                    }
                }

                let mat_name = prim.material().name().unwrap_or("Default");
                let mat_id = mat_reg.get_or_insert(mat_name);
                let bucket = parts_by_mat.entry(mat_id).or_default();

                for tri in indices.chunks_exact(3) {
                    let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                        continue;
                    }
                    let face_norm =
                        compute_face_normal(positions[i0], positions[i1], positions[i2]);

                    let make_v = |idx: usize| Vertex {
                        pos: positions[idx],
                        normal: normals
                            .as_ref()
                            .and_then(|ns| ns.get(idx).copied())
                            .unwrap_or(face_norm),
                        uv: uvs
                            .as_ref()
                            .and_then(|us| us.get(idx).copied())
                            .unwrap_or([0.0, 0.0]),
                        src_vertex_index: prim_vert_base + idx as u32,
                    };

                    bucket.push([make_v(i0), make_v(i1), make_v(i2)]);
                }

                prim_vert_base = prim_vert_base.saturating_add(positions.len() as u32);
            }

            if !parts_by_mat.is_empty() {
                let mut parts: Vec<RawPart> = parts_by_mat
                    .into_iter()
                    .map(|(material_id, triangles)| RawPart {
                        material_id,
                        triangles,
                    })
                    .collect();
                parts.sort_by_key(|p| p.material_id);

                let obj_name = node
                    .name()
                    .or_else(|| mesh.name())
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("Object_{}", *next_obj_id + 1));

                blendshapes.retain(|bs| !bs.deltas.is_empty());

                objects.push(RawObject {
                    id: *next_obj_id,
                    name: obj_name,
                    parts,
                    blendshapes,
                });
                *next_obj_id += 1;
            }
        }

        for child in node.children() {
            visit_node(child, world_xf, buffers, mat_reg, objects, next_obj_id);
        }
    }

    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        for node in scene.nodes() {
            visit_node(
                node,
                identity,
                &buffers,
                &mut mat_reg,
                &mut objects,
                &mut next_obj_id,
            );
        }
    }

    if objects.is_empty() {
        return Err("No mesh geometry found in glTF/GLB file".to_string());
    }

    Ok(RawScene {
        file_name,
        materials: mat_reg.into_vec(),
        objects,
    })
}

fn load_obj(path: &Path, file_name: String) -> Result<RawScene, String> {
    let opts = tobj::LoadOptions {
        triangulate: true,
        single_index: true,
        ..Default::default()
    };

    let (models, materials_res) =
        tobj::load_obj(path, &opts).map_err(|e| format!("Failed to load OBJ: {e}"))?;
    let obj_materials = materials_res.unwrap_or_default();

    let mut mat_reg = MaterialRegistry::default();
    let mut objects: Vec<RawObject> = Vec::new();

    for (idx, model) in models.into_iter().enumerate() {
        let mesh = model.mesh;
        if mesh.indices.is_empty() || mesh.positions.is_empty() {
            continue;
        }

        let mat_name = mesh
            .material_id
            .and_then(|mid| obj_materials.get(mid))
            .map(|m| m.name.as_str())
            .filter(|n| !n.trim().is_empty())
            .unwrap_or_else(|| {
                if model.name.trim().is_empty() {
                    "Default"
                } else {
                    model.name.as_str()
                }
            });

        let mat_id = mat_reg.get_or_insert(mat_name);
        let vert_count = mesh.positions.len() / 3;
        let has_normals = mesh.normals.len() / 3 == vert_count;
        let has_uvs = mesh.texcoords.len() / 2 == vert_count;

        let mut triangles: Vec<[Vertex; 3]> = Vec::with_capacity(mesh.indices.len() / 3);
        for tri in mesh.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= vert_count || i1 >= vert_count || i2 >= vert_count {
                continue;
            }
            let pos_at = |i: usize| {
                [
                    mesh.positions[i * 3],
                    mesh.positions[i * 3 + 1],
                    mesh.positions[i * 3 + 2],
                ]
            };
            let face_norm = compute_face_normal(pos_at(i0), pos_at(i1), pos_at(i2));
            let make_v = |i: usize| Vertex {
                pos: pos_at(i),
                normal: if has_normals {
                    [
                        mesh.normals[i * 3],
                        mesh.normals[i * 3 + 1],
                        mesh.normals[i * 3 + 2],
                    ]
                } else {
                    face_norm
                },
                uv: if has_uvs {
                    [mesh.texcoords[i * 2], mesh.texcoords[i * 2 + 1]]
                } else {
                    [0.0, 0.0]
                },
                src_vertex_index: i as u32,
            };
            triangles.push([make_v(i0), make_v(i1), make_v(i2)]);
        }

        if triangles.is_empty() {
            continue;
        }

        let obj_name = {
            let n = model.name.trim();
            if n.is_empty() {
                format!("Object_{}", idx + 1)
            } else {
                n.to_string()
            }
        };

        objects.push(RawObject {
            id: objects.len() as u32,
            name: obj_name,
            parts: vec![RawPart {
                material_id: mat_id,
                triangles,
            }],
            blendshapes: Vec::new(),
        });
    }

    if objects.is_empty() {
        return Err("No mesh geometry found in OBJ file".to_string());
    }

    Ok(RawScene {
        file_name,
        materials: mat_reg.into_vec(),
        objects,
    })
}
