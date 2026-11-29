use serde::Serialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const K3M_MAGIC: &[u8; 4] = b"K3M1";
pub const MAX_CHUNK_VERTICES: usize = 65_535;

#[derive(Debug, Clone, Copy)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

#[derive(Debug, Clone)]
pub struct RawPart {
    pub material_id: u32,
    pub triangles: Vec<[Vertex; 3]>,
}

#[derive(Debug, Clone)]
pub struct RawObject {
    pub id: u32,
    pub name: String,
    pub parts: Vec<RawPart>,
}

#[derive(Debug, Clone)]
pub struct RawScene {
    pub file_name: String,
    pub materials: Vec<String>,
    pub objects: Vec<RawObject>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct K3mMaterial {
    pub id: u32,
    pub name: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct K3mChunk {
    pub material_id: u32,
    pub vertex_count: u32,
    pub index_count: u32,
    pub vertex_offset: u64,
    pub vertex_byte_len: u64,
    pub index_offset: u64,
    pub index_byte_len: u64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct K3mObject {
    pub id: u32,
    pub name: String,
    pub triangle_count: u32,
    pub material_ids: Vec<u32>,
    pub chunks: Vec<K3mChunk>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct K3mManifest {
    pub file_name: String,
    pub materials: Vec<K3mMaterial>,
    pub objects: Vec<K3mObject>,
}

#[derive(Default)]
pub struct MaterialRegistry {
    names: Vec<String>,
    by_name: HashMap<String, u32>,
}

impl MaterialRegistry {
    pub fn get_or_insert(&mut self, raw_name: &str) -> u32 {
        let trimmed = raw_name.trim();
        let name = if trimmed.is_empty() {
            format!("Material_{}", self.names.len() + 1)
        } else {
            trimmed.to_string()
        };
        if let Some(&id) = self.by_name.get(&name) {
            return id;
        }
        let id = self.names.len() as u32;
        self.names.push(name.clone());
        self.by_name.insert(name, id);
        id
    }

    pub fn into_vec(self) -> Vec<String> {
        self.names
    }
}

pub fn compute_face_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    normalize_vec3(n, [0.0, 1.0, 0.0])
}

pub fn normalize_vec3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return fallback;
    }
    let inv = 1.0 / len_sq.sqrt();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

/// Centers X/Z to 0, aligns min.y to 0, and scales uniformly so max extent == 2.0.
pub fn normalize_scene(scene: &mut RawScene) {
    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    let mut has_verts = false;

    for obj in &scene.objects {
        for part in &obj.parts {
            for tri in &part.triangles {
                for v in tri {
                    has_verts = true;
                    for i in 0..3 {
                        if v.pos[i] < min_v[i] {
                            min_v[i] = v.pos[i];
                        }
                        if v.pos[i] > max_v[i] {
                            max_v[i] = v.pos[i];
                        }
                    }
                }
            }
        }
    }

    if !has_verts {
        return;
    }

    let size_x = max_v[0] - min_v[0];
    let size_y = max_v[1] - min_v[1];
    let size_z = max_v[2] - min_v[2];
    let max_dim = size_x.max(size_y).max(size_z).max(1e-5);
    let scale = 2.0 / max_dim;

    let center_x = (min_v[0] + max_v[0]) * 0.5;
    let base_y = min_v[1];
    let center_z = (min_v[2] + max_v[2]) * 0.5;

    for obj in &mut scene.objects {
        for part in &mut obj.parts {
            for tri in &mut part.triangles {
                let face_fallback = compute_face_normal(tri[0].pos, tri[1].pos, tri[2].pos);
                for v in tri {
                    v.pos = [
                        (v.pos[0] - center_x) * scale,
                        (v.pos[1] - base_y) * scale,
                        (v.pos[2] - center_z) * scale,
                    ];
                    v.normal = normalize_vec3(v.normal, face_fallback);
                }
            }
        }
    }
}

/// Splits triangles into u16-safe chunks (`<= MAX_CHUNK_VERTICES` vertices per chunk).
pub fn split_triangles_into_chunks(
    triangles: &[[Vertex; 3]],
    max_chunk_vertices: usize,
) -> Vec<(Vec<Vertex>, Vec<u16>)> {
    let limit = max_chunk_vertices.clamp(3, MAX_CHUNK_VERTICES);
    let mut chunks: Vec<(Vec<Vertex>, Vec<u16>)> = Vec::new();
    let mut cur_verts: Vec<Vertex> = Vec::new();
    let mut cur_indices: Vec<u16> = Vec::new();

    for tri in triangles {
        if cur_verts.len() + 3 > limit && !cur_verts.is_empty() {
            chunks.push((std::mem::take(&mut cur_verts), std::mem::take(&mut cur_indices)));
        }
        let base = cur_verts.len() as u16;
        cur_verts.extend_from_slice(tri);
        cur_indices.push(base);
        cur_indices.push(base + 1);
        cur_indices.push(base + 2);
    }

    if !cur_verts.is_empty() {
        chunks.push((cur_verts, cur_indices));
    }

    chunks
}

pub fn write_k3m_file(scene: &RawScene, output_path: &Path) -> Result<(), String> {
    let mut blob: Vec<u8> = Vec::new();
    let mut manifest_objects: Vec<K3mObject> = Vec::new();

    for obj in &scene.objects {
        let mut tri_count: u32 = 0;
        let mut mat_ids: Vec<u32> = Vec::new();
        let mut chunks_meta: Vec<K3mChunk> = Vec::new();

        for part in &obj.parts {
            if part.triangles.is_empty() {
                continue;
            }
            if !mat_ids.contains(&part.material_id) {
                mat_ids.push(part.material_id);
            }
            tri_count = tri_count.saturating_add(part.triangles.len() as u32);

            let split = split_triangles_into_chunks(&part.triangles, MAX_CHUNK_VERTICES);
            for (verts, indices) in split {
                let vertex_offset = blob.len() as u64;
                for v in &verts {
                    for f in v.pos.iter().chain(v.normal.iter()).chain(v.uv.iter()) {
                        blob.extend_from_slice(&f.to_le_bytes());
                    }
                }
                let vertex_byte_len = (blob.len() as u64) - vertex_offset;

                let index_offset = blob.len() as u64;
                for idx in &indices {
                    blob.extend_from_slice(&idx.to_le_bytes());
                }
                let index_byte_len = (blob.len() as u64) - index_offset;

                chunks_meta.push(K3mChunk {
                    material_id: part.material_id,
                    vertex_count: verts.len() as u32,
                    index_count: indices.len() as u32,
                    vertex_offset,
                    vertex_byte_len,
                    index_offset,
                    index_byte_len,
                });
            }
        }

        if chunks_meta.is_empty() {
            continue;
        }

        manifest_objects.push(K3mObject {
            id: obj.id,
            name: obj.name.clone(),
            triangle_count: tri_count,
            material_ids: mat_ids,
            chunks: chunks_meta,
        });
    }

    let manifest = K3mManifest {
        file_name: scene.file_name.clone(),
        materials: scene
            .materials
            .iter()
            .enumerate()
            .map(|(i, name)| K3mMaterial {
                id: i as u32,
                name: name.clone(),
            })
            .collect(),
        objects: manifest_objects,
    };

    let json_bytes = serde_json::to_vec(&manifest)
        .map_err(|e| format!("Failed to serialize K3M manifest: {e}"))?;
    let json_len = u32::try_from(json_bytes.len())
        .map_err(|_| "K3M manifest exceeds u32 length".to_string())?;

    let file = File::create(output_path)
        .map_err(|e| format!("Failed to create '{}': {e}", output_path.display()))?;
    let mut writer = BufWriter::new(file);
    writer
        .write_all(K3M_MAGIC)
        .and_then(|_| writer.write_all(&json_len.to_le_bytes()))
        .and_then(|_| writer.write_all(&json_bytes))
        .and_then(|_| writer.write_all(&blob))
        .and_then(|_| writer.flush())
        .map_err(|e| format!("Failed to write '{}': {e}", output_path.display()))
}
