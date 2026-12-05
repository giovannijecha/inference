//! Tiny generated test checkpoints, never trained weights or network fixtures.

pub mod dense_reference;
pub mod lfm3;

use std::{
    env, fs,
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

pub const EOS: u32 = 256;
pub const END_OF_TEXT: u32 = 257;
pub const AB: u32 = 258;
pub const VOCAB: usize = 259;
const WIDTH: usize = 32;
const HIDDEN: usize = 64;
const HEAD: usize = 16;
const QUERY: usize = 64;
const KV: usize = 32;
const LAYERS: usize = 2;

#[derive(Clone, Copy, Debug)]
pub enum Encoding {
    F32,
    Q8,
}

pub struct Checkpoint {
    pub metadata: Vec<(String, Vec<u8>)>,
    pub tensors: Vec<Tensor>,
}

pub struct Tensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub kind: u32,
    pub bytes: Vec<u8>,
}

impl Checkpoint {
    pub fn new(encoding: Encoding, force_output: Option<u32>) -> Self {
        let mut model = Self {
            metadata: Vec::new(),
            tensors: Vec::new(),
        };
        let mut tokens: Vec<_> = (0..=255).map(|i| byte_glyph(i).to_string()).collect();
        tokens.extend(["<|im_end|>".into(), "<|endoftext|>".into(), "ab".into()]);
        let mut types = vec![1_i32; VOCAB];
        types[EOS as usize] = 3;
        types[END_OF_TEXT as usize] = 3;
        model.put_text("general.architecture", "qwen3");
        model.put_text("general.type", "model");
        for (key, value) in [
            ("qwen3.embedding_length", WIDTH),
            ("qwen3.feed_forward_length", HIDDEN),
            ("qwen3.block_count", LAYERS),
            ("qwen3.context_length", 32),
            ("qwen3.attention.head_count", QUERY / HEAD),
            ("qwen3.attention.head_count_kv", KV / HEAD),
            ("qwen3.attention.key_length", HEAD),
            ("qwen3.attention.value_length", HEAD),
            ("tokenizer.ggml.eos_token_id", EOS as usize),
        ] {
            model.put(key, 4, (value as u32).to_le_bytes().to_vec());
        }
        model.put(
            "qwen3.attention.layer_norm_rms_epsilon",
            6,
            1e-5_f32.to_le_bytes().to_vec(),
        );
        model.put(
            "qwen3.rope.freq_base",
            6,
            10_000.0_f32.to_le_bytes().to_vec(),
        );
        model.put_text("tokenizer.ggml.model", "gpt2");
        model.put_text("tokenizer.ggml.pre", "qwen2");
        model.put_texts("tokenizer.ggml.tokens", &tokens);
        model.put_texts("tokenizer.ggml.merges", &["a b".into()]);
        let mut type_data = 5_u32.to_le_bytes().to_vec();
        u64_at(&mut type_data, types.len() as u64);
        type_data.extend(types.into_iter().flat_map(i32::to_le_bytes));
        model.put("tokenizer.ggml.token_type", 9, type_data);
        model.matrix("token_embd.weight", WIDTH, VOCAB, 1, encoding);
        model.norm("output_norm.weight", WIDTH, 2);
        for layer in 0..LAYERS {
            let name = |suffix: &str| format!("blk.{layer}.{suffix}.weight");
            let base = layer as u32 * 11 + 3;
            model.norm(&name("attn_norm"), WIDTH, base);
            model.matrix(&name("attn_q"), WIDTH, QUERY, base + 1, encoding);
            model.matrix(&name("attn_k"), WIDTH, KV, base + 2, encoding);
            model.matrix(&name("attn_v"), WIDTH, KV, base + 3, encoding);
            model.norm(&name("attn_q_norm"), HEAD, base + 4);
            model.norm(&name("attn_k_norm"), HEAD, base + 5);
            model.matrix(&name("attn_output"), QUERY, WIDTH, base + 6, encoding);
            model.norm(&name("ffn_norm"), WIDTH, base + 7);
            model.matrix(&name("ffn_gate"), WIDTH, HIDDEN, base + 8, encoding);
            model.matrix(&name("ffn_up"), WIDTH, HIDDEN, base + 9, encoding);
            model.matrix(&name("ffn_down"), HIDDEN, WIDTH, base + 10, encoding);
        }
        if let Some(id) = force_output {
            // Every logit except id is zero. Choose the active row from the
            // tied-model oracle for the first input 'A', whose score is > 0.
            let mut rows = vec![0.0_f32; WIDTH * VOCAB];
            let row = &mut rows[id as usize * WIDTH..][..WIDTH];
            for (column, value) in row.iter_mut().enumerate() {
                *value = f32::from(coefficient(1, b'A' as usize, column)) * scale(column);
            }
            model.tensors.push(Tensor {
                name: "output.weight".into(),
                shape: vec![WIDTH as u64, VOCAB as u64],
                kind: 0,
                bytes: rows.into_iter().flat_map(f32::to_le_bytes).collect(),
            });
        }
        model
    }

    pub fn put_text(&mut self, key: &str, value: &str) {
        let mut data = Vec::new();
        string_at(&mut data, value);
        self.put(key, 8, data);
    }

    fn put_texts(&mut self, key: &str, values: &[String]) {
        let mut data = 8_u32.to_le_bytes().to_vec();
        u64_at(&mut data, values.len() as u64);
        for value in values {
            string_at(&mut data, value);
        }
        self.put(key, 9, data);
    }

    pub fn put(&mut self, key: &str, kind: u32, data: Vec<u8>) {
        let mut value = kind.to_le_bytes().to_vec();
        value.extend(data);
        self.metadata.push((key.into(), value));
    }

    fn norm(&mut self, name: &str, len: usize, seed: u32) {
        let values = (0..len).map(|i| 0.75 + ((seed as usize + 7 * i) % 17) as f32 / 32.0);
        self.tensors.push(Tensor {
            name: name.into(),
            shape: vec![len as u64],
            kind: 0,
            bytes: values.flat_map(f32::to_le_bytes).collect(),
        });
    }

    fn matrix(&mut self, name: &str, columns: usize, rows: usize, seed: u32, mode: Encoding) {
        let mut bytes = Vec::new();
        for row in 0..rows {
            for column in 0..columns {
                let weight = coefficient(seed, row, column);
                match mode {
                    Encoding::F32 => {
                        bytes.extend((scale(column) * f32::from(weight)).to_le_bytes())
                    }
                    Encoding::Q8 => {
                        if column.is_multiple_of(32) {
                            let half: u16 = if column == 0 { 0x2800 } else { 0x2400 };
                            bytes.extend(half.to_le_bytes());
                        }
                        bytes.push(weight as u8);
                    }
                }
            }
        }
        self.tensors.push(Tensor {
            name: name.into(),
            shape: vec![columns as u64, rows as u64],
            kind: match mode {
                Encoding::F32 => 0,
                Encoding::Q8 => 8,
            },
            bytes,
        });
    }

    pub fn bytes(&self) -> Vec<u8> {
        let mut header = b"GGUF".to_vec();
        u32_at(&mut header, 3);
        u64_at(&mut header, self.tensors.len() as u64);
        u64_at(&mut header, self.metadata.len() as u64);
        for (name, value) in &self.metadata {
            string_at(&mut header, name);
            header.extend(value);
        }
        let mut payload = Vec::new();
        for tensor in &self.tensors {
            align(&mut payload);
            string_at(&mut header, &tensor.name);
            u32_at(&mut header, tensor.shape.len() as u32);
            for &size in &tensor.shape {
                u64_at(&mut header, size);
            }
            u32_at(&mut header, tensor.kind);
            u64_at(&mut header, payload.len() as u64);
            payload.extend(&tensor.bytes);
        }
        align(&mut header);
        header.extend(payload);
        header
    }
}

fn scale(column: usize) -> f32 {
    if column < 32 { 1.0 / 32.0 } else { 1.0 / 64.0 }
}

fn coefficient(seed: u32, row: usize, column: usize) -> i8 {
    let mut x = seed * 1_000_003 + row as u32 * 101 + column as u32;
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    ((x ^ (x >> 16)) % 17) as i8 - 8
}

fn byte_glyph(byte: u8) -> char {
    let visible = |b| matches!(b, b'!'..=b'~' | 161..=172 | 174..=255);
    let code = if visible(byte) {
        u32::from(byte)
    } else {
        256 + (0..byte).filter(|b| !visible(*b)).count() as u32
    };
    char::from_u32(code).unwrap()
}

fn u32_at(dst: &mut Vec<u8>, value: u32) {
    dst.extend(value.to_le_bytes());
}
fn u64_at(dst: &mut Vec<u8>, value: u64) {
    dst.extend(value.to_le_bytes());
}
fn string_at(dst: &mut Vec<u8>, value: &str) {
    u64_at(dst, value.len() as u64);
    dst.extend(value.as_bytes());
}
fn align(dst: &mut Vec<u8>) {
    dst.resize(dst.len().next_multiple_of(32), 0);
}

pub struct FileFixture {
    dir: PathBuf,
    path: PathBuf,
}

impl FileFixture {
    pub fn write(bytes: &[u8]) -> Self {
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let dir = loop {
            let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
            let dir =
                env::temp_dir().join(format!("inference-test-{}-{serial}", std::process::id()));
            match fs::create_dir(&dir) {
                Ok(()) => break dir,
                Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("test directory: {error}"),
            }
        };
        let fixture = Self {
            path: dir.join("tiny model.gguf"),
            dir,
        };
        fs::write(&fixture.path, bytes).unwrap();
        fixture
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for FileFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}
