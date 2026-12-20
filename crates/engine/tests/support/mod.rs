//! Tiny generated test checkpoints, never trained weights or network fixtures.

pub mod chat;
pub mod hybrid;
pub mod scalar_reference;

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
        let mut model = hybrid::checkpoint(encoding, [0, 2, 2]);
        if let Some(id) = force_output {
            model.force_output_from(u32::from(b'A'), id, encoding);
        }
        model
    }

    fn base(encoding: Encoding) -> Self {
        let mut model = Self {
            metadata: Vec::new(),
            tensors: Vec::new(),
        };
        let mut tokens: Vec<_> = (0..=255).map(|i| byte_glyph(i).to_string()).collect();
        tokens.extend(["<|im_end|>".into(), "<|endoftext|>".into(), "ab".into()]);
        let mut types = vec![1_i32; VOCAB];
        types[EOS as usize] = 3;
        types[END_OF_TEXT as usize] = 3;
        model.put_text("general.architecture", "lfm3");
        model.put_text("general.type", "model");
        model.put("tokenizer.ggml.eos_token_id", 4, EOS.to_le_bytes().to_vec());
        model.put_text("tokenizer.ggml.model", "gpt2");
        model.put_text("tokenizer.ggml.pre", "lfm2");
        model.put_texts("tokenizer.ggml.tokens", &tokens);
        model.put_texts("tokenizer.ggml.merges", &["a b".into()]);
        let mut type_data = 5_u32.to_le_bytes().to_vec();
        u64_at(&mut type_data, types.len() as u64);
        type_data.extend(types.into_iter().flat_map(i32::to_le_bytes));
        model.put("tokenizer.ggml.token_type", 9, type_data);
        model.matrix("token_embd.weight", WIDTH, VOCAB, 1, encoding);
        model.norm("output_norm.weight", WIDTH, 2);
        model
    }

    fn force_output_from(&mut self, input: u32, target: u32, encoding: Encoding) {
        assert!(input != target);
        for tensor in &mut self.tensors {
            if tensor.name.ends_with("shortconv.out_proj.weight")
                || tensor.name.ends_with("attn_output.weight")
                || tensor.name.ends_with("ffn_down.weight")
            {
                match encoding {
                    Encoding::F32 => tensor.bytes.fill(0),
                    Encoding::Q8 => {
                        for block in tensor.bytes.chunks_exact_mut(34) {
                            block[2..].fill(0);
                        }
                    }
                }
            }
        }
        let embedding = self
            .tensors
            .iter_mut()
            .find(|tensor| tensor.name == "token_embd.weight")
            .unwrap();
        let row_bytes = match encoding {
            Encoding::F32 => WIDTH * 4,
            Encoding::Q8 => WIDTH + 2,
        };
        let rows = embedding.shape[1] as usize;
        assert!((input as usize) < rows && (target as usize) < rows);
        let source = embedding.bytes[input as usize * row_bytes..][..row_bytes].to_vec();
        embedding.bytes.fill(0);
        let source_offset = input as usize * row_bytes;
        embedding.bytes[source_offset..source_offset + row_bytes].copy_from_slice(&source);
        let target = target as usize * row_bytes;
        embedding.bytes[target..target + row_bytes].copy_from_slice(&source);
        match encoding {
            Encoding::F32 => {
                for chunk in embedding.bytes[target..target + row_bytes].chunks_exact_mut(4) {
                    let value = f32::from_le_bytes(chunk.try_into().unwrap()) * 8.0;
                    chunk.copy_from_slice(&value.to_le_bytes());
                }
            }
            Encoding::Q8 => {
                for value in &mut embedding.bytes[target + 2..target + row_bytes] {
                    *value = ((*value as i8) * 8) as u8;
                }
            }
        }
    }

    pub fn put_text(&mut self, key: &str, value: &str) {
        let mut data = Vec::new();
        string_at(&mut data, value);
        self.put(key, 8, data);
    }

    pub fn set_architecture(&mut self, name: &str) {
        let (_, value) = self
            .metadata
            .iter_mut()
            .find(|(key, _)| key == "general.architecture")
            .unwrap();
        value.truncate(4);
        string_at(value, name);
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
