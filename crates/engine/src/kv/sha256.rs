//! Pure-Rust RFC 6234 SHA-256 and fast 128-bit chunk integrity checksum.
#![cfg_attr(not(any(test, feature = "cuda")), allow(dead_code))]

use super::BLOCK_TOKENS;

const INIT_H: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Incremental SHA-256 hasher (zero external dependencies).
#[derive(Clone)]
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub const fn new() -> Self {
        Self {
            h: INIT_H,
            buf: [0; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn digest(data: &[u8]) -> [u8; 32] {
        let mut h = Self::new();
        h.update(data);
        h.finalize()
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }
}

/// Computes chained cryptographic SHA-256 block hashes over `B = 16`-token blocks.
/// Each hash commits to `(prev_hash, block_idx, tokens[16])` starting from `seed`.
pub(crate) fn chain_sha256_blocks(seed: &[u8; 32], tokens: &[u32]) -> Vec<[u8; 32]> {
    let blocks = tokens.len() / BLOCK_TOKENS;
    let mut out = Vec::with_capacity(blocks);
    let mut prev = *seed;
    let mut buf = [0u8; 32 + 4 + BLOCK_TOKENS * 4];
    for (idx, chunk) in tokens.chunks_exact(BLOCK_TOKENS).enumerate() {
        buf[..32].copy_from_slice(&prev);
        buf[32..36].copy_from_slice(&(idx as u32).to_le_bytes());
        for (i, &tok) in chunk.iter().enumerate() {
            buf[36 + i * 4..40 + i * 4].copy_from_slice(&tok.to_le_bytes());
        }
        prev = Sha256::digest(&buf);
        out.push(prev);
    }
    out
}

/// Fast 4-lane 128-bit integrity checksum for multi-GiB aligned KV chunks (>15 GB/s).
/// Authenticated via the SHA-256 header digest to detect any bit flip or truncation.
pub(crate) struct FastChunkHasher {
    s0: u64,
    s1: u64,
    s2: u64,
    s3: u64,
    len: u64,
    tail: [u8; 32],
    tail_len: usize,
}

impl FastChunkHasher {
    pub(crate) const fn new(chunk_index: u64) -> Self {
        let seed = chunk_index.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self {
            s0: 0xa076_1d64_78bd_642f ^ seed,
            s1: 0xe703_7ed1_a0b4_28db ^ seed.rotate_left(17),
            s2: 0x8ebc_6af0_9c88_c6e3 ^ seed.rotate_left(31),
            s3: 0x5899_65cc_7537_4cc3 ^ seed.rotate_left(47),
            len: 0,
            tail: [0; 32],
            tail_len: 0,
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.len = self.len.wrapping_add(data.len() as u64);
        if self.tail_len > 0 {
            let take = (32 - self.tail_len).min(data.len());
            self.tail[self.tail_len..self.tail_len + take].copy_from_slice(&data[..take]);
            self.tail_len += take;
            data = &data[take..];
            if self.tail_len == 32 {
                let blk = self.tail;
                self.absorb32(&blk);
                self.tail_len = 0;
            }
        }
        let mut chunks = data.chunks_exact(32);
        for blk in &mut chunks {
            self.absorb32(blk);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.tail[..rem.len()].copy_from_slice(rem);
            self.tail_len = rem.len();
        }
    }

    #[inline]
    fn absorb32(&mut self, b: &[u8]) {
        let w0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let w1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
        let w2 = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
        let w3 = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
        self.s0 = self
            .s0
            .wrapping_add(w0)
            .rotate_left(27)
            .wrapping_mul(0x94d0_49bb_1331_11eb);
        self.s1 = self
            .s1
            .wrapping_add(w1)
            .rotate_left(31)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
        self.s2 = self
            .s2
            .wrapping_add(w2)
            .rotate_left(23)
            .wrapping_mul(0x2545_f491_4f6c_dd1d);
        self.s3 = self
            .s3
            .wrapping_add(w3)
            .rotate_left(29)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    pub(crate) fn finalize(mut self) -> [u8; 16] {
        if self.tail_len > 0 {
            self.tail[self.tail_len..32].fill(0);
            let blk = self.tail;
            self.absorb32(&blk);
        }
        let lo = avalanche(self.s0 ^ self.s2.rotate_left(19) ^ self.len);
        let hi = avalanche(self.s1 ^ self.s3.rotate_right(23) ^ lo);
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&lo.to_le_bytes());
        out[8..16].copy_from_slice(&hi.to_le_bytes());
        out
    }
}

#[inline]
const fn avalanche(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
