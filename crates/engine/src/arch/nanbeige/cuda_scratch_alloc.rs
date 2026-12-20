//! Allocation, byte-accounting, and transactional rollback for `nanbeige` `CudaScratch`.

use super::config::Config;
use crate::{
    Error,
    cuda::{
        Cuda,
        attention::paged::MAX_PAGED_DECODE_SPLITS,
        device::{accounting::Credit, buffer::Buffer},
    },
    ops::Ops,
};

static NEXT_NANBEIGE_SCRATCH_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

const SAMPLE_BUF_BYTES: usize = 12_320;

pub(crate) struct CudaScratch {
    pub(crate) alloc_id: u64,
    pub(crate) cap: usize,
    pub(crate) hidden: Buffer,
    pub(crate) normed: Buffer,
    pub(crate) branch: Buffer,
    pub(crate) q: Buffer,
    pub(crate) k: Buffer,
    pub(crate) v: Buffer,
    pub(crate) attended: Buffer,
    pub(crate) gate: Buffer,
    pub(crate) up: Buffer,
    pub(crate) rotations: Buffer,
    pub(crate) ids: Buffer,
    pub(crate) seq_ids: Buffer,
    pub(crate) positions: Buffer,
    pub(crate) seq_lens: Buffer,
    pub(crate) decode_partials: Buffer,
    pub(crate) logits: <Cuda as Ops>::Logits,
}

pub(super) fn logits_buffer_bytes(vocab: usize) -> usize {
    let blocks = vocab.div_ceil(1024).clamp(1, 256);
    vocab
        .saturating_add(blocks.saturating_mul(3))
        .saturating_add(6)
        .saturating_mul(4)
        .saturating_add(SAMPLE_BUF_BYTES)
}

/// Transactional scratch builder: on any partial allocation failure, reclaims
/// already-allocated buffers back into `Credit` without exposing an uncharged gap.
struct PartialScratch {
    credit: Credit,
    bufs: Vec<Buffer>,
}

impl PartialScratch {
    fn new(credit: Credit) -> Self {
        Self {
            credit,
            bufs: Vec::with_capacity(20),
        }
    }

    fn reclaim_on_err(mut self, err: Error, returned: Option<Credit>) -> (Error, Option<Credit>) {
        let mut all_freed = returned.is_some();
        if let Some(c) = returned
            && self.credit.merge(c).is_err()
        {
            all_freed = false;
        }
        for buf in self.bufs.drain(..) {
            match buf.into_credit() {
                Some(c) => {
                    if self.credit.merge(c).is_err() {
                        all_freed = false;
                    }
                }
                None => all_freed = false,
            }
        }
        let retained = (all_freed && self.credit.bytes() > 0).then_some(self.credit);
        (err, retained)
    }

    fn take_bytes(
        &mut self,
        cuda: &Cuda,
        bytes: usize,
        zero: bool,
    ) -> std::result::Result<(), (Error, Option<Credit>)> {
        let part = match self.credit.split(bytes) {
            Ok(c) => c,
            Err(err) => return Err((err, None)),
        };
        let buf = cuda.try_allocate_bytes_with_credit(bytes, zero, part)?;
        self.bufs.push(buf);
        Ok(())
    }

    fn take_words(
        &mut self,
        cuda: &Cuda,
        words: usize,
        zero: bool,
    ) -> std::result::Result<(), (Error, Option<Credit>)> {
        let Some(bytes) = words.checked_mul(4) else {
            return Err((Error::invalid("CUDA allocation size overflow"), None));
        };
        self.take_bytes(cuda, bytes, zero)
    }

    fn take_normed(
        &mut self,
        cuda: &Cuda,
        width: usize,
        cap: usize,
    ) -> std::result::Result<(), (Error, Option<Credit>)> {
        let Some(bytes) = width.checked_mul(cap).and_then(|w| w.checked_mul(4)) else {
            return Err((Error::invalid("CUDA allocation size overflow"), None));
        };
        let part = match self.credit.split(bytes) {
            Ok(c) => c,
            Err(err) => return Err((err, None)),
        };
        let buf = cuda.try_normalized_input_with_credit(width, cap, part)?;
        self.bufs.push(buf);
        Ok(())
    }
}

impl CudaScratch {
    /// Exact tracked device bytes allocated by `CudaScratch::allocate(cfg, cap)`.
    pub(crate) fn required_bytes(cfg: &Config, cap: usize) -> usize {
        let cap = cap.max(1);
        let qw = cfg.heads.query_width();
        let kvw = cfg.heads.kv_width();
        let words = cap
            .saturating_mul(
                cfg.width
                    .saturating_mul(3)
                    .saturating_add(qw.saturating_mul(2))
                    .saturating_add(kvw.saturating_mul(2))
                    .saturating_add(cfg.hidden.saturating_mul(2))
                    .saturating_add(cfg.rotary_dim)
                    .saturating_add(3),
            )
            .saturating_add(2)
            .saturating_add(
                cfg.heads
                    .query
                    .saturating_mul(MAX_PAGED_DECODE_SPLITS)
                    .saturating_mul(cfg.heads.width + 2),
            );
        words
            .saturating_mul(4)
            .saturating_add(logits_buffer_bytes(cfg.vocab))
    }

    #[cfg(test)]
    pub(crate) fn allocate(cuda: &Cuda, cfg: &Config, cap: usize) -> crate::Result<Self> {
        let cap = cap.max(1);
        let credit = cuda.reserve(Self::required_bytes(cfg, cap))?;
        Self::allocate_with_credit_retaining(cuda, cfg, cap, credit).map_err(|(e, _)| e)
    }

    pub(super) fn allocate_with_credit_retaining(
        cuda: &Cuda,
        cfg: &Config,
        cap: usize,
        credit: Credit,
    ) -> std::result::Result<Self, (Error, Option<Credit>)> {
        let cap = cap.max(1);
        let qw = cfg.heads.query_width();
        let kvw = cfg.heads.kv_width();
        let partials_words = cfg.heads.query * MAX_PAGED_DECODE_SPLITS * (cfg.heads.width + 2);
        let blocks = cfg.vocab.div_ceil(1024).clamp(1, 256);

        let mut p = PartialScratch::new(credit);
        macro_rules! step {
            ($expr:expr) => {
                if let Err((err, ret)) = $expr {
                    return Err(p.reclaim_on_err(err, ret));
                }
            };
        }
        step!(p.take_words(cuda, cap * cfg.width, false));
        step!(p.take_normed(cuda, cfg.width, cap));
        step!(p.take_words(cuda, cap * cfg.width, false));
        step!(p.take_words(cuda, cap * qw, false));
        step!(p.take_words(cuda, cap * kvw, false));
        step!(p.take_words(cuda, cap * kvw, false));
        step!(p.take_words(cuda, cap * qw, false));
        step!(p.take_words(cuda, cap * cfg.hidden, false));
        step!(p.take_words(cuda, cap * cfg.hidden, false));
        step!(p.take_words(cuda, cap * cfg.rotary_dim, false));
        step!(p.take_words(cuda, cap + 1, false));
        step!(p.take_words(cuda, cap, true));
        step!(p.take_words(cuda, cap, false));
        step!(p.take_words(cuda, 1, false));
        step!(p.take_words(cuda, partials_words, false));
        step!(p.take_words(cuda, cfg.vocab, false));
        step!(p.take_words(cuda, blocks * 3, false));
        step!(p.take_words(cuda, 3, false));
        step!(p.take_bytes(cuda, SAMPLE_BUF_BYTES, false));
        step!(p.take_words(cuda, 3, false));

        debug_assert_eq!(p.credit.bytes(), 0);
        let mut it = p.bufs.into_iter();
        let mut next = || it.next().expect("allocated scratch buffer");
        let hidden = next();
        let normed = next();
        let branch = next();
        let q = next();
        let k = next();
        let v = next();
        let attended = next();
        let gate = next();
        let up = next();
        let rotations = next();
        let ids = next();
        let seq_ids = next();
        let positions = next();
        let seq_lens = next();
        let decode_partials = next();
        let logits = Cuda::build_logits(cfg.vocab, next(), next(), next(), next(), next());
        let alloc_id = NEXT_NANBEIGE_SCRATCH_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Self {
            alloc_id,
            cap,
            hidden,
            normed,
            branch,
            q,
            k,
            v,
            attended,
            gate,
            up,
            rotations,
            ids,
            seq_ids,
            positions,
            seq_lens,
            decode_partials,
            logits,
        })
    }

    pub(super) fn into_credit(self) -> Option<Credit> {
        let mut total = self.hidden.into_credit()?;
        for buf in [
            self.normed,
            self.branch,
            self.q,
            self.k,
            self.v,
            self.attended,
            self.gate,
            self.up,
            self.rotations,
            self.ids,
            self.seq_ids,
            self.positions,
            self.seq_lens,
            self.decode_partials,
        ] {
            total.merge(buf.into_credit()?).ok()?;
        }
        total.merge(self.logits.into_credit()?).ok()?;
        Some(total)
    }
}
