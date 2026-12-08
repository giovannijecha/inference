//! One BF16 next-token head sharing the target's device and Mellum block.

use super::super::{
    Head, Loader, Role, Stage,
    config::{Config, LAYERS, VOCAB, WIDTH},
    execution::Workspace,
    routing::RoutedOps,
};
use crate::{Error, Result, cpu::Cpu, gguf::Gguf, ops::Batch};

/// Only this short operation is absent from the shared device contract.
pub(crate) trait DraftOps: RoutedOps {
    fn concat_draft(
        &self,
        embedding: &Self::Buffer,
        hidden: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<()>;
    fn zero_draft(&self, output: &mut Self::Buffer) -> Result<()>;
}

impl DraftOps for Cpu {
    fn concat_draft(
        &self,
        embedding: &Vec<f32>,
        hidden: &Vec<f32>,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        if embedding.len() != WIDTH || hidden.len() != WIDTH || output.len() < 2 * WIDTH {
            return Err(Error::invalid("Mellum draft concatenation shape"));
        }
        output[..WIDTH].copy_from_slice(embedding);
        output[WIDTH..2 * WIDTH].copy_from_slice(hidden);
        Ok(())
    }

    fn zero_draft(&self, output: &mut Vec<f32>) -> Result<()> {
        output.fill(0.0);
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl DraftOps for crate::cuda::Cuda {
    fn concat_draft(
        &self,
        embedding: &Self::Buffer,
        hidden: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<()> {
        self.mellum_concat(embedding, hidden, output)
    }

    fn zero_draft(&self, output: &mut Self::Buffer) -> Result<()> {
        self.mellum_zero(output)
    }
}

pub(crate) struct Draft<D: DraftOps> {
    embedding: D::Matrix,
    stage: Stage<D>,
    head: Head<D>,
    embedding_norm: D::Vector,
    hidden_norm: D::Vector,
    combined_projection: D::Matrix,
}

pub(crate) struct DraftWorkspace<D: DraftOps> {
    stage: Box<Workspace<D>>,
    ids: D::Ids,
    embedded: D::Buffer,
    embedding_norm: D::Buffer,
    hidden_norm: D::Buffer,
    combined: D::Buffer,
    next_position: usize,
    context: usize,
    failed: bool,
}

impl<D: DraftOps> Draft<D> {
    pub(crate) fn session_memory(&self, context: usize, cuda: bool) -> crate::WorkspaceMemory {
        let hidden = 7 * WIDTH * 4 + 4096;
        self.stage
            .session_memory(context, cuda)
            .plus(crate::WorkspaceMemory {
                host: VOCAB * 4 + if cuda { 0 } else { hidden },
                device: if cuda { hidden } else { 0 },
            })
    }

    /// Loads the separately verified head-only GGUF on the target's device.
    /// The caller must keep both models on the same device context because
    /// target hidden states are passed directly into this head.
    pub(crate) fn load(mut gguf: Gguf, device: &D) -> Result<Self> {
        let config = Config::read_draft(&gguf, VOCAB)?;
        let _guard = device.enter()?;
        let mut loader = Loader {
            gguf: &mut gguf,
            device,
            file_type: config.file_type,
        };
        let embedding = loader.embedding()?;
        let _base_output_norm = loader.gguf.floats("output_norm.weight", &[WIDTH])?;
        let output = loader.matrix("output.weight", WIDTH, VOCAB, Role::Output)?;
        let stage = loader.stage(&config, LAYERS..LAYERS + 1)?;
        let embedding_norm = loader.vector("blk.28.nextn.enorm.weight", WIDTH)?;
        let hidden_norm = loader.vector("blk.28.nextn.hnorm.weight", WIDTH)?;
        let combined_projection = loader.matrix(
            "blk.28.nextn.eh_proj.weight",
            2 * WIDTH,
            WIDTH,
            Role::Projection,
        )?;
        let head = Head {
            norm: loader.vector("blk.28.nextn.shared_head_norm.weight", WIDTH)?,
            matrix: output,
        };
        gguf.finish()?;
        Ok(Self {
            embedding,
            stage,
            head,
            embedding_norm,
            hidden_norm,
            combined_projection,
        })
    }

    pub(crate) fn workspace(&self, device: &D, context: usize) -> Result<DraftWorkspace<D>> {
        if !(1..=crate::limits::MAX_CONTEXT_TOKENS).contains(&context) {
            return Err(Error::invalid("Mellum draft context"));
        }
        let stage = self.stage.workspace(device, context)?;
        let _guard = device.enter()?;
        Ok(DraftWorkspace {
            stage,
            ids: device.ids(1)?,
            embedded: device.scratch(WIDTH)?,
            embedding_norm: device.scratch(WIDTH)?,
            hidden_norm: device.scratch(WIDTH)?,
            combined: device.scratch(2 * WIDTH)?,
            next_position: 0,
            context,
            failed: false,
        })
    }

    /// Process one actual token at its absolute target position. Position 0
    /// uses zero preceding hidden; every later token requires the target's
    /// post-output-norm hidden from the immediately preceding position.
    /// Call this for prompt and accepted tokens even when no proposal is used.
    pub(crate) fn advance(
        &self,
        device: &D,
        token: u32,
        previous_target_hidden: Option<&D::Buffer>,
        position: usize,
        work: &mut DraftWorkspace<D>,
        proposal_logits: Option<&mut [f32]>,
    ) -> Result<Option<u32>> {
        if work.failed || position != work.next_position || position >= work.context {
            return Err(Error::invalid(
                "Mellum draft state is not at the requested position",
            ));
        }
        if (position == 0) != previous_target_hidden.is_none() {
            return Err(Error::invalid("Mellum draft preceding hidden state"));
        }
        if proposal_logits
            .as_ref()
            .is_some_and(|host| host.len() != VOCAB)
        {
            return Err(Error::invalid("Mellum draft logit buffer length"));
        }
        let _guard = device.enter()?;
        work.failed = true;
        let batch = Batch {
            start: position,
            count: 1,
        };
        let tokens = std::slice::from_ref(&token);
        device.prepare_batch(batch, tokens, &mut work.ids)?;
        device.embedding(
            &self.embedding,
            WIDTH,
            tokens,
            &work.ids,
            &mut work.embedded,
        )?;
        device.norm(
            &work.embedded,
            0..1,
            &self.embedding_norm,
            self.stage.epsilon,
            &mut work.embedding_norm,
        )?;
        if let Some(hidden) = previous_target_hidden {
            device.norm(
                hidden,
                0..1,
                &self.hidden_norm,
                self.stage.epsilon,
                &mut work.hidden_norm,
            )?;
        } else {
            device.zero_draft(&mut work.hidden_norm)?;
        }
        device.concat_draft(&work.embedding_norm, &work.hidden_norm, &mut work.combined)?;
        device.project(
            &self.combined_projection,
            &work.combined,
            &mut work.stage.hidden,
            1,
        )?;
        self.stage
            .step(device, None, token, position, &mut work.stage)?;
        let selected = match proposal_logits {
            Some(host) => {
                match self.stage.read_output(
                    device,
                    &self.head,
                    &mut work.stage,
                    Some(host),
                    true,
                )? {
                    Some(id) => Some(id),
                    None if host.iter().all(|x| x.is_finite()) => {
                        Some(crate::sampling::argmax(host))
                    }
                    None => return Err(Error::invalid("non-finite Mellum draft logits")),
                }
            }
            None => {
                device.synchronize()?;
                None
            }
        };
        work.next_position += 1;
        work.failed = false;
        Ok(selected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuKernel;

    #[test]
    fn cpu_concat_keeps_embedding_then_target_hidden() {
        let d = Cpu::serial(CpuKernel::Scalar);
        let a = vec![1.0; WIDTH];
        let b = vec![-2.0; WIDTH];
        let mut out = vec![0.0; 2 * WIDTH];
        d.concat_draft(&a, &b, &mut out).unwrap();
        assert_eq!(&out[..WIDTH], &a);
        assert_eq!(&out[WIDTH..], &b);
        d.zero_draft(&mut out).unwrap();
        assert!(out.iter().all(|&x| x == 0.0));
    }

    #[test]
    #[ignore = "requires the verified separate Mellum BF16 MTP GGUF"]
    fn pinned_head_header_matches_one_draft_layer() {
        let path = std::env::var("INFERENCE_MTP_HEAD").expect("pinned MTP head path");
        let gguf = Gguf::open(std::path::Path::new(&path)).unwrap();
        let config = Config::read_draft(&gguf, VOCAB).unwrap();
        assert_eq!(config.sliding.len(), 29);
        assert!(config.sliding[28]);
        assert_eq!(config.file_type, 32);
    }

    #[test]
    #[ignore = "requires the verified separate Mellum BF16 MTP GGUF"]
    fn pinned_head_loads_and_advances_a_real_draft_block() {
        let path = std::env::var("INFERENCE_MTP_HEAD").expect("pinned MTP head path");
        let d = Cpu::serial(CpuKernel::Scalar);
        let draft = Draft::load(Gguf::open(std::path::Path::new(&path)).unwrap(), &d).unwrap();
        let mut work = draft.workspace(&d, 128).unwrap();
        assert_eq!(
            draft.advance(&d, 27, None, 0, &mut work, None).unwrap(),
            None
        );
        let hidden = vec![0.125; WIDTH];
        let mut logits = vec![0.0; VOCAB];
        let proposal = draft
            .advance(&d, 1397, Some(&hidden), 1, &mut work, Some(&mut logits))
            .unwrap()
            .expect("draft greedy ID");
        assert!((proposal as usize) < VOCAB);
        assert!(logits.iter().all(|x| x.is_finite()));
        assert!(
            draft
                .advance(&d, 23, Some(&hidden), 1, &mut work, None)
                .is_err()
        );
    }
}
