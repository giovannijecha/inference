//! Stateful operations shared across typed layer recipes.
use super::Ops;
use crate::Result;

/// Parameters for a Gated DeltaNet linear-attention block.
pub(crate) struct DeltaNet<'a, D: DeviceBackend> {
    pub(crate) count: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) num_k_heads: usize,
    pub(crate) num_v_heads: usize,
    pub(crate) key_head_dim: usize,
    pub(crate) value_head_dim: usize,
    pub(crate) cyclic_k_heads: bool,
    /// When true, applies `sigmoid(z)` output gating instead of `silu(z)`.
    pub(crate) sigmoid_gate: bool,
    pub(crate) epsilon: f32,
    pub(crate) qkv_in: &'a D::Buffer,
    pub(crate) qkv_stride: usize,
    pub(crate) z_in: &'a D::Buffer,
    pub(crate) z_stride: usize,
    pub(crate) z_offset: usize,
    pub(crate) beta_in: &'a D::Buffer,
    pub(crate) beta_stride: usize,
    pub(crate) beta_offset: usize,
    pub(crate) alpha_in: &'a D::Buffer,
    pub(crate) alpha_stride: usize,
    pub(crate) alpha_offset: usize,
    pub(crate) conv_weight: &'a D::Vector,
    pub(crate) ssm_a: &'a D::Vector,
    pub(crate) dt_bias: &'a D::Vector,
    pub(crate) norm_weight: &'a D::Vector,
    pub(crate) conv_scratch: &'a mut D::Buffer,
    pub(crate) output: &'a mut D::Buffer,
}

/// Shared backend contract extending `Ops` with composable primitives for
/// modern hybrid architectures (pre-norm residual and F32 Gated DeltaNet linear attention).
pub(crate) trait DeviceBackend: Ops {
    type DeltaState;

    fn delta_state(
        &self,
        conv_dim: usize,
        conv_kernel: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
    ) -> Result<Self::DeltaState>;

    /// Allocates a Gated DeltaNet state retaining full F32 recurrence precision
    /// even under `balanced` compute (needed for deep multi-stream models).
    fn delta_state_f32(
        &self,
        conv_dim: usize,
        conv_kernel: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
    ) -> Result<Self::DeltaState> {
        self.delta_state(
            conv_dim,
            conv_kernel,
            num_v_heads,
            key_head_dim,
            value_head_dim,
        )
    }

    fn reset_delta_state(&self, state: &mut Self::DeltaState) -> Result<()>;

    fn add_residual(&self, dst: &mut Self::Buffer, branch: &Self::Buffer, len: usize)
    -> Result<()>;

    fn add_residual_norm(
        &self,
        hidden: &mut Self::Buffer,
        branch: &Self::Buffer,
        weight: &Self::Vector,
        epsilon: f32,
        shape: (usize, usize),
        normed: &mut Self::Buffer,
    ) -> Result<()> {
        let (width, count) = shape;
        self.add_residual(hidden, branch, count * width)?;
        self.norm(hidden, 0..count, weight, epsilon, normed)
    }

    fn deltanet(&self, state: &mut Self::DeltaState, args: DeltaNet<'_, Self>) -> Result<()>;
}
