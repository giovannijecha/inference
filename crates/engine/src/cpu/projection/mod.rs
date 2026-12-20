//! CPU matrix projection kernels (scalar, packed AVX2 exact, AVX-VNNI balanced).

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2_packed;
pub(crate) mod encoded;
pub(crate) mod iq;
#[cfg(target_arch = "x86_64")]
pub(crate) mod iq_simd;
pub(crate) mod nvfp4;
#[cfg(target_arch = "x86_64")]
pub(crate) mod packed;
#[cfg(target_arch = "x86_64")]
pub(crate) mod quant_packed;
#[cfg(any(feature = "cuda", test))]
pub(crate) mod raw_moe_simd;
#[cfg(target_arch = "x86_64")]
pub(crate) mod vnni_balanced;
