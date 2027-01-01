//! Adaptive lossless speculation: zero-cost n-gram / prompt-lookup drafter
//! combined with online EWMA acceptance and ITL p95 depth control.
//!
//! Works across all supported architectures. Proposes
//! zero tokens on novel prose (avoiding wasted verify passes) and automatically
//! throttles or disables speculation when acceptance drops or verify latency
//! would degrade ITL p95.

#![cfg_attr(not(any(test, feature = "cuda")), allow(dead_code))]

pub(crate) use super::ngram::NgramDrafter;

/// User-facing speculative decoding policy (`--speculation auto|off|ngram|mtp`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SpeculationMode {
    /// Adaptive hybrid: zero-cost n-gram lookup + native/draft MTP with EWMA/ITL control.
    #[default]
    Auto,
    /// Disable all speculative drafting (`K = 0`).
    Off,
    /// Zero-cost n-gram / prompt-lookup drafting only (no MTP draft head).
    Ngram,
    /// Native or external MTP draft head only (no n-gram prompt lookup).
    Mtp,
}

impl SpeculationMode {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Ngram => "ngram",
            Self::Mtp => "mtp",
        }
    }

    pub const fn uses_ngram(self) -> bool {
        matches!(self, Self::Auto | Self::Ngram)
    }

    pub const fn uses_mtp(self) -> bool {
        matches!(self, Self::Auto | Self::Mtp)
    }
}

impl std::str::FromStr for SpeculationMode {
    type Err = &'static str;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "auto" => Ok(Self::Auto),
            "off" => Ok(Self::Off),
            "ngram" => Ok(Self::Ngram),
            "mtp" => Ok(Self::Mtp),
            _ => Err("speculation mode must be auto, off, ngram, or mtp"),
        }
    }
}

/// Which drafter produced a speculative batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DraftSource {
    None,
    Ngram,
    Mtp,
}

/// Online acceptance & ITL p95 telemetry for adaptive speculation.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AdaptiveStats {
    pub(crate) ngram_proposed: usize,
    pub(crate) ngram_accepted: usize,
    pub(crate) mtp_proposed: usize,
    pub(crate) mtp_accepted: usize,
    pub(crate) plain_steps: usize,
}

/// Per-session online EWMA acceptance, realized speedup, and ITL p95 controller
/// with exponential hysteresis backoff to prevent oscillation.
#[derive(Clone, Debug)]
pub(crate) struct AdaptiveController {
    mode: SpeculationMode,
    ngram_ewma: f64,
    ngram_speedup_ewma: f64,
    ngram_verify_ms: f64,
    ngram_probes: u32,
    ngram_cooldown: u32,
    ngram_backoff: u8,
    ngram_wins: u8,
    mtp_ewma: f64,
    mtp_speedup_ewma: f64,
    mtp_verify_ms: f64,
    mtp_cooldown: u32,
    mtp_backoff: u8,
    mtp_wins: u8,
    base_step_ms: f64,
    stats: AdaptiveStats,
}

impl AdaptiveController {
    pub(crate) fn new(mode: SpeculationMode) -> Self {
        Self {
            mode,
            ngram_ewma: 0.65,
            ngram_speedup_ewma: 1.0,
            ngram_verify_ms: 0.0,
            ngram_probes: 0,
            ngram_cooldown: 0,
            ngram_backoff: 0,
            ngram_wins: 0,
            mtp_ewma: 0.60,
            mtp_speedup_ewma: 1.15,
            mtp_verify_ms: 0.0,
            mtp_cooldown: 0,
            mtp_backoff: 0,
            mtp_wins: 0,
            base_step_ms: 0.0,
            stats: AdaptiveStats::default(),
        }
    }

    pub(crate) fn mode(&self) -> SpeculationMode {
        self.mode
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> AdaptiveStats {
        self.stats
    }

    /// Selects n-gram draft depth `0..=max_k` and whether bigram fallback is allowed.
    /// In `Auto` mode, requires 2 plain calibration steps, starts with a `K = 1`
    /// low-cost probe, and respects exponential hysteresis backoff.
    pub(crate) fn choose_ngram_k(&mut self, max_k: usize) -> (usize, bool) {
        if !self.mode.uses_ngram() || max_k == 0 {
            return (0, false);
        }
        if self.mode == SpeculationMode::Ngram {
            return (max_k, false);
        }
        if self.stats.plain_steps < 2 || self.base_step_ms <= 0.0 {
            return (0, false);
        }
        if self.ngram_cooldown == u32::MAX {
            return (0, false);
        }
        if self.ngram_cooldown > 0 {
            self.ngram_cooldown -= 1;
            return (0, false);
        }
        if self.ngram_probes == 0 || self.ngram_backoff > 0 {
            return (1.min(max_k), false);
        }
        if self.ngram_itl_pressure() {
            return (0, false);
        }
        if self.ngram_ewma >= 0.55 && self.ngram_speedup_ewma >= 1.10 {
            (max_k, false)
        } else if self.ngram_ewma >= 0.30 && self.ngram_speedup_ewma >= 1.05 {
            (max_k.min(2), false)
        } else {
            (1.min(max_k), false)
        }
    }

    pub(crate) fn is_mtp_paused(&self) -> bool {
        !self.mode.uses_mtp() || self.mtp_cooldown > 0
    }

    /// Selects MTP draft depth `0..=max_k` based on realized throughput speedup
    /// (`(1 + accepted) / step_ms` vs steady-state plain trunk latency), EWMA
    /// acceptance, and ITL p95 pressure with hysteresis.
    pub(crate) fn choose_mtp_k(&mut self, max_k: usize) -> usize {
        if !self.mode.uses_mtp() || max_k == 0 {
            return 0;
        }
        if self.mode == SpeculationMode::Mtp {
            return max_k;
        }
        if self.mtp_cooldown == u32::MAX {
            return 0;
        }
        if self.mtp_cooldown > 0 {
            self.mtp_cooldown -= 1;
            return 0;
        }
        if self.stats.plain_steps < 2 || self.base_step_ms <= 0.0 {
            return 0;
        }
        if self.mtp_speedup_ewma < 0.99 {
            return 0;
        }
        if self.mtp_itl_pressure() && self.mtp_ewma < 0.55 {
            return 1.min(max_k);
        }
        if self.mtp_ewma >= 0.35 {
            max_k
        } else if self.mtp_ewma >= 0.18 {
            1.min(max_k)
        } else {
            0
        }
    }

    /// Updates online acceptance EWMA, realized speedup, hysteresis backoff, and ITL timing.
    pub(crate) fn record_step(
        &mut self,
        source: DraftSource,
        proposed: usize,
        accepted: usize,
        elapsed_ms: f64,
    ) {
        const ALPHA: f64 = 0.25;
        match source {
            DraftSource::None => {
                self.stats.plain_steps += 1;
                if elapsed_ms > 0.0 {
                    // Step 1 may include CUDA Graph capture or warmup; step 2 establishes
                    // steady-state plain decode latency before EWMA smoothing.
                    self.base_step_ms = if self.stats.plain_steps <= 2 || self.base_step_ms == 0.0 {
                        elapsed_ms
                    } else {
                        ALPHA * elapsed_ms + (1.0 - ALPHA) * self.base_step_ms
                    };
                }
            }
            DraftSource::Ngram => {
                self.stats.ngram_proposed += proposed;
                self.stats.ngram_accepted += accepted;
                self.ngram_probes = self.ngram_probes.saturating_add(1);
                if elapsed_ms > 0.0 {
                    self.ngram_verify_ms = if self.ngram_verify_ms == 0.0 {
                        elapsed_ms
                    } else {
                        0.35 * elapsed_ms + 0.65 * self.ngram_verify_ms
                    };
                }
                if proposed > 0 {
                    let rate = accepted as f64 / proposed as f64;
                    self.ngram_ewma = ALPHA * rate + (1.0 - ALPHA) * self.ngram_ewma;
                    if self.mode == SpeculationMode::Auto
                        && self.base_step_ms > 0.0
                        && elapsed_ms > 0.0
                    {
                        let cost_ratio = elapsed_ms / self.base_step_ms;
                        let realized = (1 + accepted) as f64 / cost_ratio;
                        let max_possible = (1 + proposed) as f64 / cost_ratio;
                        self.ngram_speedup_ewma = if self.ngram_probes == 1 {
                            realized
                        } else {
                            0.35 * realized + 0.65 * self.ngram_speedup_ewma
                        };
                        if cost_ratio > 2.20 && max_possible < 1.10 {
                            self.ngram_backoff = 3;
                            self.ngram_cooldown = u32::MAX;
                            self.ngram_wins = 0;
                        } else if realized < 1.03
                            || self.ngram_speedup_ewma < 1.03
                            || self.ngram_ewma < 0.20
                            || (cost_ratio > 2.00 && realized < 1.25)
                        {
                            self.ngram_wins = 0;
                            self.ngram_backoff = self.ngram_backoff.saturating_add(1);
                            self.ngram_cooldown = match self.ngram_backoff {
                                1 => 32,
                                2 => 128,
                                _ => u32::MAX,
                            };
                        } else if realized >= 1.08 && cost_ratio <= 2.00 {
                            self.ngram_wins = self.ngram_wins.saturating_add(1);
                            if self.ngram_wins >= 3 && self.ngram_backoff > 0 {
                                self.ngram_backoff -= 1;
                                self.ngram_wins = 0;
                            }
                        }
                    }
                }
            }
            DraftSource::Mtp => {
                self.stats.mtp_proposed += proposed;
                self.stats.mtp_accepted += accepted;
                if elapsed_ms > 0.0 {
                    self.mtp_verify_ms = if self.mtp_verify_ms == 0.0 {
                        elapsed_ms
                    } else {
                        ALPHA * elapsed_ms + (1.0 - ALPHA) * self.mtp_verify_ms
                    };
                }
                if proposed > 0 {
                    let rate = accepted as f64 / proposed as f64;
                    self.mtp_ewma = ALPHA * rate + (1.0 - ALPHA) * self.mtp_ewma;
                    if self.mode == SpeculationMode::Auto
                        && self.base_step_ms > 0.0
                        && elapsed_ms > 0.0
                    {
                        let cost_ratio = elapsed_ms / self.base_step_ms;
                        let realized = (1 + accepted) as f64 / cost_ratio;
                        self.mtp_speedup_ewma =
                            ALPHA * realized + (1.0 - ALPHA) * self.mtp_speedup_ewma;
                        if self.mtp_ewma < 0.18 || self.mtp_speedup_ewma < 0.99 {
                            self.mtp_wins = 0;
                            self.mtp_backoff = self.mtp_backoff.saturating_add(1);
                            self.mtp_cooldown = match self.mtp_backoff {
                                1 => 64,
                                2 => 256,
                                _ => u32::MAX,
                            };
                            self.mtp_ewma = 0.30;
                            self.mtp_speedup_ewma = 1.02;
                        } else if realized >= 1.08 && cost_ratio <= 2.20 {
                            self.mtp_wins = self.mtp_wins.saturating_add(1);
                            if self.mtp_wins >= 3 && self.mtp_backoff > 0 {
                                self.mtp_backoff -= 1;
                                self.mtp_wins = 0;
                            }
                        }
                    } else if self.mode == SpeculationMode::Auto && self.mtp_ewma < 0.18 {
                        self.mtp_wins = 0;
                        self.mtp_backoff = self.mtp_backoff.saturating_add(1);
                        self.mtp_cooldown = match self.mtp_backoff {
                            1 => 64,
                            2 => 256,
                            _ => u32::MAX,
                        };
                        self.mtp_ewma = 0.30;
                    }
                }
            }
        }
    }

    fn ngram_itl_pressure(&self) -> bool {
        self.base_step_ms > 0.0 && self.ngram_verify_ms > 2.0 * self.base_step_ms
    }

    fn mtp_itl_pressure(&self) -> bool {
        self.base_step_ms > 0.0 && self.mtp_verify_ms > 2.2 * self.base_step_ms
    }
}

/// Combined per-session adaptive speculator (n-gram drafter + EWMA/ITL controller).
#[derive(Clone, Debug)]
pub(crate) struct AdaptiveSpeculator {
    pub(crate) ngram: NgramDrafter,
    pub(crate) controller: AdaptiveController,
}

impl AdaptiveSpeculator {
    pub(crate) fn new(mode: SpeculationMode) -> Self {
        Self {
            ngram: NgramDrafter::new(),
            controller: AdaptiveController::new(mode),
        }
    }

    pub(crate) fn observe(&mut self, tokens: &[u32]) {
        if self.controller.mode().uses_ngram() {
            self.ngram.observe(tokens);
        }
    }

    pub(crate) fn propose_ngram(
        &mut self,
        max_k: usize,
        is_stop: impl Fn(u32) -> bool,
    ) -> Vec<u32> {
        let (k, allow_bigram) = self.controller.choose_ngram_k(max_k);
        if k == 0 {
            return Vec::new();
        }
        self.ngram.propose(k, allow_bigram, is_stop)
    }

    /// Strict-prefix variant (e.g., `min_n = 4`) for models that also have a
    /// trained neural MTP head: only override MTP on high-confidence matches.
    pub(crate) fn propose_ngram_min_len(
        &mut self,
        max_k: usize,
        min_n: usize,
        is_stop: impl Fn(u32) -> bool,
    ) -> Vec<u32> {
        let (k, _) = self.controller.choose_ngram_k(max_k);
        if k == 0 {
            return Vec::new();
        }
        self.ngram.propose_min_n(k, min_n, is_stop)
    }
}
