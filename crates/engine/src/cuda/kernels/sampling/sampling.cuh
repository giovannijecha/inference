// Device-side deterministic token sampling (softmax, top-k, top-p) over F32 logits.
#pragma once
#include "sampling/greedy.cuh"

static constexpr u32 SAMPLE_BINS = 256;
static constexpr u32 SAMPLE_MAX_CANDS = 1024;

DEVICE u32 atomic_add_u32(u32 *addr, u32 val) {
    u32 old;
    asm volatile("atom.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}

DEVICE float atomic_add_f32(float *addr, float val) {
    float old;
    asm volatile("atom.add.f32 %0, [%1], %2;" : "=f"(old) : "l"(addr), "f"(val) : "memory");
    return old;
}

// Accurate f64 exp(x) for x <= 0 using range reduction + degree-9 minimax/Taylor.
DEVICE double sample_exp_f64(double x) {
    if (x <= -745.0) return 0.0;
    if (x >= 0.0) return 1.0;
    constexpr double INV_LN2 = 1.44269504088896340736;
    constexpr double LN2_HI = 0.69314718055994530942;
    constexpr double LN2_LO = 2.3190468138462995584e-17;
    const double kf = static_cast<double>(static_cast<long long>(x * INV_LN2 - 0.5));
    const long long k = static_cast<long long>(kf);
    const double r = (x - kf * LN2_HI) - kf * LN2_LO;
    const double p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0
        + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0
        + r * (1.0 / 5040.0 + r * (1.0 / 40320.0 + r * (1.0 / 362880.0)))))))));
    long long exp_bits = k + 1023;
    if (exp_bits <= 0) {
        // Subnormal scaling: split exponent into two normal scales.
        const long long s1 = (k / 2) + 1023;
        const long long s2 = (k - k / 2) + 1023;
        double f1, f2;
        const unsigned long long b1 = static_cast<unsigned long long>(s1) << 52;
        const unsigned long long b2 = static_cast<unsigned long long>(s2) << 52;
        asm("mov.b64 %0, %1;" : "=d"(f1) : "l"(b1));
        asm("mov.b64 %0, %1;" : "=d"(f2) : "l"(b2));
        return (p * f1) * f2;
    }
    double scale;
    const unsigned long long bits = static_cast<unsigned long long>(exp_bits) << 52;
    asm("mov.b64 %0, %1;" : "=d"(scale) : "l"(bits));
    return p * scale;
}

// Compute per-block contiguous softmax mass in f64 (used by pure softmax draw
// and exact full-vocab top_p normalization).
KERNEL void sample_softmax_blocks(const float *logits, u32 vocab, const u32 *selected,
                                  double *block_sums, double inv_temp) {
    SHARED double s_sum[256];
    const u32 tid = thread_x();
    if (selected[1] != 0) {
        if (tid == 0) block_sums[block_x()] = 0.0;
        return;
    }
    const double max_v = static_cast<double>(greedy_float(selected[2]));
    const u32 chunk = (vocab + grid_size() - 1) / grid_size();
    const u32 start = block_x() * chunk;
    const u32 end = start + chunk < vocab ? start + chunk : vocab;

    double local = 0.0;
    for (u32 i = start + tid; i < end; i += block_size()) {
        local += sample_exp_f64((static_cast<double>(logits[i]) - max_v) * inv_temp);
    }
    s_sum[tid] = local;
    barrier();
    for (u32 stride = block_size() / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        barrier();
    }
    if (tid == 0) block_sums[block_x()] = s_sum[0];
}

// Pure temperature sampling (top_k == 0, top_p == 1.0) in vocabulary ID order.
// Grid: 1, Block: 256. Writes out[0]=winner_id, out[1]=invalid, out[2]=0.
KERNEL void sample_softmax_draw(const float *logits, u32 vocab, u32 blocks,
                                const u32 *selected, const double *block_sums,
                                double inv_temp, double draw_unit, u32 *out) {
    SHARED double s_w[256];
    SHARED u32 s_meta[4];
    const u32 tid = thread_x();
    if (selected[1] != 0) {
        if (tid == 0) {
            out[0] = 0;
            out[1] = 1;
            out[2] = 0;
        }
        return;
    }
    if (tid == 0) {
        double total = 0.0;
        for (u32 b = 0; b < blocks; ++b) total += block_sums[b];
        const double target = draw_unit * total;
        double prefix = 0.0;
        u32 win_b = blocks - 1;
        for (u32 b = 0; b < blocks; ++b) {
            if (prefix + block_sums[b] > target) {
                win_b = b;
                break;
            }
            prefix += block_sums[b];
        }
        s_meta[0] = win_b;
        s_w[0] = target - prefix;
    }
    barrier();

    const u32 win_b = s_meta[0];
    double rem = s_w[0];
    const double max_v = static_cast<double>(greedy_float(selected[2]));
    const u32 chunk = (vocab + blocks - 1) / blocks;
    const u32 start = win_b * chunk;
    const u32 end = start + chunk < vocab ? start + chunk : vocab;
    u32 winner = selected[0];
    bool found = false;

    for (u32 base = start; base < end && !found; base += 256) {
        const u32 idx = base + tid;
        const double w = idx < end
            ? sample_exp_f64((static_cast<double>(logits[idx]) - max_v) * inv_temp)
            : 0.0;
        s_w[tid] = w;
        barrier();
        if (tid == 0) {
            u32 limit = end - base;
            if (limit > 256) limit = 256;
            for (u32 i = 0; i < limit; ++i) {
                if (rem < s_w[i]) {
                    s_meta[1] = base + i;
                    s_meta[2] = 1;
                    break;
                }
                rem -= s_w[i];
                s_meta[2] = 0;
            }
        }
        barrier();
        if (s_meta[2] != 0) {
            winner = s_meta[1];
            found = true;
        }
    }
    if (tid == 0) {
        out[0] = winner;
        out[1] = 0;
        out[2] = 0;
    }
}

// Zero histogram + metadata before nucleus pass. Grid: 1, Block: 256.
KERNEL void sample_nucleus_zero(u32 *hist_counts, float *hist_masses,
                                float *total_mass, u32 *meta) {
    const u32 tid = thread_x();
    if (tid < SAMPLE_BINS) {
        hist_counts[tid] = 0;
        hist_masses[tid] = 0.0f;
    }
    if (tid == 0) {
        total_mass[0] = 0.0f;
        meta[0] = 0;
        meta[1] = 0;
        meta[2] = 0;
        meta[3] = 0;
    }
}

// 256-bin histogram over scaled logit gap delta = (max - score) * inv_temp in [0, 16).
KERNEL void sample_nucleus_hist(const float *logits, u32 vocab, const u32 *selected,
                                float inv_temp, u32 *hist_counts, float *hist_masses,
                                float *total_mass) {
    SHARED u32 s_cnt[SAMPLE_BINS];
    SHARED float s_mass[SAMPLE_BINS];
    const u32 tid = thread_x();
    if (selected[1] != 0) return;

    s_cnt[tid] = 0;
    s_mass[tid] = 0.0f;
    barrier();

    const float max_v = greedy_float(selected[2]);
    float local_mass = 0.0f;
    for (u32 i = block_x() * block_size() + tid; i < vocab;
         i += grid_size() * block_size()) {
        const float delta = (max_v - logits[i]) * inv_temp;
        const float w = delta <= 0.0f ? 1.0f : (delta >= 80.0f ? 0.0f : exponential(-delta));
        local_mass += w;
        u32 bin;
        if (delta <= 0.0f) {
            bin = 0u;
        } else if (delta < 12.0f) {
            bin = static_cast<u32>(delta * 16.0f);
        } else if (delta < 75.0f) {
            bin = 192u + static_cast<u32>(delta - 12.0f);
        } else {
            bin = 255u;
        }
        atomic_add_u32(&s_cnt[bin], 1u);
        if (w > 0.0f) atomic_add_f32(&s_mass[bin], w);
    }
    barrier();

    if (s_cnt[tid] != 0) atomic_add_u32(&hist_counts[tid], s_cnt[tid]);
    if (s_mass[tid] > 0.0f) atomic_add_f32(&hist_masses[tid], s_mass[tid]);
    const float blk_mass = warp_sum(local_mass);
    if ((tid & 31) == 0 && blk_mass > 0.0f) atomic_add_f32(total_mass, blk_mass);
}

// Resolve score threshold covering top_k / top_p with safety margin. Grid: 1, Block: 1.
KERNEL void sample_nucleus_cutoff(const u32 *selected, const u32 *hist_counts,
                                  const float *hist_masses, const float *total_mass,
                                  u32 top_k, float top_p, float temp, u32 *meta) {
    if (selected[1] != 0) {
        meta[0] = 0;
        return;
    }
    const float max_v = greedy_float(selected[2]);
    const float tot = total_mass[0];
    const float target_mass = tot * (top_p + 0.002f);
    const float p_stop = top_p + 0.01f < 0.998f ? top_p + 0.01f : 0.998f;
    const float k_mass_stop = tot * p_stop;
    u32 cum_cnt = 0;
    float cum_mass = 0.0f;
    u32 cut_bin = SAMPLE_BINS - 1;
    for (u32 b = 0; b < SAMPLE_BINS; ++b) {
        cum_cnt += hist_counts[b];
        cum_mass += hist_masses[b];
        const float bin_delta = b < 192u
            ? static_cast<float>(b + 1u) * (1.0f / 16.0f)
            : (12.0f + static_cast<float>(b - 191u));
        const float rem_k = top_k > cum_cnt ? static_cast<float>(top_k - cum_cnt) : 0.0f;
        const float tail_bound = rem_k * (bin_delta >= 80.0f ? 0.0f : exponential(-bin_delta));
        const bool k_ok = top_k == 0
            || cum_cnt >= top_k
            || (top_p < 1.0f && cum_mass >= k_mass_stop && tail_bound <= tot * 1.0e-3f);
        const bool p_ok = top_k > 0 || top_p >= 1.0f || cum_mass >= target_mass;
        if (k_ok && p_ok) {
            cut_bin = b;
            break;
        }
    }
    if (cum_cnt > 0 && cum_cnt <= SAMPLE_MAX_CANDS) {
        float cut_delta;
        if (cut_bin < 192u) {
            cut_delta = static_cast<float>(cut_bin + 1u) * (1.0f / 16.0f);
        } else {
            cut_delta = 12.0f + static_cast<float>(cut_bin - 191u);
        }
        const float min_score = cut_bin == SAMPLE_BINS - 1
            ? negative_infinity()
            : (max_v - cut_delta * temp - 1e-4f);
        meta[0] = 1;
        meta[1] = greedy_bits(min_score);
    } else {
        meta[0] = 0;
    }
    meta[2] = 0;
    meta[3] = 0;
}

// Compact surviving candidates (<= 1024) into cand_ids/cand_scores.
KERNEL void sample_nucleus_collect(const float *logits, u32 vocab, const u32 *selected,
                                   u32 *meta, u32 *cand_ids, float *cand_scores) {
    if (selected[1] != 0 || meta[0] == 0) return;
    const float min_score = greedy_float(meta[1]);
    for (u32 i = block_x() * block_size() + thread_x(); i < vocab;
         i += grid_size() * block_size()) {
        const float score = logits[i];
        if (score >= min_score) {
            const u32 slot = atomic_add_u32(&meta[2], 1u);
            if (slot < SAMPLE_MAX_CANDS) {
                cand_ids[slot] = i;
                cand_scores[slot] = score;
            } else {
                meta[3] = 1;
            }
        }
    }
}

// Parallel bitonic sort + exact f64 top_k / top_p / draw over <= 1024 candidates.
// Grid: 1, Block: 256. Writes out[0]=winner_id, out[1]=invalid, out[2]=fallback.
KERNEL void sample_nucleus_finalize(const u32 *selected, const u32 *meta,
                                    const u32 *cand_ids, const float *cand_scores,
                                    const double *block_sums, const float *total_mass,
                                    u32 blocks, u32 top_k, double top_p, double inv_temp,
                                    double draw_unit, u32 *out) {
    SHARED float s_val[SAMPLE_MAX_CANDS];
    SHARED u32 s_id[SAMPLE_MAX_CANDS];
    const u32 tid = thread_x();

    if (selected[1] != 0) {
        if (tid == 0) { out[0] = 0; out[1] = 1; out[2] = 0; }
        return;
    }
    const u32 n = meta[2];
    if (meta[0] == 0 || meta[3] != 0 || n == 0 || n > SAMPLE_MAX_CANDS) {
        if (tid == 0) { out[0] = 0; out[1] = 0; out[2] = 1; }
        return;
    }

    u32 pow2 = 1;
    while (pow2 < n) pow2 <<= 1;

    for (u32 i = tid; i < pow2; i += block_size()) {
        if (i < n) {
            s_val[i] = cand_scores[i];
            s_id[i] = cand_ids[i];
        } else {
            s_val[i] = negative_infinity();
            s_id[i] = 0xffffffffu;
        }
    }
    barrier();

    // Bitonic sort: descending score, ascending id on ties.
    for (u32 k = 2; k <= pow2; k <<= 1) {
        for (u32 j = k >> 1; j > 0; j >>= 1) {
            for (u32 i = tid; i < pow2; i += block_size()) {
                const u32 ixj = i ^ j;
                if (ixj > i) {
                    const bool desc_dir = (i & k) == 0;
                    const float va = s_val[i], vb = s_val[ixj];
                    const u32 ia = s_id[i], ib = s_id[ixj];
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    const bool swap = desc_dir ? !a_better : a_better;
                    if (swap) {
                        s_val[i] = vb; s_val[ixj] = va;
                        s_id[i] = ib; s_id[ixj] = ia;
                    }
                }
            }
            barrier();
        }
    }

    if (tid == 0) {
        const u32 limit = (top_k > 0 && top_k < n) ? top_k : n;
        // If top_p == 1.0 and top_k > 0, CPU sampler sorts selected top_k by id.
        if (top_p >= 1.0 && top_k > 0) {
            for (u32 a = 1; a < limit; ++a) {
                const float kv = s_val[a];
                const u32 ki = s_id[a];
                u32 b = a;
                while (b > 0 && s_id[b - 1] > ki) {
                    s_val[b] = s_val[b - 1];
                    s_id[b] = s_id[b - 1];
                    --b;
                }
                s_val[b] = kv;
                s_id[b] = ki;
            }
        }
        const double max_v = static_cast<double>(greedy_float(selected[2]));
        const bool partial_topk = top_k > 0 && top_p < 1.0 && n < top_k;
        double total = 0.0;
        if (top_k == 0 && top_p < 1.0) {
            for (u32 b = 0; b < blocks; ++b) total += block_sums[b];
        } else {
            for (u32 i = 0; i < limit; ++i) {
                total += sample_exp_f64((static_cast<double>(s_val[i]) - max_v) * inv_temp);
            }
        }
        u32 keep = limit;
        if (top_p < 1.0) {
            const double thresh = total * top_p;
            double tot_hi = total;
            if (partial_topk) {
                const double min_score = static_cast<double>(greedy_float(meta[1]));
                const double max_uncollected_w = sample_exp_f64((min_score - max_v) * inv_temp);
                const double k_bound = total + static_cast<double>(top_k - n) * max_uncollected_w;
                const double full_bound = static_cast<double>(total_mass[0]) * 1.001;
                const double tight = k_bound < full_bound ? k_bound : full_bound;
                tot_hi = tight > total ? tight : total;
            }
            const double thresh_hi = tot_hi * top_p;
            double mass = 0.0;
            for (u32 i = 0; i < limit; ++i) {
                mass += sample_exp_f64((static_cast<double>(s_val[i]) - max_v) * inv_temp);
                if (mass >= thresh) {
                    if (partial_topk && mass < thresh_hi) {
                        out[0] = 0; out[1] = 0; out[2] = 1;
                        return;
                    }
                    keep = i + 1;
                    total = mass;
                    break;
                }
            }
            if (mass < thresh) {
                // Rare: histogram cutoff did not reach exact top_p -> request CPU fallback.
                out[0] = 0; out[1] = 0; out[2] = 1;
                return;
            }
        }
        const double target = draw_unit * total;
        double cum = 0.0;
        u32 winner = s_id[0];
        for (u32 i = 0; i < keep; ++i) {
            const double w = sample_exp_f64((static_cast<double>(s_val[i]) - max_v) * inv_temp);
            cum += w;
            if (target < cum) {
                winner = s_id[i];
                break;
            }
            if (w > 0.0) winner = s_id[i];
        }
        out[0] = winner;
        out[1] = 0;
        out[2] = 0;
    }
}
