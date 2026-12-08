// Original range reduction and explicitly rounded exponential arithmetic.
#pragma once

DEVICE float portable_pow2(int exp) {
    return sum_float(static_cast<u32>(exp + 127) << 23);
}

DEVICE float portable_exp(float x) {
    if ((sum_bits(x) & 0x7fffffffu) > 0x7f800000u) return x;
    if (x > 89.0f) return sum_float(0x7f800000u);
    if (x < -104.0f) return 0.0f;
    int k;
    const float scaled = x * 1.4426950408889634f;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(k) : "f"(scaled));
    const float n = static_cast<float>(k);
    float r = f32_madd(-n,sum_float(0x3f317200u),x);
    r = f32_madd(-n,1.4286068e-6f,r);
    float p = 1.0f / 5040.0f;
    p = f32_madd(p,r,1.0f/720.0f);
    p = f32_madd(p,r,1.0f/120.0f);
    p = f32_madd(p,r,1.0f/24.0f);
    p = f32_madd(p,r,1.0f/6.0f);
    p = f32_madd(p,r,0.5f);
    p = f32_madd(p,r,1.0f);
    p = f32_madd(p,r,1.0f);
    if (k < -126) return (p * portable_pow2(k + 24)) * portable_pow2(-24);
    if (k > 127) return (p * portable_pow2(k - 127)) * portable_pow2(127);
    return p * portable_pow2(k);
}

DEVICE double portable_madd64(double a,double b,double c) {
    double out;
    asm("fma.rn.f64 %0, %1, %2, %3;" : "=d"(out) : "d"(a), "d"(b), "d"(c));
    return out;
}

DEVICE float portable_exp64(float input) {
    if (!(input >= -104.0f && input <= 89.0f)) return portable_exp(input);
    const double x=static_cast<double>(input);
    int k;
    const double scaled=x*1.44269504088896340736;
    asm("cvt.rni.s32.f64 %0, %1;" : "=r"(k) : "d"(scaled));
    const double n=static_cast<double>(k);
    double r=portable_madd64(-n,0.6931471803691238,x);
    r=portable_madd64(-n,1.9082149292705877e-10,r);
    double p=1.0/479001600.0;
    p=portable_madd64(p,r,1.0/39916800.0);
    p=portable_madd64(p,r,1.0/3628800.0);
    p=portable_madd64(p,r,1.0/362880.0);
    p=portable_madd64(p,r,1.0/40320.0);
    p=portable_madd64(p,r,1.0/5040.0);
    p=portable_madd64(p,r,1.0/720.0);
    p=portable_madd64(p,r,1.0/120.0);
    p=portable_madd64(p,r,1.0/24.0);
    p=portable_madd64(p,r,1.0/6.0);
    p=portable_madd64(p,r,0.5);
    p=portable_madd64(p,r,1.0);
    p=portable_madd64(p,r,1.0);
    const unsigned long long bits=static_cast<unsigned long long>(k+1023)<<52;
    double scale;
    asm("mov.b64 %0, %1;" : "=d"(scale) : "l"(bits));
    return static_cast<float>(p*scale);
}
