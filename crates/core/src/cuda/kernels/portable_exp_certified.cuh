// Same compensated sixteenth-ln(2) reduction as the host arithmetic.
#pragma once

static __attribute__((constant)) const u32 portable_sixteenths[16][2] = {
    {0x3f800000,0x00000000}, {0x3f85aac3,0x334f9891},
    {0x3f8b95c2,0xb260aba1}, {0x3f91c3d3,0x33675624},
    {0x3f9837f0,0x33231b71}, {0x3f9ef532,0x33412342},
    {0x3fa5fed7,0xb32c9d5e}, {0x3fad583f,0xb22deaf6},
    {0x3fb504f3,0x32cfe77a}, {0x3fbd08a4,0xb3414fe8},
    {0x3fc5672a,0x320aa837}, {0x3fce248c,0x3228fc24},
    {0x3fd744fd,0xb2d4a58a}, {0x3fe0ccdf,0xb21eab59},
    {0x3feac0c7,0xb24116de}, {0x3ff5257d,0x32292436}
};

DEVICE float portable_two_sum(float a, float b, float &error) {
    const float sum = a+b;
    const float v = sum-a;
    error = (a-(sum-v))+(b-v);
    return sum;
}

DEVICE float portable_exp_certified(float x, bool &fallback) {
    fallback = true;
    if (!(x >= -80.0f && x <= 80.0f)) return portable_exp64(x);
    int units;
    const float scaled = x * (16.0f * 1.4426950408889634f);
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(units) : "f"(scaled));
    const float n = static_cast<float>(units);
    const float high = sum_float(0x3d317000u), low = sum_float(0x3605fdf4u), tiny = sum_float(0x29e7bc00u);
    const float r0 = x - n * high;
    const float correction = n * low;
    const float product_error = f32_madd(n,low,-correction);
    float r_low;
    const float r = portable_two_sum(r0,-correction,r_low);
    r_low = r_low - product_error - n * tiny;
    float p = f32_madd(r,1.0f/120.0f,1.0f/24.0f);
    p = f32_madd(r,p,1.0f/6.0f);
    p = f32_madd(r,p,0.5f);
    float small_error, e_error;
    const float small = portable_two_sum(r,(r*r)*p,small_error);
    const float e = portable_two_sum(1.0f,small,e_error);
    e_error = e_error + (small_error+r_low);
    const u32 i = static_cast<u32>(units) & 15;
    const float t = sum_float(portable_sixteenths[i][0]);
    const float product = e*t;
    float err = f32_madd(e,t,-product) + e*sum_float(portable_sixteenths[i][1]);
    err = err + e_error*t;
    float remainder;
    const float rounded = portable_two_sum(product,err,remainder);
    const u32 bits = sum_bits(rounded);
    const float gap = remainder < 0.0f ? rounded-sum_float(bits-1) : sum_float(bits+1)-rounded;
    const float magnitude = sum_float(sum_bits(remainder) & 0x7fffffffu);
    if (magnitude < 0.5f*gap-1e-9f) {
        fallback = false;
        return rounded * portable_pow2(units >> 4);
    }
    return portable_exp64(x);
}
