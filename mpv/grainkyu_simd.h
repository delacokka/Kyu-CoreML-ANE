/*
 * grainkyu_simd.h — NEON (ARM64) kernels for the grainkyu mpv video filter.
 *
 * Exact scalar-equal semantics (verified bit-for-bit by a unit test):
 *   gk_rgb48_row_to_fp16 : RGB48LE interleaved uint16 -> fp16 planes; fp16 bits of
 *                          (__fp16)((float)v * (1.0f/65535.0f)) (round-to-nearest-even).
 *   gk_fp16_to_rgb48_row : fp16 planes -> RGB48LE; clamp(v,0,1), then
 *                          (uint16_t)(v * 65535.0f + 0.5f) (truncation, values 0..65535).
 *   gk_rgb48_row_to_luma : luma byte = min(255, (77*r + 150*g + 29*b + 32768) >> 16)
 *                          (saturates the original wrap at the brightest input levels).
 *   gk_diff_metrics      : D = max over 8x8 tiles (partial edge tiles use real pixels) of
 *                          mean |luma_a - luma_b|; fade = max over 4x4 regions of
 *                          |mean (luma_a - luma_b)| — integer sums, identical to scalar.
 *
 * The NEON paths process 8 pixels per iteration (vld3q_u16 / vst3q_u16) with scalar tails;
 * a scalar implementation is kept for non-ARM64 builds and is the reference in the unit test
 * (compile with -DGK_NO_NEON). This file is part of mpv (LGPL-2.1-or-later).
 */
#ifndef GK_SIMD_H
#define GK_SIMD_H

#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

#if defined(__aarch64__) && !defined(GK_NO_NEON)
#include <arm_neon.h>
#define GK_SIMD 1
#endif

static inline uint16_t gk_f32_to_f16_bits(float v)
{
    __fp16 h = (__fp16)v;
    uint16_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

// RGB48LE row (3*w uint16: R,G,B per pixel) -> 3 fp16 rows (w raw-fp16 uint16 each).
static inline void gk_rgb48_row_to_fp16(const uint16_t *src,
                                        uint16_t *dst_r, uint16_t *dst_g, uint16_t *dst_b, int w)
{
#ifdef GK_SIMD
    const float32x4_t k = vdupq_n_f32(1.0f / 65535.0f);
    int x = 0;
    for (; x + 8 <= w; x += 8) {
        uint16x8x3_t px = vld3q_u16(src + 3 * x);
        float16x8_t r = vcvt_high_f16_f32(
            vcvt_f16_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(px.val[0]))), k)),
            vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(px.val[0])), k));
        float16x8_t g = vcvt_high_f16_f32(
            vcvt_f16_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(px.val[1]))), k)),
            vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(px.val[1])), k));
        float16x8_t b = vcvt_high_f16_f32(
            vcvt_f16_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(px.val[2]))), k)),
            vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(px.val[2])), k));
        vst1q_u16(dst_r + x, vreinterpretq_u16_f16(r));
        vst1q_u16(dst_g + x, vreinterpretq_u16_f16(g));
        vst1q_u16(dst_b + x, vreinterpretq_u16_f16(b));
    }
    for (; x < w; x++) {
        const float inv = 1.0f / 65535.0f;
        dst_r[x] = gk_f32_to_f16_bits((float)src[3 * x + 0] * inv);
        dst_g[x] = gk_f32_to_f16_bits((float)src[3 * x + 1] * inv);
        dst_b[x] = gk_f32_to_f16_bits((float)src[3 * x + 2] * inv);
    }
#else
    const float inv = 1.0f / 65535.0f;
    for (int x = 0; x < w; x++) {
        dst_r[x] = gk_f32_to_f16_bits((float)src[3 * x + 0] * inv);
        dst_g[x] = gk_f32_to_f16_bits((float)src[3 * x + 1] * inv);
        dst_b[x] = gk_f32_to_f16_bits((float)src[3 * x + 2] * inv);
    }
#endif
}

// 3 fp16 rows (w raw-fp16 uint16 each) -> RGB48LE row (3*w uint16).
static inline void gk_fp16_to_rgb48_row(const uint16_t *src_r, const uint16_t *src_g,
                                        const uint16_t *src_b, uint16_t *dst, int w)
{
#ifdef GK_SIMD
    const float32x4_t scale = vdupq_n_f32(65535.0f);
    int x = 0;
    for (; x + 8 <= w; x += 8) {
        float16x8_t hr = vreinterpretq_f16_u16(vld1q_u16(src_r + x));
        float16x8_t hg = vreinterpretq_f16_u16(vld1q_u16(src_g + x));
        float16x8_t hb = vreinterpretq_f16_u16(vld1q_u16(src_b + x));
        // Finite model outputs, normal FPCR. First round the scaled
        // float to uint32 (FCVTNU), then saturate to uint16 (UQXTN).
        uint32x4_t r0 = vcvtnq_u32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(hr)), scale));
        uint32x4_t r1 = vcvtnq_u32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(hr)), scale));
        uint16x8_t R = vqmovn_high_u32(vqmovn_u32(r0), r1);
        uint32x4_t g0 = vcvtnq_u32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(hg)), scale));
        uint32x4_t g1 = vcvtnq_u32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(hg)), scale));
        uint16x8_t G = vqmovn_high_u32(vqmovn_u32(g0), g1);
        uint32x4_t b0 = vcvtnq_u32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(hb)), scale));
        uint32x4_t b1 = vcvtnq_u32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(hb)), scale));
        uint16x8_t B = vqmovn_high_u32(vqmovn_u32(b0), b1);
        uint16x8x3_t o;
        o.val[0] = R; o.val[1] = G; o.val[2] = B;
        vst3q_u16(dst + 3 * x, o);
    }
    for (; x < w; x++) {
        float r = (float)__builtin_bit_cast(__fp16, src_r[x]);
        float g = (float)__builtin_bit_cast(__fp16, src_g[x]);
        float b = (float)__builtin_bit_cast(__fp16, src_b[x]);
        r = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
        g = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
        b = b < 0.0f ? 0.0f : (b > 1.0f ? 1.0f : b);
        dst[3 * x + 0] = (uint16_t)(r * 65535.0f + 0.5f);
        dst[3 * x + 1] = (uint16_t)(g * 65535.0f + 0.5f);
        dst[3 * x + 2] = (uint16_t)(b * 65535.0f + 0.5f);
    }
#else
    for (int x = 0; x < w; x++) {
        float r = (float)__builtin_bit_cast(__fp16, src_r[x]);
        float g = (float)__builtin_bit_cast(__fp16, src_g[x]);
        float b = (float)__builtin_bit_cast(__fp16, src_b[x]);
        r = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
        g = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
        b = b < 0.0f ? 0.0f : (b > 1.0f ? 1.0f : b);
        dst[3 * x + 0] = (uint16_t)(r * 65535.0f + 0.5f);
        dst[3 * x + 1] = (uint16_t)(g * 65535.0f + 0.5f);
        dst[3 * x + 2] = (uint16_t)(b * 65535.0f + 0.5f);
    }
#endif
}

// RGB48LE row to 8-bit luma row. Saturate 256 to 255 before narrowing.
static inline void gk_rgb48_row_to_luma(const uint16_t *src, uint8_t *dst, int w)
{
#ifdef GK_SIMD
    const uint32x4_t round = vdupq_n_u32(32768);
    int x = 0;
    for (; x + 8 <= w; x += 8) {
        uint16x8x3_t px = vld3q_u16(src + 3 * x);
        uint32x4_t alo = vmlaq_n_u32(vmlaq_n_u32(vmlaq_n_u32(round,
                            vmovl_u16(vget_low_u16(px.val[0])), 77),
                            vmovl_u16(vget_low_u16(px.val[1])), 150),
                            vmovl_u16(vget_low_u16(px.val[2])), 29);
        uint32x4_t ahi = vmlaq_n_u32(vmlaq_n_u32(vmlaq_n_u32(round,
                            vmovl_high_u16(px.val[0]), 77),
                            vmovl_high_u16(px.val[1]), 150),
                            vmovl_high_u16(px.val[2]), 29);
        uint16x8_t n16 = vcombine_u16(vshrn_n_u32(alo, 16), vshrn_n_u32(ahi, 16));
        vst1_u8(dst + x, vqmovn_u16(n16));
    }
    for (; x < w; x++) {
        unsigned r = src[3 * x + 0], g = src[3 * x + 1], b = src[3 * x + 2];
        unsigned level = (77u * r + 150u * g + 29u * b + 32768u) >> 16;
        dst[x] = (uint8_t)(level > 255u ? 255u : level);
    }
#else
    for (int x = 0; x < w; x++) {
        unsigned r = src[3 * x + 0], g = src[3 * x + 1], b = src[3 * x + 2];
        unsigned level = (77u * r + 150u * g + 29u * b + 32768u) >> 16;
        dst[x] = (uint8_t)(level > 255u ? 255u : level);
    }
#endif
}

// D (8x8-tile max mean abs diff) and fade (4x4-region max abs signed mean diff) on luma.
// Returns an exact maximum unless we only need to prove a threshold violation.
static inline double gk_tile_diff(const uint8_t *a, const uint8_t *b, int w, int h,
                                  double stop_above)
{
    double dmax = 0.0;
    for (int ty = 0; ty < h; ty += 8) {
        int th = h - ty < 8 ? h - ty : 8;
        for (int tx = 0; tx < w; tx += 8) {
            int tw = w - tx < 8 ? w - tx : 8;
            int64_t sum = 0;
#ifdef GK_SIMD
            if (tw == 8) {
                for (int y = 0; y < th; y++) {
                    uint8x8_t va = vld1_u8(a + (size_t)(ty + y) * w + tx);
                    uint8x8_t vb = vld1_u8(b + (size_t)(ty + y) * w + tx);
                    sum += vaddlv_u8(vabd_u8(va, vb));
                }
            } else {
                for (int y = 0; y < th; y++) {
                    const uint8_t *ra = a + (size_t)(ty + y) * w + tx;
                    const uint8_t *rb = b + (size_t)(ty + y) * w + tx;
                    for (int x = 0; x < tw; x++) {
                        int d = (int)ra[x] - (int)rb[x];
                        sum += d < 0 ? -d : d;
                    }
                }
            }
#else
            for (int y = 0; y < th; y++) {
                const uint8_t *ra = a + (size_t)(ty + y) * w + tx;
                const uint8_t *rb = b + (size_t)(ty + y) * w + tx;
                for (int x = 0; x < tw; x++) {
                    int d = (int)ra[x] - (int)rb[x];
                    sum += d < 0 ? -d : d;
                }
            }
#endif
            double mean = (double)sum / (double)(th * tw);
            if (mean > stop_above)
                return mean;
            if (mean > dmax)
                dmax = mean;
        }
    }
    return dmax;
}

static inline double gk_fade_only(const uint8_t *a, const uint8_t *b, int w, int h)
{
    double fmax = 0.0;
    for (int ry = 0; ry < 4; ry++) {
        int y0 = (int)((int64_t)h * ry / 4), y1 = (int)((int64_t)h * (ry + 1) / 4);
        for (int rx = 0; rx < 4; rx++) {
            int x0 = (int)((int64_t)w * rx / 4), x1 = (int)((int64_t)w * (rx + 1) / 4);
            if (x1 <= x0 || y1 <= y0)
                continue;
            int64_t sum = 0;
#ifdef GK_SIMD
            for (int y = y0; y < y1; y++) {
                const uint8_t *ra = a + (size_t)y * w;
                const uint8_t *rb = b + (size_t)y * w;
                int32_t row_sum = 0;
                int x = x0;
                int16x8_t acc = vdupq_n_s16(0);
                int chunks = 0;
                for (; x + 8 <= x1; x += 8) {
                    int16x8_t da = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(ra + x)));
                    int16x8_t db = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(rb + x)));
                    acc = vaddq_s16(acc, vsubq_s16(da, db));
                    if (++chunks == 100) { // flush: avoid int16 overflow on very wide rows
                        row_sum += vaddlvq_s16(acc);
                        acc = vdupq_n_s16(0);
                        chunks = 0;
                    }
                }
                row_sum += vaddlvq_s16(acc);
                for (; x < x1; x++)
                    row_sum += (int)ra[x] - (int)rb[x];
                sum += row_sum;
            }
#else
            for (int y = y0; y < y1; y++) {
                const uint8_t *ra = a + (size_t)y * w;
                const uint8_t *rb = b + (size_t)y * w;
                for (int x = x0; x < x1; x++)
                    sum += (int)ra[x] - (int)rb[x];
            }
#endif
            double mean = (double)sum / (double)((int64_t)(x1 - x0) * (y1 - y0));
            if (mean < 0)
                mean = -mean;
            if (mean > fmax)
                fmax = mean;
        }
    }
    return fmax;
}

// Kept as a full metric for diagnostic and existing callers.
static inline void gk_diff_metrics(const uint8_t *a, const uint8_t *b, int w, int h,
                                   double *out_D, double *out_fade)
{
    *out_D = gk_tile_diff(a, b, w, h, INFINITY);
    *out_fade = gk_fade_only(a, b, w, h);
}

// Only called after the original look-ahead, anchor and run guards.
// In non-verbose mode a rejected pair may report partial metrics. Decisions
// and verbose metrics are identical to the full rule on valid inputs.
static inline bool gk_can_reuse_luma(const uint8_t *a, const uint8_t *n,
                                    const uint8_t *p1, const uint8_t *p2,
                                    int w, int h, double limit, double fade_limit,
                                    bool verbose, double *dan, double *fan, const char **why)
{
    *why = "diff";
    *dan = *fan = 0.0;
    if (!p1 || !p2)
        return false;
    if (memcmp(a, n, (size_t)w * h) == 0) {
        // For each future X, D(A,X) == D(N,X), so neither rejection can fire.
        if (!(0.0 <= limit && 0.0 <= fade_limit))
            return false;
        *why = "v2";
        return true;
    }
    *dan = gk_tile_diff(a, n, w, h, verbose ? INFINITY : limit);
    if (!verbose && *dan > limit)
        return false;
    *fan = gk_fade_only(a, n, w, h);
    if (!(*dan <= limit && *fan <= fade_limit))
        return false;
    for (int k = 0; k < 2; k++) {
        const uint8_t *x = k ? p2 : p1;
        double ax = gk_tile_diff(a, x, w, h, INFINITY);
        if (ax <= limit && ax <= 1.5 * fmax(*dan, 0.5))
            continue;
        double nx = gk_tile_diff(n, x, w, h, INFINITY);
        if (ax > limit && nx <= limit) {
            *why = "change-starts";
            return false;
        }
        if (ax > 1.5 * fmax(fmax(*dan, nx), 0.5)) {
            *why = "drift";
            return false;
        }
    }
    *why = "v2";
    return true;
}

#endif /* GK_SIMD_H */
