/*
 * vf_grainkyu.m — Core ML / Apple Neural Engine upscaler filter for mpv.
 *
 * This file is part of mpv. Licensed under the GNU Lesser General Public
 * License version 2.1 or later (see the LICENSE.LGPL file of the mpv source).
 *
 * Filter name: grainkyu
 * Options:
 *   mode=upscale|both|restore   (default upscale)
 *       upscale : grainkyu_v1_<W>x<H>.mlmodelc    (2x V1 upscaler)
 *       both    : grainkyu_restore_v1_<W>x<H>.mlmodelc (1x restore) then grainkyu_v1
 *       restore : grainkyu_restore_v1_<W>x<H>.mlmodelc only (1x output)
 *   models-dir=<dir>            (default: $LMPV_COREML_DIR)
 *   reuse=yes|no                (default yes; content-based held-frame reuse, AnimeJaNai Rule V2
 *                                with 2-frame look-ahead + Aroha same-buffer fast path)
 *   reuse-threshold=<float>     (default 2.5, 8-bit levels, 8x8-tile max mean abs diff)
 *   reuse-fade=<float>          (default 0.15, 4x4-region max abs signed mean)
 *   reuse-max-run=<int>         (default 24)
 *   verbose=yes|no              (default no; per-decision log lines)
 *
 * Frames are received as RGB48LE (via an internal mp_autoconvert) and converted
 * to fp16 NCHW [1,3,H,W] MLMultiArray inputs for the "rgb" feature; the "upscaled"
 * output MLMultiArray is written back as RGB48LE. Missing models / unsupported
 * input sizes pass frames through unchanged (with a warning), never crash.
 *
 * The filter runs Core ML with MLComputeUnitsCPUAndNeuralEngine. Models are
 * loaded lazily per input size/mode and warmed up once (warm_ms is logged).
 * Reuse state (anchor frame + look-ahead queue) is cleared on reset/seek, EOF is
 * flushed in order, and the last two frames of a stream are always upscaled.
 */

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <CoreML/MLOptimizationHints.h>
#import <CoreVideo/CoreVideo.h>
#include <dispatch/dispatch.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>

#include "common/common.h"
#include "common/msg.h"
#include "filters/filter.h"
#include "filters/filter_internal.h"
#include "filters/f_autoconvert.h"
#include "filters/user_filters.h"
#include "misc/bstr.h"
#include "options/m_option.h"
#include "osdep/timer.h"
#include "video/csputils.h"
#include "video/img_format.h"
#include "video/mp_image.h"
#include "video/filter/grainkyu_simd.h"

enum gk_mode {
    GK_MODE_UPSCALE = 0,
    GK_MODE_BOTH = 1,
    GK_MODE_RESTORE = 2,
};

static const struct m_opt_choice_alternatives gk_mode_names[] = {
    {"upscale", GK_MODE_UPSCALE},
    {"both", GK_MODE_BOTH},
    {"restore", GK_MODE_RESTORE},
    {0}
};

struct gk_opts {
    int mode;
    char *models_dir;
    bool reuse;
    float reuse_threshold;
    float reuse_fade;
    int reuse_max_run;
    bool verbose;
    bool profile;
    char *dump_dir;
    int dump_max;
};

#define OPT_BASE_STRUCT struct gk_opts
static const struct m_option gk_opts_list[] = {
    {"mode", OPT_CHOICE_C(mode, gk_mode_names)},
    {"models-dir", OPT_STRING(models_dir)},
    {"reuse", OPT_BOOL(reuse)},
    {"reuse-threshold", OPT_FLOAT(reuse_threshold)},
    {"reuse-fade", OPT_FLOAT(reuse_fade)},
    {"reuse-max-run", OPT_INT(reuse_max_run)},
    {"verbose", OPT_BOOL(verbose)},
    {"profile", OPT_BOOL(profile)},
    {"dump-dir", OPT_STRING(dump_dir)},
    {"dump-max", OPT_INT(dump_max)},
    {0}
};

static const struct gk_opts gk_opts_def = {
    .mode = GK_MODE_UPSCALE,
    .models_dir = NULL,
    .reuse = true,
    .reuse_threshold = 2.5f,
    .reuse_fade = 0.15f,
    .reuse_max_run = 24,
    .verbose = false,
    .profile = false,
    .dump_dir = NULL,
    .dump_max = 4,
};

static const char *gk_mode_name(int mode)
{
    switch (mode) {
    case GK_MODE_BOTH: return "both";
    case GK_MODE_RESTORE: return "restore";
    default: return "upscale";
    }
}

/* ------------------------------------------------------------------------- */
/* Core ML engine (Objective-C)                                              */
/* ------------------------------------------------------------------------- */

// Create an IOSurface-backed fp16 MLMultiArray (NCHW, contiguous) for low-overhead ANE I/O.
// Returns nil on failure so the caller can fall back to a regular MLMultiArray.
static MLMultiArray *gk_make_pb_array(NSArray<NSNumber *> *shape)
{
    int w = shape[3].intValue;
    int h = shape[0].intValue * shape[1].intValue * shape[2].intValue;
    NSDictionary *attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        (id)kCVPixelBufferMetalCompatibilityKey: @YES,
    };
    CVPixelBufferRef pb = NULL;
    CVReturn r = CVPixelBufferCreate(kCFAllocatorDefault, w, h,
                                     kCVPixelFormatType_OneComponent16Half,
                                     (__bridge CFDictionaryRef)attrs, &pb);
    if (r != kCVReturnSuccess || !pb)
        return nil;
    MLMultiArray *arr = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:shape];
    if (!arr) {
        CVPixelBufferRelease(pb);
        return nil;
    }
    // The MLMultiArray takes ownership of pb and releases it on dealloc.
    return arr;
}

static void gk_zero_array(MLMultiArray *arr)
{
    CVPixelBufferRef pb = arr.pixelBuffer;
    if (pb) {
        CVPixelBufferLockBaseAddress(pb, 0);
        memset(CVPixelBufferGetBaseAddress(pb), 0, (size_t)arr.count * 2);
        CVPixelBufferUnlockBaseAddress(pb, 0);
    } else {
        memset(arr.dataPointer, 0, (size_t)arr.count * 2);
    }
}

@interface GKStage : NSObject {
@public
    MLModel *model;
    NSString *modelPath;
    MLMultiArray *inArr;
    MLMultiArray *outArr;
    NSString *inName;
    NSString *outName;
    int inW, inH, outW, outH;
    BOOL outBackings;
    // cached per-stage prediction plumbing (input array object identity is stable in the
    // common paths: stage's own inArr, or the previous stage's preallocated outArr)
    MLDictionaryFeatureProvider *provider;
    MLPredictionOptions *options;
    MLMultiArray *cachedInput;
}
- (BOOL)loadPath:(NSString *)path error:(NSString **)errmsg;
- (MLMultiArray *)runWithInput:(MLMultiArray *)input error:(NSString **)errmsg;
- (void)startFastModelLoad:(NSString *)path;
@end

@implementation GKStage

- (BOOL)loadPath:(NSString *)path error:(NSString **)errmsg
{
    if (![[NSFileManager defaultManager] fileExistsAtPath:path]) {
        if (errmsg) *errmsg = [NSString stringWithFormat:@"missing %@", path];
        return NO;
    }
    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    NSError *err = nil;
    MLModel *m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:path]
                                   configuration:cfg error:&err];
    [cfg release];
    if (!m) {
        if (errmsg) *errmsg = err ? [err localizedDescription] : @"model load failed";
        return NO;
    }
    model = [m retain];
    modelPath = [path copy];

    NSDictionary *ins = model.modelDescription.inputDescriptionsByName;
    NSDictionary *outs = model.modelDescription.outputDescriptionsByName;
    id inCand = ins[@"rgb"] ? @"rgb" : ins.allKeys.firstObject;
    id outCand = outs[@"upscaled"] ? @"upscaled" : outs.allKeys.firstObject;
    if (!inCand || !outCand) {
        if (errmsg) *errmsg = @"missing input/output feature";
        return NO;
    }
    inName = [(NSString *)inCand retain];
    outName = [(NSString *)outCand retain];

    MLMultiArrayConstraint *ic = [ins[inName] multiArrayConstraint];
    MLMultiArrayConstraint *oc = [outs[outName] multiArrayConstraint];
    if (!ic || !oc || ic.shape.count != 4 || oc.shape.count != 4) {
        if (errmsg) *errmsg = @"expected 4-D MLMultiArray features";
        return NO;
    }
    if (ic.dataType != MLMultiArrayDataTypeFloat16 ||
        oc.dataType != MLMultiArrayDataTypeFloat16) {
        if (errmsg) *errmsg = @"expected float16 MLMultiArray features";
        return NO;
    }
    inH = ic.shape[2].intValue;
    inW = ic.shape[3].intValue;
    outH = oc.shape[2].intValue;
    outW = oc.shape[3].intValue;

    inArr = gk_make_pb_array(ic.shape);
    if (!inArr)
        inArr = [[MLMultiArray alloc] initWithShape:ic.shape dataType:ic.dataType error:&err];
    if (!inArr) {
        if (errmsg) *errmsg = err ? [err localizedDescription] : @"input alloc failed";
        return NO;
    }
    outArr = gk_make_pb_array(oc.shape);
    if (!outArr)
        outArr = [[MLMultiArray alloc] initWithShape:oc.shape dataType:oc.dataType error:&err];
    if (!outArr) {
        if (errmsg) *errmsg = err ? [err localizedDescription] : @"output alloc failed";
        return NO;
    }
    outBackings = YES;
    return YES;
}

// Load a fastPrediction-specialized copy of the same model in the background. The regular model
// serves frames immediately (no 15 s stall on a cold cache); once specialization finishes, the
// stage atomically switches to it. The Core ML specialization cache is populated for next runs.
- (void)startFastModelLoad:(NSString *)path
{
    if (@available(macOS 15.0, *)) {
        if (getenv("GK_DEBUG_FAST")) fprintf(stderr, "grainkyu: fastPrediction load start (%s)\n", path.UTF8String);
        GKStage *me = [self retain];
        NSString *mpath = [path copy];
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool {
                MLModelConfiguration *fcfg = [[MLModelConfiguration alloc] init];
                fcfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                MLOptimizationHints *hints = [[MLOptimizationHints alloc] init];
                hints.specializationStrategy = MLSpecializationStrategyFastPrediction;
                fcfg.optimizationHints = hints;
                NSError *ferr = nil;
                MLModel *fast = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:mpath]
                                                 configuration:fcfg error:&ferr];
                [hints release];
                [fcfg release];
                if (getenv("GK_DEBUG_FAST"))
                    fprintf(stderr, "grainkyu: fastPrediction load %s (%s)\n", fast ? "OK" : "FAILED",
                            ferr ? ferr.localizedDescription.UTF8String : "-");
                if (fast) {
                    // fast is autoreleased (+1 owned by this pool); retain for the ivar and let
                    // the pool release its own +1 at the end of this block.
                    @synchronized(me) {
                        MLModel *old = me->model;
                        me->model = [fast retain];
                        [old release];
                    }
                }
                [mpath release];
                [me release];
            }
        });
    }
}

- (MLMultiArray *)runWithInput:(MLMultiArray *)input error:(NSString **)errmsg
{
    NSError *err = nil;
    MLModel *cur = nil;
    @synchronized(self) { cur = [model retain]; }
    if (!cur) {
        if (errmsg) *errmsg = @"no model";
        return nil;
    }
    if (!options) {
        options = [[MLPredictionOptions alloc] init];
        if (outBackings)
            options.outputBackings = @{outName: outArr};
    }
    if (!provider || cachedInput != input) {
        [provider release];
        provider = nil;
        [cachedInput release];
        cachedInput = [input retain];
        MLFeatureValue *fv = [MLFeatureValue featureValueWithMultiArray:input];
        provider = [[MLDictionaryFeatureProvider alloc]
                       initWithDictionary:@{inName: fv} error:&err];
        if (!provider) {
            if (errmsg) *errmsg = err ? [err localizedDescription] : @"input provider failed";
            [cur release];
            return nil;
        }
    }
    id<MLFeatureProvider> res = nil;
    if (outBackings) {
        res = [cur predictionFromFeatures:provider options:options error:&err];
        if (!res) {
            // outputBackings not accepted for this model: fall back to plain prediction
            outBackings = NO;
            options.outputBackings = nil;
            err = nil;
        }
    }
    if (!res)
        res = [cur predictionFromFeatures:provider options:options error:&err];
    [cur release];
    if (!res) {
        if (errmsg) *errmsg = err ? [err localizedDescription] : @"prediction failed";
        return nil;
    }
    MLMultiArray *arr = [[res featureValueForName:outName] multiArrayValue];
    if (!arr) {
        if (errmsg) *errmsg = @"prediction returned no multiArray";
        return nil;
    }
    return arr;
}

- (void)dealloc
{
    [model release];
    [modelPath release];
    [inArr release];
    [outArr release];
    [inName release];
    [outName release];
    [provider release];
    [options release];
    [cachedInput release];
    [super dealloc];
}

@end

@interface GKEngine : NSObject {
@public
    int mode;
    int inW, inH, outW, outH, scale;
    GKStage *stageR;   // restore 1x (mode both/restore)
    GKStage *stageV;   // grainkyu_v1 2x (mode upscale/both)
    NSString *lastErr;
    double t_fill_ns, t_pred_ns, t_read_ns;
    int64_t prof_frames;
    int backings_state;   // 0 unknown, 1 outputBackings accepted, 2 fallback to plain prediction
}
- (BOOL)loadDir:(NSString *)dir mode:(int)modeIn width:(int)w height:(int)h error:(NSString **)errmsg;
- (double)warmup;
- (BOOL)processInput:(const struct mp_image *)in toOutput:(struct mp_image *)out;
@end

@implementation GKEngine

- (BOOL)loadDir:(NSString *)dir mode:(int)modeIn width:(int)w height:(int)h error:(NSString **)errmsg
{
    mode = modeIn;
    inW = w;
    inH = h;
    scale = (mode == GK_MODE_RESTORE) ? 1 : 2;
    outW = w * scale;
    outH = h * scale;

    if (mode == GK_MODE_RESTORE || mode == GK_MODE_BOTH) {
        NSString *name = [NSString stringWithFormat:@"grainkyu_restore_v1_%dx%d.mlmodelc", w, h];
        GKStage *st = [[GKStage alloc] init];
        if (![st loadPath:[dir stringByAppendingPathComponent:name] error:errmsg]) {
            [st release];
            return NO;
        }
        if (st->inW != w || st->inH != h || st->outW != w || st->outH != h) {
            if (errmsg) *errmsg = [NSString stringWithFormat:@"restore model shape %dx%d->%dx%d != expected %dx%d (1x)",
                                   st->inW, st->inH, st->outW, st->outH, w, h];
            [st release];
            return NO;
        }
        stageR = st;
    }
    if (mode == GK_MODE_UPSCALE || mode == GK_MODE_BOTH) {
        NSString *name = [NSString stringWithFormat:@"grainkyu_v1_%dx%d.mlmodelc", w, h];
        GKStage *st = [[GKStage alloc] init];
        if (![st loadPath:[dir stringByAppendingPathComponent:name] error:errmsg]) {
            [st release];
            return NO;
        }
        if (st->inW != w || st->inH != h || st->outW != 2 * w || st->outH != 2 * h) {
            if (errmsg) *errmsg = [NSString stringWithFormat:@"v1 model shape %dx%d->%dx%d != expected %dx%d (2x)",
                                   st->inW, st->inH, st->outW, st->outH, w, h];
            [st release];
            return NO;
        }
        stageV = st;
    }
    return YES;
}

- (void)fillInput:(MLMultiArray *)arr fromRGB48:(const struct mp_image *)img
{
    CVPixelBufferRef pb = arr.pixelBuffer;
    if (pb) {
        int w = img->w, h = img->h;
        size_t plane = (size_t)w * (size_t)h;
        CVPixelBufferLockBaseAddress(pb, 0);
        uint16_t *p = (uint16_t *)CVPixelBufferGetBaseAddress(pb);
        if (p) {
            for (int y = 0; y < h; y++) {
                const uint16_t *row = (const uint16_t *)(img->planes[0] + (size_t)y * img->stride[0]);
                uint16_t *pr = p + (size_t)y * w;
                gk_rgb48_row_to_fp16(row, pr, pr + plane, pr + 2 * plane, w);
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, 0);
        return;
    }
    long sC = arr.strides[1].longValue;
    long sH = arr.strides[2].longValue;
    long sW = arr.strides[3].longValue;
    uint16_t *p = (uint16_t *)arr.dataPointer;   // raw fp16 bits
    int w = img->w, h = img->h;
    if (sW == 1) {
        // contiguous NCHW: NEON RGB48LE -> fp16 rows (same bits as the scalar path)
        for (int y = 0; y < h; y++) {
            const uint16_t *row = (const uint16_t *)(img->planes[0] + (size_t)y * img->stride[0]);
            uint16_t *pr = p + (size_t)y * sH;
            gk_rgb48_row_to_fp16(row, pr, pr + sC, pr + 2 * sC, w);
        }
        return;
    }
    // non-contiguous strides: scalar fallback
    const float inv = 1.0f / 65535.0f;
    for (int y = 0; y < h; y++) {
        const uint16_t *row = (const uint16_t *)(img->planes[0] + (size_t)y * img->stride[0]);
        uint16_t *pr = p + (size_t)y * sH;
        for (int x = 0; x < w; x++) {
            pr[x * sW] = gk_f32_to_f16_bits(row[3 * x + 0] * inv);
            pr[sC + x * sW] = gk_f32_to_f16_bits(row[3 * x + 1] * inv);
            pr[2 * sC + x * sW] = gk_f32_to_f16_bits(row[3 * x + 2] * inv);
        }
    }
}

- (void)readOutput:(MLMultiArray *)arr toRGB48:(struct mp_image *)out
{
    CVPixelBufferRef pb = arr.pixelBuffer;
    if (pb) {
        int w = out->w, h = out->h;
        size_t plane = (size_t)w * (size_t)h;
        CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        const uint16_t *q = (const uint16_t *)CVPixelBufferGetBaseAddress(pb);
        if (q) {
            for (int y = 0; y < h; y++) {
                uint16_t *row = (uint16_t *)(out->planes[0] + (size_t)y * out->stride[0]);
                const uint16_t *qr = q + (size_t)y * w;
                gk_fp16_to_rgb48_row(qr, qr + plane, qr + 2 * plane, row, w);
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        return;
    }
    long sC = arr.strides[1].longValue;
    long sH = arr.strides[2].longValue;
    long sW = arr.strides[3].longValue;
    const uint16_t *q = (const uint16_t *)arr.dataPointer;   // raw fp16 bits
    int w = out->w, h = out->h;
    if (sW == 1) {
        // contiguous NCHW: NEON fp16 -> RGB48LE (clamp 0..1, *65535 + 0.5, exact scalar result)
        for (int y = 0; y < h; y++) {
            uint16_t *row = (uint16_t *)(out->planes[0] + (size_t)y * out->stride[0]);
            const uint16_t *qr = q + (size_t)y * sH;
            gk_fp16_to_rgb48_row(qr, qr + sC, qr + 2 * sC, row, w);
        }
        return;
    }
    // non-contiguous strides: scalar fallback
    for (int y = 0; y < h; y++) {
        uint16_t *row = (uint16_t *)(out->planes[0] + (size_t)y * out->stride[0]);
        const uint16_t *qr = q + (size_t)y * sH;
        for (int x = 0; x < w; x++) {
            float r = (float)__builtin_bit_cast(__fp16, qr[x * sW]);
            float g = (float)__builtin_bit_cast(__fp16, qr[sC + x * sW]);
            float b = (float)__builtin_bit_cast(__fp16, qr[2 * sC + x * sW]);
            r = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
            g = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
            b = b < 0.0f ? 0.0f : (b > 1.0f ? 1.0f : b);
            row[3 * x + 0] = (uint16_t)(r * 65535.0f + 0.5f);
            row[3 * x + 1] = (uint16_t)(g * 65535.0f + 0.5f);
            row[3 * x + 2] = (uint16_t)(b * 65535.0f + 0.5f);
        }
    }
}

- (BOOL)processInput:(const struct mp_image *)in toOutput:(struct mp_image *)out
{
    @autoreleasepool {
        NSString *err = nil;
        int64_t t0 = mp_time_ns();
        if (stageR) {
            [self fillInput:stageR->inArr fromRGB48:in];
            t_fill_ns += (double)(mp_time_ns() - t0);
            t0 = mp_time_ns();
            MLMultiArray *mid = [stageR runWithInput:stageR->inArr error:&err];
            if (!mid) {
                [lastErr release];
                lastErr = [err retain];
                return NO;
            }
            if (stageV) {
                MLMultiArray *vout = [stageV runWithInput:mid error:&err];
                t_pred_ns += (double)(mp_time_ns() - t0);
                if (!vout) {
                    [lastErr release];
                    lastErr = [err retain];
                    return NO;
                }
                backings_state = stageV->outBackings ? 1 : 2;
                t0 = mp_time_ns();
                [self readOutput:vout toRGB48:out];
                t_read_ns += (double)(mp_time_ns() - t0);
            } else {
                t_pred_ns += (double)(mp_time_ns() - t0);
                backings_state = stageR->outBackings ? 1 : 2;
                t0 = mp_time_ns();
                [self readOutput:mid toRGB48:out];
                t_read_ns += (double)(mp_time_ns() - t0);
            }
        } else if (stageV) {
            [self fillInput:stageV->inArr fromRGB48:in];
            t_fill_ns += (double)(mp_time_ns() - t0);
            t0 = mp_time_ns();
            MLMultiArray *vout = [stageV runWithInput:stageV->inArr error:&err];
            t_pred_ns += (double)(mp_time_ns() - t0);
            if (!vout) {
                [lastErr release];
                lastErr = [err retain];
                return NO;
            }
            backings_state = stageV->outBackings ? 1 : 2;
            t0 = mp_time_ns();
            [self readOutput:vout toRGB48:out];
            t_read_ns += (double)(mp_time_ns() - t0);
        }
        prof_frames++;
        return YES;
    }
}

- (double)warmup
{
    @autoreleasepool {
        NSString *err = nil;
        int64_t t0 = mp_time_ns();
        if (stageR) {
            gk_zero_array(stageR->inArr);
            if (![stageR runWithInput:stageR->inArr error:&err])
                return -1.0;
        }
        if (stageV) {
            gk_zero_array(stageV->inArr);
            if (![stageV runWithInput:stageV->inArr error:&err])
                return -1.0;
        }
        // Start fastPrediction specialization only after warmup/first prediction, so the
        // regular model is ready and the first frame is not blocked by the Core ML compiler.
        if (stageR && stageR->modelPath)
            [stageR startFastModelLoad:stageR->modelPath];
        if (stageV && stageV->modelPath)
            [stageV startFastModelLoad:stageV->modelPath];
        return MP_TIME_NS_TO_MS(mp_time_ns() - t0);
    }
}

- (void)dealloc
{
    [stageR release];
    [stageV release];
    [lastErr release];
    [super dealloc];
}

@end

/* ------------------------------------------------------------------------- */
/* Filter state + helpers (C)                                                */
/* ------------------------------------------------------------------------- */

struct gk_queue_entry {
    struct mp_image *in;   // RGB48LE frame (owned reference)
    uint8_t *luma;         // w*h 8-bit luma (owned, talloc)
};

struct gk_priv {
    struct gk_opts *opts;
    struct mp_autoconvert *conv;
    int rgb_fmt;
    char *models_dir;

    void *engine;          // GKEngine *
    int engine_mode;
    int engine_w, engine_h;
    int state;             // 0 unknown, 1 active, 2 passthrough
    int out_scale;

    struct gk_queue_entry q[3];
    int qlen;

    struct mp_image *anchor_in;
    uint8_t *anchor_luma;
    struct mp_image *anchor_out;
    int reuse_run;

    int64_t frames, reused, upscaled;
    double warm_ms;
    double inf_ms_sum;
    int64_t inf_count;
    double t_luma_ns, t_diff_ns, t_alloc_ns;
    int64_t dump_count;

    bool conv_eof;
    bool eof_sent;
};

static int gk_rgb48_fmt(void)
{
    return mp_imgfmt_from_name(bstr0("rgb48le"));
}

static uint8_t *gk_luma_from_rgb48(const struct mp_image *img)
{
    int w = img->w, h = img->h;
    uint8_t *luma = talloc_array(NULL, uint8_t, (size_t)w * h);
    if (!luma)
        return NULL;
    for (int y = 0; y < h; y++) {
        const uint16_t *row = (const uint16_t *)(img->planes[0] + (size_t)y * img->stride[0]);
        gk_rgb48_row_to_luma(row, luma + (size_t)y * w, w);
    }
    return luma;
}

static void gk_engine_destroy(struct gk_priv *p)
{
    if (p->engine) {
        [(GKEngine *)p->engine release];
        p->engine = NULL;
    }
    p->state = 0;
    p->engine_w = p->engine_h = 0;
}

static void gk_clear_reuse(struct gk_priv *p)
{
    for (int i = 0; i < 3; i++) {
        mp_image_unrefp(&p->q[i].in);
        TA_FREEP(&p->q[i].luma);
    }
    p->qlen = 0;
    mp_image_unrefp(&p->anchor_in);
    TA_FREEP(&p->anchor_luma);
    mp_image_unrefp(&p->anchor_out);
    p->reuse_run = 0;
}

// Returns 0 if the frame can be processed (active), 1 if it must be passed through.
static int gk_ensure_state(struct mp_filter *f, struct mp_image *img)
{
    struct gk_priv *p = f->priv;
    int w = img->w, h = img->h;

    if (p->state != 0 && p->engine_w == w && p->engine_h == h)
        return p->state == 2 ? 1 : 0;

    gk_engine_destroy(p);
    p->engine_w = w;
    p->engine_h = h;

    if (!p->models_dir) {
        const char *d = (p->opts->models_dir && p->opts->models_dir[0]) ? p->opts->models_dir
                                                                         : getenv("LMPV_COREML_DIR");
        p->models_dir = talloc_strdup(p, d ? d : "");
    }
    if (!p->models_dir[0]) {
        MP_WARN(f, "grainkyu: no models-dir and LMPV_COREML_DIR is not set; "
                   "passing frames through unchanged\n");
        p->state = 2;
        return 1;
    }

    int mode = p->opts->mode;
    bool need_r = (mode == GK_MODE_BOTH || mode == GK_MODE_RESTORE);
    bool need_v = (mode == GK_MODE_BOTH || mode == GK_MODE_UPSCALE);
    char rpath[PATH_MAX], vpath[PATH_MAX];
    snprintf(rpath, sizeof(rpath), "%s/grainkyu_restore_v1_%dx%d.mlmodelc", p->models_dir, w, h);
    snprintf(vpath, sizeof(vpath), "%s/grainkyu_v1_%dx%d.mlmodelc", p->models_dir, w, h);
    bool have_r = access(rpath, F_OK) == 0;
    bool have_v = access(vpath, F_OK) == 0;
    if ((need_r && !have_r) || (need_v && !have_v)) {
        MP_WARN(f, "grainkyu: models for %dx%d (mode=%s) not found in %s (restore=%s, v1=%s); "
                   "passing frames through unchanged\n",
                w, h, gk_mode_name(mode), p->models_dir,
                have_r ? "yes" : "no", have_v ? "yes" : "no");
        p->state = 2;
        return 1;
    }

    GKEngine *eng = [[GKEngine alloc] init];
    NSString *errmsg = nil;
    if (![eng loadDir:[NSString stringWithUTF8String:p->models_dir] mode:mode
                width:w height:h error:&errmsg]) {
        MP_ERR(f, "grainkyu: failed to load models for %dx%d: %s\n", w, h,
               errmsg ? [errmsg UTF8String] : "unknown error");
        [eng release];
        p->state = 2;
        return 1;
    }
    double warm = [eng warmup];
    if (warm < 0) {
        MP_ERR(f, "grainkyu: warmup inference failed for %dx%d; passing frames through\n", w, h);
        [eng release];
        p->state = 2;
        return 1;
    }
    p->engine = (void *)eng; // retained by alloc
    p->out_scale = eng->scale;
    p->warm_ms = warm;
    p->state = 1;
    MP_INFO(f, "grainkyu: loaded models for %dx%d -> %dx%d (mode=%s, %s%s, ANE), warm=%.1f ms\n",
            w, h, eng->outW, eng->outH, gk_mode_name(mode),
            need_r ? "restore" : "", mode == GK_MODE_BOTH ? "+v1" : (need_v ? "v1" : ""), warm);
    return 0;
}

static struct mp_image *gk_make_out_frame(struct mp_filter *f, struct mp_image *in,
                                          int out_w, int out_h)
{
    struct gk_priv *p = f->priv;
    struct mp_image *out = mp_image_alloc(p->rgb_fmt, out_w, out_h);
    if (!out)
        return NULL;
    struct mp_image_params par = in->params;
    int in_w = par.w > 0 ? par.w : in->w;
    int in_h = par.h > 0 ? par.h : in->h;
    par.imgfmt = p->rgb_fmt;
    par.imgfmt_name = NULL;
    par.hw_subfmt = 0;
    par.w = out_w;
    par.h = out_h;
    // The input frame may carry a crop rect from the decoder (closed cropping, often the
    // full-frame crop=WxH+0+0). It has to be scaled together with the output size; leaving
    // the input-size crop on a 2x frame makes the VO display only that crop (2x zoom bug).
    // With no valid input crop, clear the crop so the whole output frame is shown.
    if (in_w > 0 && in_h > 0 && mp_image_crop_valid(&in->params)) {
        struct mp_rect c = in->params.crop;
        par.crop.x0 = (int)((int64_t)c.x0 * out_w / in_w);
        par.crop.y0 = (int)((int64_t)c.y0 * out_h / in_h);
        par.crop.x1 = (int)((int64_t)c.x1 * out_w / in_w);
        par.crop.y1 = (int)((int64_t)c.y1 * out_h / in_h);
        if (!mp_image_crop_valid(&par))
            par.crop = (struct mp_rect){0};
    } else {
        par.crop = (struct mp_rect){0};
    }
    par.repr.sys = PL_COLOR_SYSTEM_RGB;
    par.repr.levels = PL_COLOR_LEVELS_FULL;
    par.repr.alpha = PL_ALPHA_NONE;
    par.color.hdr = (struct pl_hdr_metadata){0};
    par.no_dovi = true;
    par.no_enhancement_layer = true;
    par.chroma_location = PL_CHROMA_UNKNOWN;
    mp_image_params_guess_csp(&par);
    mp_image_set_params(out, &par);
    out->pts = in->pts;
    out->pkt_duration = in->pkt_duration;
    out->pict_type = in->pict_type;
    out->fields = in->fields;
    out->nominal_fps = in->nominal_fps;
    return out;
}

static struct mp_image *gk_infer(struct mp_filter *f, struct mp_image *in)
{
    struct gk_priv *p = f->priv;
    GKEngine *eng = (GKEngine *)p->engine;
    int64_t ta = mp_time_ns();
    struct mp_image *out = gk_make_out_frame(f, in, eng->outW, eng->outH);
    p->t_alloc_ns += (double)(mp_time_ns() - ta);
    if (!out)
        return NULL;
    if (![eng processInput:in toOutput:out]) {
        const char *msg = eng->lastErr ? [eng->lastErr UTF8String] : "unknown error";
        MP_ERR(f, "grainkyu: inference failed: %s\n", msg);
        talloc_free(out);
        return NULL;
    }
    return out;
}

static void gk_log_stats(struct mp_filter *f, bool final)
{
    struct gk_priv *p = f->priv;
    if (p->frames <= 0)
        return;
    double reuse_pct = 100.0 * (double)p->reused / (double)p->frames;
    double avg = p->inf_count ? p->inf_ms_sum / (double)p->inf_count : 0.0;
    MP_INFO(f, "grainkyu: %s frames=%lld reused=%lld upscaled=%lld reuse=%.1f%% "
               "avg_inference=%.2f ms warm=%.1f ms\n",
            final ? "done" : "stats", (long long)p->frames, (long long)p->reused,
            (long long)p->upscaled, reuse_pct, avg, p->warm_ms);
    if (p->opts->profile) {
        GKEngine *eng = (GKEngine *)p->engine;
        double inf = p->inf_count ? (double)p->inf_count : 1.0;
        double nfr = p->frames > 0 ? (double)p->frames : 1.0;
        double alloc_a = p->t_alloc_ns / 1e6 / inf;
        double luma_a = p->t_luma_ns / 1e6 / nfr;
        double diff_a = p->t_diff_ns / 1e6 / nfr;
        double fill_a = 0, pred_a = 0, read_a = 0;
        int bstate = 0;
        if (eng) {
            double n = eng->prof_frames ? (double)eng->prof_frames : 1.0;
            fill_a = eng->t_fill_ns / 1e6 / n;
            pred_a = eng->t_pred_ns / 1e6 / n;
            read_a = eng->t_read_ns / 1e6 / n;
            bstate = eng->backings_state;
        }
        MP_INFO(f, "grainkyu: prof frames=%lld inf=%lld avg_ms total=%.2f alloc=%.2f fill=%.2f "
                   "pred=%.2f read=%.2f luma=%.2f diff=%.2f backings=%s\n",
                (long long)p->frames, (long long)p->inf_count, avg, alloc_a, fill_a, pred_a,
                read_a, luma_a, diff_a,
                bstate == 1 ? "accepted" : (bstate == 2 ? "fallback" : "unknown"));
    }
}

static void gk_dump_output(struct mp_filter *f, struct mp_image *out)
{
    struct gk_priv *p = f->priv;
    if (!p->opts->dump_dir || !p->opts->dump_dir[0])
        return;
    if (p->opts->dump_max > 0 && p->dump_count >= p->opts->dump_max)
        return;
    if (out->imgfmt != p->rgb_fmt || out->num_planes != 1 || out->w <= 0 || out->h <= 0) {
        p->dump_count++;
        return;
    }
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/dump_%04lld_pts%.3f.raw", p->opts->dump_dir,
             (long long)p->dump_count, out->pts);
    FILE *fp = fopen(path, "wb");
    if (fp) {
        size_t row_bytes = (size_t)out->w * 6;
        for (int y = 0; y < out->h; y++)
            fwrite(out->planes[0] + (size_t)y * out->stride[0], 1, row_bytes, fp);
        fclose(fp);
    }
    p->dump_count++;
}

static void gk_emit(struct mp_filter *f)
{
    struct gk_priv *p = f->priv;
    struct gk_queue_entry *e = &p->q[0];
    struct mp_image *in = e->in;

    if (p->state == 1 && p->engine) {
        bool has_l1 = p->qlen >= 2, has_l2 = p->qlen >= 3;
        bool reuse = false;
        double d_an = 0.0, f_an = 0.0;
        const char *why = "";
        if (p->opts->reuse && p->anchor_in && p->anchor_out &&
            p->reuse_run < p->opts->reuse_max_run) {
            if (p->anchor_in->planes[0] == in->planes[0] &&
                p->anchor_in->imgfmt == in->imgfmt && p->anchor_in->w == in->w &&
                p->anchor_in->h == in->h &&
                mp_image_params_equal(&p->anchor_in->params, &in->params) &&
                in->pts != MP_NOPTS_VALUE && p->anchor_in->pts != MP_NOPTS_VALUE &&
                in->pts > p->anchor_in->pts && in->pts - p->anchor_in->pts < 0.1) {
                reuse = true;
                why = "same-buffer";
            } else if (has_l1 && has_l2 && e->luma && p->anchor_luma) {
                { int64_t td = mp_time_ns();
                  gk_diff_metrics(p->anchor_luma, e->luma, in->w, in->h, &d_an, &f_an);
                  p->t_diff_ns += (double)(mp_time_ns() - td); }
                if (d_an <= p->opts->reuse_threshold && f_an <= p->opts->reuse_fade) {
                    bool ok = true;
                    why = "v2";
                    for (int k = 1; k <= 2 && ok; k++) {
                        struct gk_queue_entry *x = &p->q[k];
                        double d_ax, f_ax, d_nx, f_nx;
                        { int64_t td = mp_time_ns();
                          gk_diff_metrics(p->anchor_luma, x->luma, in->w, in->h, &d_ax, &f_ax);
                          p->t_diff_ns += (double)(mp_time_ns() - td); }
                        { int64_t td = mp_time_ns();
                          gk_diff_metrics(e->luma, x->luma, in->w, in->h, &d_nx, &f_nx);
                          p->t_diff_ns += (double)(mp_time_ns() - td); }
                        if (d_ax > p->opts->reuse_threshold &&
                            d_nx <= p->opts->reuse_threshold) {
                            ok = false;
                            why = "change-starts";
                            break;
                        }
                        double thr = 1.5 * fmax(fmax(d_an, d_nx), 0.5);
                        if (d_ax > thr) {
                            ok = false;
                            why = "drift";
                            break;
                        }
                    }
                    reuse = ok;
                } else {
                    why = "diff";
                }
            } else {
                why = (has_l1 && has_l2) ? "no-anchor" : "eof-lookahead";
            }
        } else {
            why = p->opts->reuse ? "max-run-or-anchor" : "reuse-off";
        }

        if (reuse) {
            struct mp_image *out = mp_image_new_ref(p->anchor_out);
            if (out) {
                out->pts = in->pts;
                out->pkt_duration = in->pkt_duration;
                p->reuse_run++;
                p->reused++;
                if (p->opts->verbose)
                    MP_INFO(f, "grainkyu: reuse  pts=%.3f D=%.3f fade=%.3f (%s) run=%d\n",
                            in->pts, d_an, f_an, why, p->reuse_run);
                gk_dump_output(f, out);
                mp_pin_in_write(f->ppins[1], MAKE_FRAME(MP_FRAME_VIDEO, out));
                goto pop;
            }
            // allocation failure: fall through to inference
        }

        int64_t t0 = mp_time_ns();
        struct mp_image *out = gk_infer(f, in);
        double dt = MP_TIME_NS_TO_MS(mp_time_ns() - t0);
        if (out) {
            p->inf_ms_sum += dt;
            p->inf_count++;
            mp_image_setrefp(&p->anchor_in, in);
            TA_FREEP(&p->anchor_luma);
            p->anchor_luma = e->luma;
            e->luma = NULL;
            mp_image_setrefp(&p->anchor_out, out);
            p->reuse_run = 0;
            p->upscaled++;
            if (p->opts->verbose)
                MP_INFO(f, "grainkyu: upscale pts=%.3f D=%.3f fade=%.3f (%s) infer=%.2f ms\n",
                        in->pts, d_an, f_an, reuse ? "reuse-failed" : why, dt);
            gk_dump_output(f, out);
            mp_pin_in_write(f->ppins[1], MAKE_FRAME(MP_FRAME_VIDEO, out));
            goto pop;
        }
        // inference failed: disable the engine and pass frames through from now on
        gk_engine_destroy(p);
        p->state = 2;
    }

    // passthrough: forward the converted input frame unchanged
    {
        struct mp_image *out = e->in;
        e->in = NULL;
        gk_dump_output(f, out);
        mp_pin_in_write(f->ppins[1], MAKE_FRAME(MP_FRAME_VIDEO, out));
    }

pop:
    mp_image_unrefp(&p->q[0].in);
    TA_FREEP(&p->q[0].luma);
    p->q[0] = p->q[1];
    p->q[1] = p->q[2];
    p->q[2] = (struct gk_queue_entry){0};
    p->qlen--;
    p->frames++;
    if (!p->opts->verbose && p->frames % 240 == 0)
        gk_log_stats(f, false);
}

static void gk_process(struct mp_filter *f)
{
    struct gk_priv *p = f->priv;
    struct mp_filter *conv = p->conv->f;

    // (1) feed raw input frames into the RGB48LE autoconvert filter
    if (mp_pin_can_transfer_data(conv->pins[0], f->ppins[0])) {
        struct mp_frame fr = mp_pin_out_read(f->ppins[0]);
        mp_pin_in_write(conv->pins[0], fr);
    }

    // (2) pull converted frames and emit output
    for (;;) {
        if (!p->conv_eof && p->qlen < 3) {
            if (mp_pin_out_has_data(conv->pins[1])) {
                struct mp_frame fr = mp_pin_out_read(conv->pins[1]);
                if (fr.type == MP_FRAME_EOF) {
                    p->conv_eof = true;
                } else if (fr.type == MP_FRAME_VIDEO) {
                    struct mp_image *img = fr.data;
                    gk_ensure_state(f, img);
                    struct gk_queue_entry *q = &p->q[p->qlen++];
                    q->in = img;
                    if (p->state == 1 && p->opts->reuse) {
                        int64_t tl = mp_time_ns();
                        q->luma = gk_luma_from_rgb48(img);
                        p->t_luma_ns += (double)(mp_time_ns() - tl);
                    } else {
                        q->luma = NULL;   // reuse=no / passthrough: luma is never read
                    }
                } else {
                    mp_pin_in_write(f->ppins[1], fr);
                }
                continue;
            }
        }

        int need = (p->state == 1 && p->opts->reuse) ? 3 : 1;
        bool ready = (p->qlen >= need) || (p->conv_eof && p->qlen > 0);
        if (ready && mp_pin_in_needs_data(f->ppins[1])) {
            gk_emit(f);
            continue;
        }

        if (p->conv_eof && p->qlen == 0) {
            if (!p->eof_sent && mp_pin_in_needs_data(f->ppins[1])) {
                mp_pin_in_write(f->ppins[1], MP_EOF_FRAME);
                p->eof_sent = true;
                gk_log_stats(f, true);
            }
            break;
        }
        break;
    }

    // (3) request more data
    if (!p->conv_eof && p->qlen < 3)
        mp_pin_out_request_data(conv->pins[1]);
    mp_pin_out_request_data(f->ppins[0]);
}

static void gk_reset(struct mp_filter *f)
{
    struct gk_priv *p = f->priv;
    gk_clear_reuse(p);
    p->conv_eof = false;
    p->eof_sent = false;
}

static void gk_destroy(struct mp_filter *f)
{
    struct gk_priv *p = f->priv;
    gk_clear_reuse(p);
    gk_engine_destroy(p);
}

static const struct mp_filter_info grainkyu_filter = {
    .name = "grainkyu",
    .process = gk_process,
    .reset = gk_reset,
    .destroy = gk_destroy,
    .priv_size = sizeof(struct gk_priv),
};

static struct mp_filter *gk_create(struct mp_filter *parent, void *options)
{
    struct mp_filter *f = mp_filter_create(parent, &grainkyu_filter);
    if (!f) {
        talloc_free(options);
        return NULL;
    }
    mp_filter_add_pin(f, MP_PIN_IN, "in");
    mp_filter_add_pin(f, MP_PIN_OUT, "out");

    struct gk_priv *p = f->priv;
    p->opts = talloc_steal(p, options);
    p->rgb_fmt = gk_rgb48_fmt();
    if (!p->rgb_fmt) {
        MP_ERR(f, "grainkyu: rgb48le image format unavailable\n");
        return NULL;
    }
    p->conv = mp_autoconvert_create(f);
    if (!p->conv) {
        MP_ERR(f, "grainkyu: failed to create autoconvert filter\n");
        return NULL;
    }
    mp_autoconvert_add_imgfmt(p->conv, p->rgb_fmt, 0);

    MP_INFO(f, "grainkyu: mode=%s reuse=%s threshold=%.2f fade=%.2f max-run=%d "
               "models-dir=%s\n",
            gk_mode_name(p->opts->mode), p->opts->reuse ? "yes" : "no",
            p->opts->reuse_threshold, p->opts->reuse_fade, p->opts->reuse_max_run,
            (p->opts->models_dir && p->opts->models_dir[0]) ? p->opts->models_dir
                                                           : "(env LMPV_COREML_DIR)");
    return f;
}

const struct mp_user_filter_entry vf_grainkyu = {
    .desc = {
        .description = "Core ML / Apple Neural Engine upscaler (Grainkyu)",
        .name = "grainkyu",
        .priv_size = sizeof(OPT_BASE_STRUCT),
        .priv_defaults = &gk_opts_def,
        .options = gk_opts_list,
    },
    .create = gk_create,
};
