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
#include <pthread.h>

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
// Async-pipeline split: main thread does fill/read, worker thread does predict.
- (BOOL)fillInputFromRGB48:(const struct mp_image *)in;
- (MLMultiArray *)predict;
- (void)readOutputArray:(MLMultiArray *)arr toRGB48:(struct mp_image *)out;
- (void)startFastLoads;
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

- (BOOL)fillInputFromRGB48:(const struct mp_image *)in
{
    @autoreleasepool {
        int64_t t0 = mp_time_ns();
        if (stageR)
            [self fillInput:stageR->inArr fromRGB48:in];
        else if (stageV)
            [self fillInput:stageV->inArr fromRGB48:in];
        else
            return NO;
        t_fill_ns += (double)(mp_time_ns() - t0);
        return YES;
    }
}

// Runs the model chain on the already-filled input arrays. Called from the worker thread;
// the main thread must not touch this engine's arrays until the job is marked done.
- (MLMultiArray *)predict
{
    @autoreleasepool {
        NSString *err = nil;
        int64_t t0 = mp_time_ns();
        if (stageR) {
            MLMultiArray *mid = [stageR runWithInput:stageR->inArr error:&err];
            if (!mid) {
                [lastErr release];
                lastErr = [err retain];
                return nil;
            }
            if (stageV) {
                MLMultiArray *vout = [stageV runWithInput:mid error:&err];
                t_pred_ns += (double)(mp_time_ns() - t0);
                if (!vout) {
                    [lastErr release];
                    lastErr = [err retain];
                    return nil;
                }
                backings_state = stageV->outBackings ? 1 : 2;
                return vout;
            }
            t_pred_ns += (double)(mp_time_ns() - t0);
            backings_state = stageR->outBackings ? 1 : 2;
            return mid;
        }
        if (stageV) {
            MLMultiArray *vout = [stageV runWithInput:stageV->inArr error:&err];
            t_pred_ns += (double)(mp_time_ns() - t0);
            if (!vout) {
                [lastErr release];
                lastErr = [err retain];
                return nil;
            }
            backings_state = stageV->outBackings ? 1 : 2;
            return vout;
        }
        return nil;
    }
}

- (void)readOutputArray:(MLMultiArray *)arr toRGB48:(struct mp_image *)out
{
    @autoreleasepool {
        int64_t t0 = mp_time_ns();
        [self readOutput:arr toRGB48:out];
        t_read_ns += (double)(mp_time_ns() - t0);
        prof_frames++;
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
        return MP_TIME_NS_TO_MS(mp_time_ns() - t0);
    }
}

// Start background fastPrediction specialization. Called only after both engine slots are
// loaded and warmed, so their regular-model startup is not blocked by the Core ML compiler.
- (void)startFastLoads
{
    if (stageR && stageR->modelPath)
        [stageR startFastModelLoad:stageR->modelPath];
    if (stageV && stageV->modelPath)
        [stageV startFastModelLoad:stageV->modelPath];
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

#define GK_NUM_SLOTS 2
#define GK_OUTQ_MAX 4
#define GK_JOBQ_MAX 2

struct gk_queue_entry {
    struct mp_image *in;   // RGB48LE frame (owned reference)
    uint8_t *luma;         // w*h 8-bit luma (owned, talloc)
};

enum gk_out_kind {
    GK_OUT_UPSCALE = 0,
    GK_OUT_REUSE = 1,
    GK_OUT_PASSTHROUGH = 2,
};

struct gk_out_entry {
    struct mp_image *in;   // retained source frame (metadata; passthrough on failure)
    int kind;
    int slot;              // upscale: engine slot
    int64_t seq;           // upscale: sequence number
    int64_t anchor_seq;    // reuse: sequence of the anchor output it copies
    double d_an, f_an;
    const char *why;
    int run;               // reuse run length (for verbose)
    int64_t start_ns;      // decision/fill start (for latency stats)
};

struct gk_slot {
    void *engine;          // GKEngine * (owned by slot)
    bool busy;             // job submitted or result pending read
    bool done;
    bool failed;
    void *out;             // MLMultiArray * result (owned by engine stage)
    int64_t seq;
};

struct gk_priv {
    struct mp_filter *f;
    struct gk_opts *opts;
    struct mp_autoconvert *conv;
    int rgb_fmt;
    char *models_dir;

    struct gk_slot slots[GK_NUM_SLOTS];
    int engine_mode;
    int engine_w, engine_h;
    int state;             // 0 unknown, 1 active, 2 passthrough
    int out_scale;

    struct gk_queue_entry q[3];
    int qlen;
    struct gk_out_entry outq[GK_OUTQ_MAX];
    int outq_len;

    struct mp_image *anchor_in;
    uint8_t *anchor_luma;
    struct mp_image *anchor_out;
    int64_t anchor_seq;
    int64_t anchor_out_seq;
    int64_t next_seq;
    int reuse_run;

    int64_t frames, reused, upscaled;
    double warm_ms;
    double inf_ms_sum;
    int64_t inf_count;
    double t_luma_ns, t_diff_ns, t_alloc_ns;
    int64_t dump_count;
    int64_t t_first_out_ns, t_last_out_ns;

    bool conv_eof;
    bool eof_sent;

    pthread_t worker;
    pthread_mutex_t lock;
    pthread_cond_t cond;
    bool worker_started;
    bool worker_quit;
    int jobq[GK_JOBQ_MAX];
    int jobq_head;
    int jobq_len;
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

/* ------------------------------ worker thread ---------------------------- */

static void *gk_worker_main(void *arg)
{
    struct gk_priv *p = arg;
    for (;;) {
        pthread_mutex_lock(&p->lock);
        while (p->jobq_len == 0 && !p->worker_quit)
            pthread_cond_wait(&p->cond, &p->lock);
        if (p->jobq_len == 0 && p->worker_quit) {
            pthread_mutex_unlock(&p->lock);
            break;
        }
        int slot = p->jobq[p->jobq_head];
        p->jobq_head = (p->jobq_head + 1) % GK_JOBQ_MAX;
        p->jobq_len--;
        GKEngine *eng = (GKEngine *)p->slots[slot].engine;
        pthread_mutex_unlock(&p->lock);

        MLMultiArray *arr = nil;
        @autoreleasepool {
            arr = [eng predict];
        }

        pthread_mutex_lock(&p->lock);
        p->slots[slot].out = (void *)arr;
        p->slots[slot].done = true;
        p->slots[slot].failed = (arr == nil);
        bool quit = p->worker_quit;
        pthread_cond_broadcast(&p->cond);
        pthread_mutex_unlock(&p->lock);
        if (!quit)
            mp_filter_wakeup(p->f);
    }
    return NULL;
}

static void gk_worker_start(struct gk_priv *p)
{
    pthread_mutex_init(&p->lock, NULL);
    pthread_cond_init(&p->cond, NULL);
    p->worker_quit = false;
    if (pthread_create(&p->worker, NULL, gk_worker_main, p) == 0) {
        p->worker_started = true;
    } else {
        MP_ERR(p->f, "grainkyu: failed to start prediction worker thread; using passthrough\n");
        p->state = 2;
    }
}

static void gk_worker_stop(struct gk_priv *p)
{
    if (!p->worker_started)
        return;
    pthread_mutex_lock(&p->lock);
    p->worker_quit = true;
    pthread_cond_broadcast(&p->cond);
    pthread_mutex_unlock(&p->lock);
    pthread_join(p->worker, NULL);
    p->worker_started = false;
}

/* Wait until all queued/running prediction jobs have finished (results may still be unread). */
static void gk_wait_jobs(struct gk_priv *p)
{
    if (!p->worker_started)
        return;
    pthread_mutex_lock(&p->lock);
    for (;;) {
        bool any = false;
        for (int i = 0; i < GK_NUM_SLOTS; i++) {
            if (p->slots[i].busy && !p->slots[i].done)
                any = true;
        }
        if (!any)
            break;
        pthread_cond_wait(&p->cond, &p->lock);
    }
    pthread_mutex_unlock(&p->lock);
}

static void gk_release_engines(struct gk_priv *p)
{
    for (int i = 0; i < GK_NUM_SLOTS; i++) {
        if (p->slots[i].engine) {
            [(GKEngine *)p->slots[i].engine release];
            p->slots[i].engine = NULL;
        }
        p->slots[i].busy = false;
        p->slots[i].done = false;
        p->slots[i].failed = false;
        p->slots[i].out = NULL;
    }
}

static void gk_clear_outq(struct gk_priv *p)
{
    for (int i = 0; i < p->outq_len; i++) {
        mp_image_unrefp(&p->outq[i].in);
        p->outq[i] = (struct gk_out_entry){0};
    }
    p->outq_len = 0;
}

static void gk_clear_q(struct gk_priv *p)
{
    for (int i = 0; i < 3; i++) {
        mp_image_unrefp(&p->q[i].in);
        TA_FREEP(&p->q[i].luma);
    }
    p->qlen = 0;
}

static void gk_clear_anchor(struct gk_priv *p)
{
    mp_image_unrefp(&p->anchor_in);
    TA_FREEP(&p->anchor_luma);
    mp_image_unrefp(&p->anchor_out);
    p->reuse_run = 0;
    p->anchor_out_seq = 0;
}

static void gk_discard_pipeline(struct gk_priv *p)
{
    gk_wait_jobs(p);
    pthread_mutex_lock(&p->lock);
    for (int i = 0; i < GK_NUM_SLOTS; i++) {
        p->slots[i].busy = false;
        p->slots[i].done = false;
        p->slots[i].failed = false;
        p->slots[i].out = NULL;
    }
    pthread_mutex_unlock(&p->lock);
    gk_clear_outq(p);
    gk_clear_q(p);
    gk_clear_anchor(p);
    p->anchor_seq = 0;
    p->anchor_out_seq = 0;
    p->next_seq = 0;
}

static void gk_engine_destroy(struct gk_priv *p)
{
    gk_wait_jobs(p);
    gk_release_engines(p);
    p->state = 0;
    p->engine_w = p->engine_h = 0;
    p->out_scale = 0;
}

/* Prediction failed: stop using the engine and pass queued/current inputs through unchanged. */
static void gk_abort_to_passthrough(struct gk_priv *p)
{
    gk_wait_jobs(p);
    gk_release_engines(p);
    gk_clear_anchor(p);
    p->reuse_run = 0;
    p->anchor_seq = 0;
    p->anchor_out_seq = 0;
    p->state = 2;
}

// Returns 0 if the frame can be processed (active), 1 if it must be passed through.
static int gk_ensure_state(struct mp_filter *f, struct mp_image *img)
{
    struct gk_priv *p = f->priv;
    int w = img->w, h = img->h;

    if (p->state != 0 && p->engine_w == w && p->engine_h == h)
        return p->state == 2 ? 1 : 0;

    if (p->worker_started)
        gk_discard_pipeline(p);
    gk_engine_destroy(p);
    p->engine_w = w;
    p->engine_h = h;
    p->warm_ms = 0.0;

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
    char rpath[PATH_MAX], vpath[PATH_MAX];
    snprintf(rpath, sizeof(rpath), "%s/grainkyu_restore_v1_%dx%d.mlmodelc", p->models_dir, w, h);
    snprintf(vpath, sizeof(vpath), "%s/grainkyu_v1_%dx%d.mlmodelc", p->models_dir, w, h);
    bool have_r = access(rpath, F_OK) == 0;
    bool have_v = access(vpath, F_OK) == 0;
    bool need_r = (mode == GK_MODE_RESTORE || mode == GK_MODE_BOTH);
    bool need_v = (mode == GK_MODE_UPSCALE || mode == GK_MODE_BOTH);
    if ((need_r && !have_r) || (need_v && !have_v)) {
        MP_WARN(f, "grainkyu: models for %dx%d (mode=%s) not found in %s (restore=%s, v1=%s); "
                   "passing frames through unchanged\n",
                w, h, gk_mode_name(mode), p->models_dir,
                have_r ? "yes" : "no", have_v ? "yes" : "no");
        p->state = 2;
        return 1;
    }

    int expect_w = (mode == GK_MODE_RESTORE) ? w : 2 * w;
    int expect_h = (mode == GK_MODE_RESTORE) ? h : 2 * h;
    for (int s = 0; s < GK_NUM_SLOTS; s++) {
        GKEngine *eng = [[GKEngine alloc] init];
        NSString *errmsg = nil;
        if (![eng loadDir:[NSString stringWithUTF8String:p->models_dir] mode:mode
                    width:w height:h error:&errmsg]) {
            MP_ERR(f, "grainkyu: failed to load models for %dx%d (slot %d): %s\n", w, h, s,
                   errmsg ? [errmsg UTF8String] : "unknown error");
            [eng release];
            for (int j = 0; j < s; j++) {
                [(GKEngine *)p->slots[j].engine release];
                p->slots[j].engine = NULL;
            }
            p->state = 2;
            p->engine_w = w;
            p->engine_h = h;
            return 1;
        }
        if (eng->outW != expect_w || eng->outH != expect_h) {
            MP_ERR(f, "grainkyu: model shape %dx%d->%dx%d != expected %dx%d (slot %d)\n",
                   eng->inW, eng->inH, eng->outW, eng->outH, expect_w, expect_h, s);
            [eng release];
            for (int j = 0; j < s; j++) {
                [(GKEngine *)p->slots[j].engine release];
                p->slots[j].engine = NULL;
            }
            p->state = 2;
            p->engine_w = w;
            p->engine_h = h;
            return 1;
        }
        double wm = [eng warmup];
        if (wm < 0) {
            MP_ERR(f, "grainkyu: warmup inference failed for %dx%d (slot %d); passing frames through\n",
                   w, h, s);
            [eng release];
            for (int j = 0; j < s; j++) {
                [(GKEngine *)p->slots[j].engine release];
                p->slots[j].engine = NULL;
            }
            p->state = 2;
            p->engine_w = w;
            p->engine_h = h;
            return 1;
        }
        p->slots[s].engine = eng;      // retained by alloc
        p->slots[s].busy = false;
        p->slots[s].done = false;
        p->slots[s].out = NULL;
        p->warm_ms += wm;
    }
    for (int s = 0; s < GK_NUM_SLOTS; s++)
        [(GKEngine *)p->slots[s].engine startFastLoads];
    p->out_scale = ((GKEngine *)p->slots[0].engine)->scale;
    p->state = 1;
    MP_INFO(f, "grainkyu: loaded models for %dx%d -> %dx%d (mode=%s, %s%s, ANE, slots=%d), warm=%.1f ms\n",
            w, h, expect_w, expect_h, gk_mode_name(mode),
            need_r ? "restore" : "", mode == GK_MODE_BOTH ? "+v1" : (need_v ? "v1" : ""),
            GK_NUM_SLOTS, p->warm_ms);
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
        double fill_ns = 0, pred_ns = 0, read_ns = 0;
        int64_t pframes = 0;
        int bstate = 0;
        for (int i = 0; i < GK_NUM_SLOTS; i++) {
            GKEngine *eng = (GKEngine *)p->slots[i].engine;
            if (!eng)
                continue;
            fill_ns += eng->t_fill_ns;
            pred_ns += eng->t_pred_ns;
            read_ns += eng->t_read_ns;
            pframes += eng->prof_frames;
            if (eng->backings_state)
                bstate = eng->backings_state;
        }
        double inf = p->inf_count ? (double)p->inf_count : 1.0;
        double pfr = pframes ? (double)pframes : 1.0;
        double nfr = p->frames > 0 ? (double)p->frames : 1.0;
        double alloc_a = p->t_alloc_ns / 1e6 / inf;
        double luma_a = p->t_luma_ns / 1e6 / nfr;
        double diff_a = p->t_diff_ns / 1e6 / nfr;
        double fill_a = fill_ns / 1e6 / pfr;
        double pred_a = pred_ns / 1e6 / pfr;
        double read_a = read_ns / 1e6 / pfr;
        MP_INFO(f, "grainkyu: prof frames=%lld inf=%lld avg_ms total=%.2f alloc=%.2f fill=%.2f "
                   "pred=%.2f read=%.2f luma=%.2f diff=%.2f backings=%s\n",
                (long long)p->frames, (long long)p->inf_count, avg, alloc_a, fill_a, pred_a,
                read_a, luma_a, diff_a,
                bstate == 1 ? "accepted" : (bstate == 2 ? "fallback" : "unknown"));
        if (p->t_first_out_ns && p->t_last_out_ns > p->t_first_out_ns && p->frames > 1) {
            double wall_ms = (double)(p->t_last_out_ns - p->t_first_out_ns) / 1e6;
            double fps = 1000.0 * (double)(p->frames - 1) / wall_ms;
            MP_INFO(f, "grainkyu: pipe frames=%lld interval_wall_ms=%.2f fps=%.2f\n",
                    (long long)p->frames, wall_ms, fps);
        }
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

/* ------------------------------------------------------------------------- */
/* Pipeline scheduler                                                         */
/* ------------------------------------------------------------------------- */

struct gk_dec {
    bool reuse;
    double d_an;
    double f_an;
    const char *why;
};

// Pure decision function (same AnimeJaNai Rule V2 / same-buffer logic as the serial filter).
// Does not modify anchor/reuse_run; updates only t_diff_ns.
static struct gk_dec gk_decide_reuse(struct mp_filter *f, struct mp_image *in,
                                     struct gk_queue_entry *q, int qlen)
{
    struct gk_priv *p = f->priv;
    struct gk_dec d = {.reuse = false, .d_an = 0.0, .f_an = 0.0, .why = "reuse-off"};
    if (!p->opts->reuse)
        return d;

    bool has_l1 = qlen >= 2, has_l2 = qlen >= 3;
    if (!p->anchor_in || !p->anchor_luma || p->reuse_run >= p->opts->reuse_max_run) {
        d.why = "max-run-or-anchor";
        return d;
    }
    if (p->anchor_in->planes[0] == in->planes[0] &&
        p->anchor_in->imgfmt == in->imgfmt && p->anchor_in->w == in->w &&
        p->anchor_in->h == in->h &&
        mp_image_params_equal(&p->anchor_in->params, &in->params) &&
        in->pts != MP_NOPTS_VALUE && p->anchor_in->pts != MP_NOPTS_VALUE &&
        in->pts > p->anchor_in->pts && in->pts - p->anchor_in->pts < 0.1) {
        d.reuse = true;
        d.why = "same-buffer";
        return d;
    }
    if (has_l1 && has_l2 && q[0].luma && p->anchor_luma) {
        int64_t td = mp_time_ns();
        gk_diff_metrics(p->anchor_luma, q[0].luma, in->w, in->h, &d.d_an, &d.f_an);
        p->t_diff_ns += (double)(mp_time_ns() - td);
        if (d.d_an <= p->opts->reuse_threshold && d.f_an <= p->opts->reuse_fade) {
            bool ok = true;
            d.why = "v2";
            for (int k = 1; k <= 2 && ok; k++) {
                struct gk_queue_entry *x = &q[k];
                double d_ax, f_ax, d_nx, f_nx;
                { int64_t td2 = mp_time_ns();
                  gk_diff_metrics(p->anchor_luma, x->luma, in->w, in->h, &d_ax, &f_ax);
                  p->t_diff_ns += (double)(mp_time_ns() - td2); }
                { int64_t td2 = mp_time_ns();
                  gk_diff_metrics(q[0].luma, x->luma, in->w, in->h, &d_nx, &f_nx);
                  p->t_diff_ns += (double)(mp_time_ns() - td2); }
                if (d_ax > p->opts->reuse_threshold &&
                    d_nx <= p->opts->reuse_threshold) {
                    ok = false;
                    d.why = "change-starts";
                    break;
                }
                double thr = 1.5 * fmax(fmax(d.d_an, d_nx), 0.5);
                if (d_ax > thr) {
                    ok = false;
                    d.why = "drift";
                    break;
                }
            }
            d.reuse = ok;
        } else {
            d.why = "diff";
        }
    } else {
        d.why = (has_l1 && has_l2) ? "no-anchor" : "eof-lookahead";
    }
    return d;
}

static void gk_pop_out(struct mp_filter *f)
{
    struct gk_priv *p = f->priv;
    mp_image_unrefp(&p->outq[0].in);
    for (int i = 0; i + 1 < p->outq_len; i++)
        p->outq[i] = p->outq[i + 1];
    p->outq[p->outq_len - 1] = (struct gk_out_entry){0};
    p->outq_len--;
    int64_t now = mp_time_ns();
    if (!p->t_first_out_ns)
        p->t_first_out_ns = now;
    p->t_last_out_ns = now;
    p->frames++;
    if (!p->opts->verbose && p->frames % 240 == 0)
        gk_log_stats(f, false);
}

// Emit as many ready output frames as the output pin accepts, preserving frame order.
static bool gk_emit_ready(struct mp_filter *f)
{
    struct gk_priv *p = f->priv;
    bool did = false;

    while (p->outq_len > 0 && mp_pin_in_needs_data(f->ppins[1])) {
        struct gk_out_entry *e = &p->outq[0];

        // Engine aborted/missing while entries were pending: fall back to passthrough.
        if (p->state != 1 && e->kind != GK_OUT_PASSTHROUGH) {
            struct mp_image *out = e->in;
            e->in = NULL;
            gk_dump_output(f, out);
            mp_pin_in_write(f->ppins[1], MAKE_FRAME(MP_FRAME_VIDEO, out));
            gk_pop_out(f);
            did = true;
            continue;
        }

        if (e->kind == GK_OUT_PASSTHROUGH) {
            struct mp_image *out = e->in;
            e->in = NULL;
            gk_dump_output(f, out);
            mp_pin_in_write(f->ppins[1], MAKE_FRAME(MP_FRAME_VIDEO, out));
            gk_pop_out(f);
            did = true;
            continue;
        }

        if (e->kind == GK_OUT_REUSE) {
            // The anchor output may still be in flight; in-order emission guarantees that
            // when anchor_out_seq matches, anchor_out is the right image.
            if (!p->anchor_out || p->anchor_out_seq != e->anchor_seq)
                break;
            struct mp_image *out = mp_image_new_ref(p->anchor_out);
            if (!out) {
                MP_ERR(f, "grainkyu: reuse output allocation failed; disabling reuse for this frame\n");
                break;
            }
            out->pts = e->in->pts;
            out->pkt_duration = e->in->pkt_duration;
            if (p->opts->verbose)
                MP_INFO(f, "grainkyu: reuse  pts=%.3f D=%.3f fade=%.3f (%s) run=%d\n",
                        e->in->pts, e->d_an, e->f_an, e->why, e->run);
            gk_dump_output(f, out);
            mp_pin_in_write(f->ppins[1], MAKE_FRAME(MP_FRAME_VIDEO, out));
            p->reused++;
            gk_pop_out(f);
            did = true;
            continue;
        }

        // Upscale job: wait until the worker has produced the output multi-array.
        int slot = e->slot;
        bool done, failed;
        void *outarr;
        pthread_mutex_lock(&p->lock);
        done = p->slots[slot].done;
        failed = p->slots[slot].failed;
        outarr = p->slots[slot].out;
        pthread_mutex_unlock(&p->lock);
        if (!done)
            break;
        if (failed || !outarr) {
            const char *msg = "prediction failed";
            GKEngine *eng = (GKEngine *)p->slots[slot].engine;
            if (eng && eng->lastErr)
                msg = [eng->lastErr UTF8String];
            MP_ERR(f, "grainkyu: async inference failed: %s; falling back to passthrough\n", msg);
            gk_abort_to_passthrough(p);
            did = true;
            continue;
        }

        GKEngine *eng = (GKEngine *)p->slots[slot].engine;
        int64_t ta = mp_time_ns();
        struct mp_image *out = gk_make_out_frame(f, e->in, eng->outW, eng->outH);
        p->t_alloc_ns += (double)(mp_time_ns() - ta);
        if (!out) {
            MP_ERR(f, "grainkyu: output frame allocation failed; falling back to passthrough\n");
            gk_abort_to_passthrough(p);
            did = true;
            continue;
        }
        [eng readOutputArray:(MLMultiArray *)outarr toRGB48:out];
        pthread_mutex_lock(&p->lock);
        p->slots[slot].busy = false;
        p->slots[slot].done = false;
        p->slots[slot].failed = false;
        p->slots[slot].out = NULL;
        pthread_mutex_unlock(&p->lock);

        mp_image_setrefp(&p->anchor_out, out);
        p->anchor_out_seq = e->seq;
        p->inf_ms_sum += MP_TIME_NS_TO_MS(mp_time_ns() - e->start_ns);
        p->inf_count++;
        p->upscaled++;
        if (p->opts->verbose)
            MP_INFO(f, "grainkyu: upscale pts=%.3f D=%.3f fade=%.3f (%s) infer=%.2f ms\n",
                    e->in->pts, e->d_an, e->f_an, e->why,
                    MP_TIME_NS_TO_MS(mp_time_ns() - e->start_ns));
        gk_dump_output(f, out);
        mp_pin_in_write(f->ppins[1], MAKE_FRAME(MP_FRAME_VIDEO, out));
        gk_pop_out(f);
        did = true;
    }
    return did;
}

// Take the next decision from the look-ahead queue and either fill+submit an upscale job,
// append a reuse entry, or pass a frame through. Returns true if an entry was appended.
static bool gk_decide_next(struct mp_filter *f)
{
    struct gk_priv *p = f->priv;
    if (p->outq_len >= GK_OUTQ_MAX)
        return false;

    if (p->state != 1) {
        if (p->qlen < 1)
            return false;
        struct gk_out_entry *e = &p->outq[p->outq_len];
        *e = (struct gk_out_entry){0};
        e->kind = GK_OUT_PASSTHROUGH;
        e->in = p->q[0].in;
        p->q[0].in = NULL;
        TA_FREEP(&p->q[0].luma);
        p->q[0] = p->q[1];
        p->q[1] = p->q[2];
        p->q[2] = (struct gk_queue_entry){0};
        p->qlen--;
        p->outq_len++;
        return true;
    }

    int reuse_need = p->opts->reuse ? 3 : 1;
    bool ready = (p->qlen >= reuse_need) || (p->conv_eof && p->qlen > 0);
    if (!ready)
        return false;

    int free_slot = -1;
    for (int i = 0; i < GK_NUM_SLOTS; i++) {
        if (!p->slots[i].busy) {
            free_slot = i;
            break;
        }
    }
    if (free_slot < 0)
        return false;

    struct mp_image *in = p->q[0].in;
    struct gk_dec dec = gk_decide_reuse(f, in, p->q, p->qlen);
    struct gk_out_entry *e = &p->outq[p->outq_len];
    *e = (struct gk_out_entry){0};
    e->in = in;
    e->d_an = dec.d_an;
    e->f_an = dec.f_an;
    e->why = dec.why;

    if (dec.reuse) {
        e->kind = GK_OUT_REUSE;
        e->anchor_seq = p->anchor_seq;
        p->reuse_run++;
        e->run = p->reuse_run;
        TA_FREEP(&p->q[0].luma);
        p->q[0].in = NULL;
    } else {
        int slot = free_slot;
        GKEngine *eng = (GKEngine *)p->slots[slot].engine;
        e->kind = GK_OUT_UPSCALE;
        e->slot = slot;
        e->seq = ++p->next_seq;
        e->start_ns = mp_time_ns();
        [eng fillInputFromRGB48:in];

        mp_image_setrefp(&p->anchor_in, in);
        TA_FREEP(&p->anchor_luma);
        p->anchor_luma = p->q[0].luma;
        p->q[0].luma = NULL;
        p->anchor_seq = e->seq;
        p->reuse_run = 0;
        p->q[0].in = NULL;

        pthread_mutex_lock(&p->lock);
        p->slots[slot].busy = true;
        p->slots[slot].done = false;
        p->slots[slot].failed = false;
        p->slots[slot].out = NULL;
        p->slots[slot].seq = e->seq;
        p->jobq[(p->jobq_head + p->jobq_len) % GK_JOBQ_MAX] = slot;
        p->jobq_len++;
        pthread_cond_signal(&p->cond);
        pthread_mutex_unlock(&p->lock);
    }

    p->q[0] = p->q[1];
    p->q[1] = p->q[2];
    p->q[2] = (struct gk_queue_entry){0};
    p->qlen--;
    p->outq_len++;
    return true;
}

static void gk_process(struct mp_filter *f)
{
    struct gk_priv *p = f->priv;
    struct mp_filter *conv = p->conv->f;

    for (;;) {
        bool progress = false;

        // (1) feed raw input frames into the RGB48LE autoconvert filter
        if (mp_pin_can_transfer_data(conv->pins[0], f->ppins[0])) {
            struct mp_frame fr = mp_pin_out_read(f->ppins[0]);
            mp_pin_in_write(conv->pins[0], fr);
            progress = true;
        }

        // (2) pull converted frames into the look-ahead queue (bounded at 3)
        while (!p->conv_eof && p->qlen < 3 && mp_pin_out_has_data(conv->pins[1])) {
            struct mp_frame fr = mp_pin_out_read(conv->pins[1]);
            if (fr.type == MP_FRAME_EOF) {
                p->conv_eof = true;
                progress = true;
                break;
            }
            if (fr.type == MP_FRAME_VIDEO) {
                struct mp_image *img = fr.data;
                gk_ensure_state(f, img);
                struct gk_queue_entry *q = &p->q[p->qlen++];
                q->in = img;
                if (p->state == 1 && p->opts->reuse) {
                    int64_t tl = mp_time_ns();
                    q->luma = gk_luma_from_rgb48(img);
                    p->t_luma_ns += (double)(mp_time_ns() - tl);
                } else {
                    q->luma = NULL;
                }
            } else {
                mp_pin_in_write(f->ppins[1], fr);
            }
            progress = true;
        }

        // (3) emit ready outputs, then make one more decision (fill+submit / reuse), repeat
        if (gk_emit_ready(f))
            progress = true;
        if (gk_decide_next(f))
            progress = true;
        if (gk_emit_ready(f))
            progress = true;

        // (4) flush EOF only after every queued/reused/upscaled frame has been emitted
        if (p->conv_eof && p->qlen == 0 && p->outq_len == 0 && !p->eof_sent) {
            if (mp_pin_in_needs_data(f->ppins[1])) {
                mp_pin_in_write(f->ppins[1], MP_EOF_FRAME);
                p->eof_sent = true;
                gk_log_stats(f, true);
                progress = true;
            }
        }

        if (!progress)
            break;
    }

    // request more data
    if (!p->conv_eof && p->qlen < 3)
        mp_pin_out_request_data(conv->pins[1]);
    mp_pin_out_request_data(f->ppins[0]);
}

static void gk_reset(struct mp_filter *f)
{
    struct gk_priv *p = f->priv;
    gk_discard_pipeline(p);
    p->conv_eof = false;
    p->eof_sent = false;
}

static void gk_destroy(struct mp_filter *f)
{
    struct gk_priv *p = f->priv;
    gk_worker_stop(p);
    gk_clear_outq(p);
    gk_clear_q(p);
    gk_clear_anchor(p);
    gk_release_engines(p);
    pthread_mutex_destroy(&p->lock);
    pthread_cond_destroy(&p->cond);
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
    p->f = f;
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
    gk_worker_start(p);

    MP_INFO(f, "grainkyu: mode=%s reuse=%s threshold=%.2f fade=%.2f max-run=%d "
               "models-dir=%s async-pipeline=yes slots=%d\n",
            gk_mode_name(p->opts->mode), p->opts->reuse ? "yes" : "no",
            p->opts->reuse_threshold, p->opts->reuse_fade, p->opts->reuse_max_run,
            (p->opts->models_dir && p->opts->models_dir[0]) ? p->opts->models_dir
                                                           : "(env LMPV_COREML_DIR)",
            GK_NUM_SLOTS);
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
