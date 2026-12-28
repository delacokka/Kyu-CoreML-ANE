// bench.swift — Core ML latency + compute-plan-cost harness for Grainkyu optimization.
//
// Usage:
//   kyu-bench <model.mlmodelc|mlpackage> [input_fp16_nchw.bin] [--save-output out.bin]
//         [--units cpuAndNeuralEngine|all|cpuAndGPU|cpuOnly]
//         [--warmup 6] [--iters 20] [--plan] [--json out.json]
//         [--input-backing regular|pixelbuffer]
//         [--output-backing none|regular|pixelbuffer|pagealigned]
//         [--fast-prediction] [--reshape-infrequent] [--gpu-lowprec]
//
// Measures pure MLModel.prediction latency with preallocated buffers. For batch models
// (input shape [N,3,H,W]) it reports both per-prediction and per-frame latency.

import CoreML
import CoreVideo
import Darwin
import Foundation
import QuartzCore

func unitsName(_ u: MLComputeUnits) -> String {
    switch u {
    case .cpuOnly: return "cpuOnly"
    case .cpuAndGPU: return "cpuAndGPU"
    case .all: return "all"
    case .cpuAndNeuralEngine: return "cpuAndNeuralEngine"
    @unknown default: return "unknown"
    }
}

func parseUnits(_ s: String) -> MLComputeUnits? {
    switch s {
    case "cpuOnly", "cpu_only": return .cpuOnly
    case "cpuAndGPU", "cpu_and_gpu": return .cpuAndGPU
    case "all": return .all
    case "cpuAndNeuralEngine", "cpu_and_ne", "cpuAndNE": return .cpuAndNeuralEngine
    default: return nil
    }
}

func dtypeName(_ d: MLMultiArrayDataType) -> String {
    switch d {
    case .float16: return "float16"
    case .float32: return "float32"
    case .double: return "float64"
    case .int32: return "int32"
    default: return "other(\(d.rawValue))"
    }
}

func deviceName(_ v: MLComputeDevice) -> String {
    switch v {
    case .cpu: return "CPU"
    case .gpu: return "GPU"
    case .neuralEngine: return "ANE"
    @unknown default: return "other"
    }
}

func usageString(_ usage: MLComputePlan.DeviceUsage?) -> (String, String) {
    let supported = usage?.supported.map(deviceName).joined(separator: "+") ?? "?"
    let preferred = usage.map { deviceName($0.preferred) } ?? "?"
    return (supported, preferred)
}

func contiguousStrides(_ shape: [Int]) -> [Int] {
    var s = [Int](repeating: 1, count: shape.count)
    if shape.count > 1 {
        for i in stride(from: shape.count - 2, through: 0, by: -1) {
            s[i] = s[i + 1] * shape[i + 1]
        }
    }
    return s
}

func makePixelBufferBackedArray(shape: [Int], dataType: MLMultiArrayDataType) throws -> (MLMultiArray, CVPixelBuffer) {
    guard dataType == .float16 else { throw NSError(domain: "bench", code: 1, userInfo: [NSLocalizedDescriptionKey: "only float16 pixelbuffer backing supported"]) }
    let width = shape.last ?? 1
    let height = shape.dropLast().reduce(1, *)
    var pb: CVPixelBuffer?
    let attrs: [CFString: Any] = [
        kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
        kCVPixelBufferMetalCompatibilityKey: true,
    ]
    let st = CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_OneComponent16Half, attrs as CFDictionary, &pb)
    guard st == kCVReturnSuccess, let pixelBuffer = pb else {
        throw NSError(domain: "bench", code: 2, userInfo: [NSLocalizedDescriptionKey: "CVPixelBufferCreate failed: \(st)"])
    }
    let arr = MLMultiArray(pixelBuffer: pixelBuffer, shape: shape.map { NSNumber(value: $0) })
    return (arr, pixelBuffer)
}

func makePageAlignedArray(shape: [Int]) throws -> MLMultiArray {
    let count = shape.reduce(1, *)
    let bytes = count * 2
    let page = Int(vm_page_size)
    let allocSize = ((bytes + page - 1) / page) * page
    var raw: UnsafeMutableRawPointer?
    let rc = posix_memalign(&raw, page, allocSize)
    guard rc == 0, let ptr = raw else {
        throw NSError(domain: "bench", code: 3, userInfo: [NSLocalizedDescriptionKey: "posix_memalign failed: \(rc)"])
    }
    let strides = contiguousStrides(shape)
    let arr = try MLMultiArray(dataPointer: ptr, shape: shape.map { NSNumber(value: $0) }, dataType: .float16,
                               strides: strides.map { NSNumber(value: $0) }, deallocator: { p in free(p) })
    return arr
}

func makeInputArray(shape: [Int], backing: String) throws -> MLMultiArray {
    switch backing {
    case "regular":
        return try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
    case "pixelbuffer":
        return try makePixelBufferBackedArray(shape: shape, dataType: .float16).0
    default:
        throw NSError(domain: "bench", code: 4, userInfo: [NSLocalizedDescriptionKey: "unknown input backing \(backing)"])
    }
}

func makeOutputArray(shape: [Int], backing: String) throws -> MLMultiArray {
    switch backing {
    case "regular":
        return try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
    case "pixelbuffer":
        return try makePixelBufferBackedArray(shape: shape, dataType: .float16).0
    case "pagealigned":
        return try makePageAlignedArray(shape: shape)
    default:
        throw NSError(domain: "bench", code: 5, userInfo: [NSLocalizedDescriptionKey: "unknown output backing \(backing)"])
    }
}

func fillInput(_ arr: MLMultiArray, shape: [Int], frames: [Float16], frameCount: Int) {
    // shape = [N, C, H, W]; frames is one frame (C*H*W) or N frames contiguous.
    let N = shape[0], C = shape[1], H = shape[2], W = shape[3]
    let frameLen = C * H * W
    arr.withUnsafeMutableBytes { ptr, strides in
        guard let base = ptr.baseAddress?.assumingMemoryBound(to: Float16.self) else { return }
        if frames.count == N * frameLen {
            for n in 0..<N {
                for c in 0..<C {
                    let dstBase = n * strides[0] + c * strides[1]
                    let srcBase = (n * C + c) * H * W
                    for y in 0..<H {
                        let dstRow = dstBase + y * strides[2]
                        let srcRow = srcBase + y * W
                        for x in 0..<W { base[dstRow + x] = frames[srcRow + x] }
                    }
                }
            }
        } else if frames.count == frameLen {
            for n in 0..<N {
                for c in 0..<C {
                    let dstBase = n * strides[0] + c * strides[1]
                    let srcBase = c * H * W
                    for y in 0..<H {
                        let dstRow = dstBase + y * strides[2]
                        let srcRow = srcBase + y * W
                        for x in 0..<W { base[dstRow + x] = frames[srcRow + x] }
                    }
                }
            }
        } else {
            for n in 0..<N {
                for c in 0..<C {
                    let dstBase = n * strides[0] + c * strides[1]
                    for y in 0..<H {
                        let dstRow = dstBase + y * strides[2]
                        for x in 0..<W {
                            let v = ((n * 97 + c * 37 + y * 11 + x * 7) % 256)
                            base[dstRow + x] = Float16(Double(v) / 255.0)
                        }
                    }
                }
            }
        }
    }
}

func writeOutput(_ arr: MLMultiArray, shape: [Int], to path: String) throws {
    let N = shape[0], C = shape[1], H = shape[2], W = shape[3]
    let count = N * C * H * W
    var out = [Float16](repeating: 0, count: count)
    arr.withUnsafeBytes { raw in
        guard let base = raw.baseAddress?.assumingMemoryBound(to: Float16.self) else { return }
        let strides = arr.strides.map { $0.intValue }
        for n in 0..<N {
            for c in 0..<C {
                let srcBase = n * strides[0] + c * strides[1]
                let dstBase = (n * C + c) * H * W
                for y in 0..<H {
                    let srcRow = srcBase + y * strides[2]
                    let dstRow = dstBase + y * W
                    for x in 0..<W { out[dstRow + x] = base[srcRow + x] }
                }
            }
        }
    }
    let data = out.withUnsafeBufferPointer { Data(buffer: $0) }
    try data.write(to: URL(fileURLWithPath: path))
}

func parseKVCValue(_ s: String) -> Any {
    if s == "true" { return true }
    if s == "false" { return false }
    if let n = Int(s) { return n }
    return s
}

@main
struct Bench {
    static func main() async throws {
        var positional: [String] = []
        var units: MLComputeUnits = .cpuAndNeuralEngine
        var warmup = 6
        var iters = 20
        var plan = false
        var jsonPath: String? = nil
        var saveOutput: String? = nil
        var inputBacking = "regular"
        var outputBacking = "none"
        var fastPrediction = false
        var reshapeInfrequent = false
        var gpuLowPrec = false
        var configKVs: [(String, String)] = []
        var optionKVs: [(String, String)] = []
        var doPrepare = false
        let argv = CommandLine.arguments
        var i = 1
        while i < argv.count {
            let a = argv[i]
            func val() -> String? { if i + 1 < argv.count { return argv[i + 1] } else { return nil } }
            switch a {
            case "--units":
                guard let s = val(), let u = parseUnits(s) else { print("ERROR bad units"); exit(2) }
                units = u; i += 2
            case "--warmup":
                guard let s = val(), let n = Int(s) else { print("ERROR bad warmup"); exit(2) }
                warmup = n; i += 2
            case "--iters":
                guard let s = val(), let n = Int(s) else { print("ERROR bad iters"); exit(2) }
                iters = n; i += 2
            case "--plan": plan = true; i += 1
            case "--json":
                guard let s = val() else { print("ERROR bad json"); exit(2) }
                jsonPath = s; i += 2
            case "--save-output":
                guard let s = val() else { print("ERROR bad save-output"); exit(2) }
                saveOutput = s; i += 2
            case "--input-backing":
                guard let s = val() else { print("ERROR bad input-backing"); exit(2) }
                inputBacking = s; i += 2
            case "--output-backing":
                guard let s = val() else { print("ERROR bad output-backing"); exit(2) }
                outputBacking = s; i += 2
            case "--fast-prediction": fastPrediction = true; i += 1
            case "--reshape-infrequent": reshapeInfrequent = true; i += 1
            case "--gpu-lowprec": gpuLowPrec = true; i += 1
            case "--config-kv":
                guard let s = val(), let eq = s.firstIndex(of: "=") else { print("ERROR bad config-kv"); exit(2) }
                configKVs.append((String(s[..<eq]), String(s[s.index(after: eq)...]))); i += 2
            case "--option-kv":
                guard let s = val(), let eq = s.firstIndex(of: "=") else { print("ERROR bad option-kv"); exit(2) }
                optionKVs.append((String(s[..<eq]), String(s[s.index(after: eq)...]))); i += 2
            case "--prepare": doPrepare = true; i += 1
            case "--no-plan": plan = false; i += 1
            default:
                if a.hasPrefix("--") { print("ERROR unknown option \(a)"); exit(2) }
                positional.append(a); i += 1
            }
        }
        guard positional.count >= 1 else {
            print("usage: kyu-bench <model.mlmodelc|mlpackage> [input.bin] [--save-output out.bin] [--units ...] [--warmup N] [--iters N] [--plan] [--json path] [--input-backing ...] [--output-backing ...] [--fast-prediction] [--reshape-infrequent] [--gpu-lowprec]")
            exit(2)
        }
        let url = URL(fileURLWithPath: positional[0])
        let inputPath: String? = positional.count >= 2 ? positional[1] : nil
        var modelURL = url
        if url.pathExtension == "mlpackage" {
            modelURL = try await MLModel.compileModel(at: url)
        }
        var cfg = MLModelConfiguration()
        cfg.computeUnits = units
        if fastPrediction || reshapeInfrequent {
            var hints = MLOptimizationHints()
            if fastPrediction { hints.specializationStrategy = .fastPrediction }
            if reshapeInfrequent { hints.reshapeFrequency = .infrequent }
            cfg.optimizationHints = hints
        }
        if gpuLowPrec { cfg.allowLowPrecisionAccumulationOnGPU = true }
        for (k, v) in configKVs { cfg.setValue(parseKVCValue(v), forKey: k) }

        if plan {
            let pcfg = MLModelConfiguration()
            pcfg.computeUnits = units
            if fastPrediction || reshapeInfrequent {
                var ph = MLOptimizationHints()
                if fastPrediction { ph.specializationStrategy = .fastPrediction }
                if reshapeInfrequent { ph.reshapeFrequency = .infrequent }
                pcfg.optimizationHints = ph
            }
            let cp = try await MLComputePlan.load(contentsOf: modelURL, configuration: pcfg)
            guard case .program(let prog) = cp.modelStructure, let block = prog.functions["main"]?.block else {
                print("PLAN_ERROR,not a program")
                exit(1)
            }
            var total = 0, ane = 0
            var costSum = 0.0
            for op in block.operations where op.operatorName != "const" {
                total += 1
                let (supported, preferred) = usageString(cp.deviceUsage(for: op))
                if preferred == "ANE" { ane += 1 }
                let c = cp.estimatedCost(of: op)?.weight ?? -1.0
                if c >= 0 { costSum += c }
                let outName = op.outputs.first?.name ?? ""
                print(String(format: "PLAN_COST,%@,%@,%@,%@,%.5f", op.operatorName, supported, preferred, outName, c))
            }
            print(String(format: "PLAN_SUMMARY,total=%d,ane_preferred=%d,cost_sum=%.5f", total, ane, costSum))
        }

        let tLoad0 = CACurrentMediaTime()
        let model = try await MLModel.load(contentsOf: modelURL, configuration: cfg)
        let loadMs = (CACurrentMediaTime() - tLoad0) * 1000
        let md = model.modelDescription
        let inputs = md.inputDescriptionsByName
        guard let inName = inputs["rgb"] != nil ? "rgb" : inputs.keys.sorted().first,
              let inDesc = inputs[inName], let inMac = inDesc.multiArrayConstraint else {
            print("ERROR,no MLMultiArray input")
            exit(1)
        }
        let inShape = inMac.shape.map { $0.intValue }
        guard inShape.count == 4 else { print("ERROR,input shape \(inShape) not 4D"); exit(1) }
        let N = inShape[0], C = inShape[1], H = inShape[2], W = inShape[3]
        let outputs = md.outputDescriptionsByName
        guard let outName = outputs["upscaled"] != nil ? "upscaled" : outputs.keys.sorted().first,
              let outDesc = outputs[outName], let outMac = outDesc.multiArrayConstraint else {
            print("ERROR,no MLMultiArray output")
            exit(1)
        }
        let outShape = outMac.shape.map { $0.intValue }

        let inArr = try makeInputArray(shape: inShape, backing: inputBacking)
        var inFrames: [Float16] = []
        if let ip = inputPath, !ip.isEmpty {
            let data = try Data(contentsOf: URL(fileURLWithPath: ip))
            let frameLen = C * H * W
            let got = data.count / 2
            if got != frameLen && got != N * frameLen {
                print("ERROR,input file elements \(got), expected \(frameLen) or \(N * frameLen)")
                exit(1)
            }
            inFrames = data.withUnsafeBytes { raw -> [Float16] in
                let p = raw.bindMemory(to: Float16.self)
                return Array(p)
            }
        }
        fillInput(inArr, shape: inShape, frames: inFrames, frameCount: N)
        let feeds = try MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(multiArray: inArr)])

        let options = MLPredictionOptions()
        for (k, v) in optionKVs { options.setValue(parseKVCValue(v), forKey: k) }
        var outBacking: MLMultiArray? = nil
        if outputBacking != "none" {
            outBacking = try makeOutputArray(shape: outShape, backing: outputBacking)
            options.outputBackings = [outName: outBacking!]
        }

        var prepareMs: Double = 0
        var concurrentSupported: Any? = nil
        if doPrepare && model.responds(to: NSSelectorFromString("prepareWithCompletionHandler:")) {
            let sem = DispatchSemaphore(value: 0)
            let tPrep = CACurrentMediaTime()
            let block: @convention(block) (NSError?) -> Void = { err in
                if let err = err { print("PREPARE_ERROR,\(err)") }
                sem.signal()
            }
            model.perform(NSSelectorFromString("prepareWithCompletionHandler:"), with: unsafeBitCast(block, to: AnyObject.self))
            sem.wait()
            prepareMs = (CACurrentMediaTime() - tPrep) * 1000
            print(String(format: "PREPARE,ms=%.1f,concurrent=%@", prepareMs, String(describing: concurrentSupported)))
        }
        var runs: [Double] = []
        var lastOutput: MLMultiArray? = nil
        var backingUsed = false
        let total = warmup + iters
        for k in 0..<total {
            let (ms, value): (Double, MLMultiArray?) = try autoreleasepool {
                let t0 = CACurrentMediaTime()
                let values = try model.prediction(from: feeds, options: options)
                let elapsed = (CACurrentMediaTime() - t0) * 1000.0
                if k == total - 1 || k == warmup {
                    let fv = values.featureValue(for: outName)
                    return (elapsed, fv?.multiArrayValue)
                }
                return (elapsed, nil)
            }
            if k >= warmup { runs.append(ms) }
            if let v = value {
                lastOutput = v
                if let ob = outBacking, v === ob { backingUsed = true }
            }
        }
        if let lastOutput = lastOutput, let saveOutput = saveOutput {
            try writeOutput(lastOutput, shape: outShape, to: saveOutput)
        }
        let sorted = runs.sorted()
        let n = sorted.count
        func pct(_ p: Double) -> Double {
            guard n > 0 else { return 0 }
            let idx = min(n - 1, max(0, Int((Double(n - 1) * p).rounded())))
            return sorted[idx]
        }
        let median = n % 2 == 1 ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
        let mean = runs.reduce(0, +) / Double(max(1, n))
        let minv = sorted.first ?? 0
        let maxv = sorted.last ?? 0
        let p90 = pct(0.90), p95 = pct(0.95), p99 = pct(0.99)
        let half = n / 2
        let firstHalf = half > 0 ? runs.prefix(half).reduce(0, +) / Double(half) : 0
        let secondHalf = half > 0 ? runs.suffix(half).reduce(0, +) / Double(half) : 0
        let perFrame = median / Double(N)
        let fps = perFrame > 0 ? 1000.0 / perFrame : 0
        let batchFps = median > 0 ? 1000.0 / median : 0
        print(String(format: "TIMING,%@,shape=%@,warmup=%d,iters=%d,median_ms=%.4f,mean_ms=%.4f,min_ms=%.4f,p90_ms=%.4f,p95_ms=%.4f,p99_ms=%.4f,max_ms=%.4f,first_half_ms=%.4f,second_half_ms=%.4f,per_frame_ms=%.4f,batch_fps=%.3f,per_frame_fps=%.3f,load_ms=%.2f,prepare_ms=%.2f,backing_used=%@",
                     unitsName(units), inShape.map(String.init).joined(separator: "x"), warmup, iters, median, mean, minv, p90, p95, p99, maxv, firstHalf, secondHalf, perFrame, batchFps, fps, loadMs, prepareMs, backingUsed ? "yes" : "no"))
        var result: [String: Any] = [
            "model": url.path,
            "model_name": url.deletingPathExtension().lastPathComponent,
            "units": unitsName(units),
            "input_backing": inputBacking,
            "output_backing": outputBacking,
            "fast_prediction": fastPrediction,
            "reshape_infrequent": reshapeInfrequent,
            "gpu_lowprec": gpuLowPrec,
            "warmup": warmup,
            "iters": iters,
            "input_shape": inShape,
            "output_shape": outShape,
            "batch": N,
            "median_ms": median,
            "mean_ms": mean,
            "min_ms": minv,
            "max_ms": maxv,
            "p90_ms": p90,
            "p95_ms": p95,
            "p99_ms": p99,
            "first_half_ms": firstHalf,
            "second_half_ms": secondHalf,
            "per_frame_ms": perFrame,
            "batch_fps": batchFps,
            "per_frame_fps": fps,
            "load_ms": loadMs,
            "prepare_ms": prepareMs,
            "concurrent_supported": String(describing: concurrentSupported),
            "config_kv": Dictionary(uniqueKeysWithValues: configKVs),
            "output_backing_used": backingUsed,
        ]
        if let jp = jsonPath {
            let data = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: URL(fileURLWithPath: jp))
        }
    }
}
