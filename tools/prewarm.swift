// prewarm.swift — measure cold/warm fastPrediction specialization across a model matrix.
// Usage: prewarm <model.mlmodelc> [more...] [--warmup 3] [--iters 3] [--no-fast]
import CoreML
import CoreVideo
import Darwin
import Foundation
import QuartzCore

func makePB(shape: [Int]) throws -> MLMultiArray {
    let width = shape.last ?? 1
    let height = shape.dropLast().reduce(1, *)
    var pb: CVPixelBuffer?
    let attrs: [CFString: Any] = [
        kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
        kCVPixelBufferMetalCompatibilityKey: true,
    ]
    let st = CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_OneComponent16Half, attrs as CFDictionary, &pb)
    guard st == kCVReturnSuccess, let p = pb else { throw NSError(domain: "prewarm", code: 1) }
    return MLMultiArray(pixelBuffer: p, shape: shape.map { NSNumber(value: $0) })
}

@main
struct Prewarm {
    static func main() async throws {
        let argv = CommandLine.arguments
        var paths: [String] = []
        var warmup = 3, iters = 3
        var fast = true
        var i = 1
        while i < argv.count {
            let a = argv[i]
            if a == "--warmup" { warmup = Int(argv[i + 1]) ?? 3; i += 2 }
            else if a == "--iters" { iters = Int(argv[i + 1]) ?? 3; i += 2 }
            else if a == "--no-fast" { fast = false; i += 1 }
            else { paths.append(a); i += 1 }
        }
        guard !paths.isEmpty else { print("usage: prewarm <model.mlmodelc>..."); exit(2) }
        var totalLoad = 0.0
        for path in paths {
            let url = URL(fileURLWithPath: path)
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .cpuAndNeuralEngine
            if fast {
                var hints = MLOptimizationHints()
                hints.specializationStrategy = .fastPrediction
                cfg.optimizationHints = hints
            }
            let t0 = CACurrentMediaTime()
            let model = try await MLModel.load(contentsOf: url, configuration: cfg)
            let loadMs = (CACurrentMediaTime() - t0) * 1000
            totalLoad += loadMs
            let md = model.modelDescription
            let inName = md.inputDescriptionsByName["rgb"] != nil ? "rgb" : md.inputDescriptionsByName.keys.sorted().first!
            let inShape = md.inputDescriptionsByName[inName]!.multiArrayConstraint!.shape.map { $0.intValue }
            let outName = md.outputDescriptionsByName["upscaled"] != nil ? "upscaled" : md.outputDescriptionsByName.keys.sorted().first!
            let outShape = md.outputDescriptionsByName[outName]!.multiArrayConstraint!.shape.map { $0.intValue }
            let inArr = try makePB(shape: inShape)
            let outArr = try makePB(shape: outShape)
            let feeds = try MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(multiArray: inArr)])
            let opts = MLPredictionOptions()
            opts.outputBackings = [outName: outArr]
            var ts: [Double] = []
            for k in 0..<(warmup + iters) {
                let t = CACurrentMediaTime()
                try autoreleasepool {
                    _ = try model.prediction(from: feeds, options: opts)
                }
                let dt = (CACurrentMediaTime() - t) * 1000
                if k >= warmup { ts.append(dt) }
            }
            let median = ts.sorted()[ts.count / 2]
            let shape = inShape.map(String.init).joined(separator: "x")
            print(String(format: "PREWARM,%@,shape=%@,load_ms=%.1f,median_ms=%.3f,fps=%.1f", url.deletingLastPathComponent().lastPathComponent, shape, loadMs, median, 1000.0 / median))
            fflush(stdout)
        }
        print(String(format: "TOTAL,models=%d,total_load_ms=%.1f", paths.count, totalLoad))
    }
}
