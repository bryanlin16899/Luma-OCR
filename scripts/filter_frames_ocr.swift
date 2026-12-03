import Foundation
import ImageIO
import Vision

struct OCRRecord: Codable {
    let filename: String
    let bucket: String
    let textCount: Int
    let texts: [String]
    let boxes: [[Int]] // [ymin, xmin, ymax, xmax] normalized 0..1000 (top-left origin)
}

func run() throws {
    let args = CommandLine.arguments
    guard args.count >= 2 else {
        fputs("Usage: swift filter_frames_ocr.swift <batch_dir>  (e.g. batches/2026-12-02)\n", stderr)
        exit(1)
    }

    let rootURL = URL(fileURLWithPath: args[1], isDirectory: true)
    let rawDir = rootURL.appendingPathComponent("frames/raw", isDirectory: true)
    let candidatesDir = rootURL.appendingPathComponent("frames/candidates", isDirectory: true)
    let negativesDir = rootURL.appendingPathComponent("frames/negatives", isDirectory: true)
    let summaryURL = rootURL.appendingPathComponent("ocr_summary.jsonl")

    let fm = FileManager.default
    try fm.createDirectory(at: candidatesDir, withIntermediateDirectories: true)
    try fm.createDirectory(at: negativesDir, withIntermediateDirectories: true)

    let allFiles = try fm.contentsOfDirectory(at: rawDir, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension.lowercased() == "jpg" }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }

    if allFiles.isEmpty {
        print("No raw frames found in \(rawDir.path)")
        return
    }

    print("Scanning \(allFiles.count) frames with Apple Vision OCR...")

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.withoutEscapingSlashes]

    var outputLines: [String] = []
    if fm.fileExists(atPath: summaryURL.path),
       let existing = try? String(contentsOf: summaryURL, encoding: .utf8) {
        outputLines = existing.split(separator: "\n").map(String.init)
    }

    var candidateCount = 0
    var negativeCount = 0

    for (idx, fileURL) in allFiles.enumerated() {
        autoreleasepool {
            guard let source = CGImageSourceCreateWithURL(fileURL as CFURL, nil),
                  let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
                return
            }

            let request = VNRecognizeTextRequest()
            request.recognitionLevel = .accurate
            request.recognitionLanguages = ["ja-JP", "zh-Hant", "ko-KR", "en-US"]
            request.usesLanguageCorrection = false

            let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
            var texts: [String] = []
            var boxes: [[Int]] = []

            do {
                try handler.perform([request])
                if let observations = request.results {
                    for obs in observations {
                        guard let top = obs.topCandidates(1).first else { continue }
                        if top.confidence < 0.35 { continue }
                        let cleaned = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
                        let compact = cleaned.replacingOccurrences(of: "\\s+", with: "", options: .regularExpression)
                        if compact.count < 2 { continue }

                        let bb = obs.boundingBox
                        // Vision boundingBox uses bottom-left origin; convert to top-left 0..1000
                        let xmin = max(0, min(1000, Int((bb.minX * 1000.0).rounded())))
                        let xmax = max(0, min(1000, Int((bb.maxX * 1000.0).rounded())))
                        let ymin = max(0, min(1000, Int(((1.0 - bb.maxY) * 1000.0).rounded())))
                        let ymax = max(0, min(1000, Int(((1.0 - bb.minY) * 1000.0).rounded())))
                        if ymax - ymin < 12 || xmax - xmin < 15 { continue }

                        texts.append(cleaned)
                        boxes.append([ymin, xmin, ymax, xmax])
                    }
                }
            } catch {
                fputs("OCR error on \(fileURL.lastPathComponent): \(error)\n", stderr)
            }

            let isCandidate = !texts.isEmpty
            let bucket = isCandidate ? "candidates" : "negatives"
            let destDir = isCandidate ? candidatesDir : negativesDir
            let destURL = destDir.appendingPathComponent(fileURL.lastPathComponent)

            if fm.fileExists(atPath: destURL.path) {
                try? fm.removeItem(at: destURL)
            }
            try? fm.moveItem(at: fileURL, to: destURL)

            if isCandidate {
                candidateCount += 1
            } else {
                negativeCount += 1
            }

            let rec = OCRRecord(
                filename: fileURL.lastPathComponent,
                bucket: bucket,
                textCount: texts.count,
                texts: texts,
                boxes: boxes
            )
            if let data = try? encoder.encode(rec), let line = String(data: data, encoding: .utf8) {
                outputLines.append(line)
            }

            if (idx + 1) % 50 == 0 || idx + 1 == allFiles.count {
                print("  Progress: \(idx + 1)/\(allFiles.count) (candidates: \(candidateCount), negatives: \(negativeCount))")
            }
        }
    }

    let joined = outputLines.joined(separator: "\n") + (outputLines.isEmpty ? "" : "\n")
    try joined.write(to: summaryURL, atomically: true, encoding: .utf8)
    print("Done! Moved \(candidateCount) candidates and \(negativeCount) negatives.")
}

try run()
