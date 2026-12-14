import Foundation
import Testing

@testable import SilicaKit

final class MemoryFiles: ModelFileAccess, @unchecked Sendable {
    var dirs: [String: [DirectoryEntry]] = [:]
    var files: [String: String] = [:]

    func entries(in path: String) throws -> [DirectoryEntry] {
        guard let list = dirs[path] else { throw CocoaError(.fileNoSuchFile) }
        return list
    }

    func read(_ path: String, maxBytes: Int) throws -> Data? {
        files[path].map { Data($0.utf8.prefix(maxBytes)) }
    }
}

@Suite(.english) struct LibraryTests {
    func tree() -> MemoryFiles {
        let fs = MemoryFiles()
        fs.dirs["/m"] = [
            DirectoryEntry(name: "Qwen3-4bit", isDirectory: true), DirectoryEntry(name: "notes", isDirectory: true),
            DirectoryEntry(name: ".cache", isDirectory: true),
            DirectoryEntry(name: "README.md", isDirectory: false, size: 5),
            DirectoryEntry(name: "Llama-bf16", isDirectory: true),
            DirectoryEntry(name: "empty-weights", isDirectory: true),
        ]
        fs.dirs["/m/Qwen3-4bit"] = [
            DirectoryEntry(name: "config.json", isDirectory: false, size: 300),
            DirectoryEntry(name: "model-00001.safetensors", isDirectory: false, size: 1000),
            DirectoryEntry(name: "model-00002.safetensors", isDirectory: false, size: 500),
            DirectoryEntry(name: "tokenizer.json", isDirectory: false, size: 200),
            DirectoryEntry(name: "extra", isDirectory: true),
        ]
        fs.dirs["/m/Qwen3-4bit/extra"] = [DirectoryEntry(name: "x.bin", isDirectory: false, size: 50)]
        fs.files["/m/Qwen3-4bit/config.json"] =
            #"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","max_position_embeddings":32768,"quantization":{"bits":4,"group_size":64}}"#
        fs.dirs["/m/Llama-bf16"] = [
            DirectoryEntry(name: "config.json", isDirectory: false, size: 10),
            DirectoryEntry(name: "m.safetensors", isDirectory: false, size: 2000),
        ]
        fs.files["/m/Llama-bf16/config.json"] = #"{"model_type":"llama","torch_dtype":"bfloat16"}"#
        fs.dirs["/m/notes"] = [DirectoryEntry(name: "a.txt", isDirectory: false, size: 1)]
        fs.dirs["/m/empty-weights"] = [DirectoryEntry(name: "config.json", isDirectory: false, size: 1)]
        return fs
    }

    @Test func scanFindsOnlyRealModelsWithSizesAndConfig() {
        let models = ModelScanner.scan(roots: ["/m", "/missing"], access: tree())
        #expect(models.map(\.name) == ["Llama-bf16", "Qwen3-4bit"])
        let qwen = models[1]
        #expect(qwen.sizeOnDisk == 2050 && qwen.weightsBytes == 1500)
        #expect(qwen.architecture == "Qwen3ForCausalLM" && qwen.quantization == "4-bit, group 64")
        #expect(qwen.contextLength == 32768)
        #expect(
            models[0].architecture == "llama" && models[0].quantization == "bfloat16" && models[0].contextLength == nil)
    }

    @Test func brokenConfigStillListsTheModel() {
        let fs = tree()
        fs.files["/m/Qwen3-4bit/config.json"] = "{not json"
        let qwen = ModelScanner.scan(roots: ["/m"], access: fs).first { $0.name == "Qwen3-4bit" }
        #expect(qwen?.architecture == nil && qwen?.quantization == "unquantized")
    }

    @Test func fitUsesTheGatewaysOwnFootprint() {
        let memory = MemoryInfo(limitBytes: 100, reservedBytes: 60, engineActiveBytes: 0)
        func fit(_ footprint: Int, _ state: ModelState = .unloaded) -> ModelFit {
            LibraryJoin.fit(Model(id: "a", state: state, footprintBytes: footprint), memory)
        }
        #expect(fit(40) == .fitsNow)
        #expect(fit(70) == .needsUnloading(shortBy: 30))
        #expect(fit(150) == .tooLarge(overBy: 50))
        #expect(fit(70, .ready) == .loaded)
        #expect(LibraryJoin.fit(nil, memory) == .unknown)
        #expect(LibraryJoin.fit(Model(id: "a"), memory) == .unknown)
        #expect(LibraryJoin.fit(Model(id: "a", footprintBytes: 5), nil) == .unknown)
    }

    @Test func joinMatchesByStandardizedPath() {
        let locals = ModelScanner.scan(roots: ["/m"], access: tree())
        let served = Model(id: "qwen", path: "/m/./Qwen3-4bit/", state: .ready, footprintBytes: 10)
        let entries = LibraryJoin.entries(
            locals: locals, models: [served],
            memory: MemoryInfo(limitBytes: 100, reservedBytes: 10, engineActiveBytes: 0))
        #expect(entries.first { $0.local.name == "Qwen3-4bit" }?.served?.id == "qwen")
        #expect(entries.first { $0.local.name == "Qwen3-4bit" }?.fit == .loaded)
        #expect(entries.first { $0.local.name == "Llama-bf16" }?.fit == .unknown)
    }

    @MainActor @Test func viewModelScansRoots() async {
        let fs = tree()
        let vm = LibraryViewModel(access: fs, roots: { ["/m"] })
        #expect(vm.hasRoots && !vm.scanned)
        await vm.rescan()
        #expect(vm.scanned && vm.locals.count == 2)
        #expect(!LibraryViewModel(access: fs, roots: { [""] }).hasRoots)
    }
}

@Suite(.english) struct FileSystemLibraryTests {
    @Test func symlinkedModelFolderIsScannedAndMatchesItsTarget() throws {
        let base = NSTemporaryDirectory() + "silica-lib-\(UUID().uuidString.prefix(8))"
        let real = base + "/real/Tiny-4bit"
        let roots = base + "/roots"
        let fm = FileManager.default
        defer { try? fm.removeItem(atPath: base) }
        try fm.createDirectory(atPath: real, withIntermediateDirectories: true)
        try fm.createDirectory(atPath: roots, withIntermediateDirectories: true)
        try #"{"model_type":"qwen3","quantization":{"bits":4,"group_size":32}}"#.write(
            toFile: real + "/config.json", atomically: true, encoding: .utf8)
        try Data(count: 4096).write(to: URL(fileURLWithPath: real + "/model.safetensors"))
        try fm.createSymbolicLink(atPath: roots + "/Tiny-4bit", withDestinationPath: real)
        let models = ModelScanner.scan(roots: [roots], access: FileSystemModelAccess())
        let model = try #require(models.first)
        #expect(models.count == 1 && model.weightsBytes == 4096 && model.quantization == "4-bit, group 32")
        let served = Model(id: "tiny", path: real, state: .ready, footprintBytes: 1)
        let entries = LibraryJoin.entries(locals: models, models: [served], memory: nil)
        #expect(entries.first?.served?.id == "tiny")
    }
}
