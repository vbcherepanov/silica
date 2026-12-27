import AVFoundation
import AppKit
import SilicaKit
import UniformTypeIdentifiers

/// Records from the default microphone into a temporary file and hands the bytes back. The file is removed as soon
/// as it is read; the recording never leaves the machine except in the request the user starts.
@MainActor
final class MicrophoneRecorder: AudioRecording {
    private var recorder: AVAudioRecorder?
    private var file: URL?

    func start() async throws {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: break
        case .notDetermined:
            guard await AVCaptureDevice.requestAccess(for: .audio) else { throw AudioError.microphoneDenied }
        default: throw AudioError.microphoneDenied
        }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("silica-\(UUID().uuidString).wav")
        // 16 kHz mono 16-bit is what speech models consume, and keeps the upload small.
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 16_000, AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false,
        ]
        do {
            let recorder = try AVAudioRecorder(url: url, settings: settings)
            guard recorder.record() else { throw AudioError.noInput }
            self.recorder = recorder
            file = url
        } catch let error as AudioError {
            throw error
        } catch {
            throw AudioError.failed(SystemFailure.describe(error).text)
        }
    }

    func stop() async throws -> RecordedAudio {
        guard let recorder, let file else { throw AudioError.noInput }
        let duration = recorder.currentTime
        recorder.stop()
        self.recorder = nil
        self.file = nil
        defer { try? FileManager.default.removeItem(at: file) }
        guard let data = try? Data(contentsOf: file), data.count > 44 else { throw AudioError.noInput }
        return RecordedAudio(data: data, duration: duration, fileExtension: "wav")
    }

    func cancel() {
        recorder?.stop()
        recorder = nil
        if let file { try? FileManager.default.removeItem(at: file) }
        file = nil
    }
}

@MainActor
final class WAVPlayer: NSObject, AudioPlayback, AVAudioPlayerDelegate {
    private var player: AVAudioPlayer?
    private var stream: PCMStreamSink?
    private var onFinish: (@MainActor () -> Void)?

    func play(_ wav: Data, onFinish: @escaping @MainActor () -> Void) throws {
        stop()
        do {
            let player = try AVAudioPlayer(data: wav)
            player.delegate = self
            guard player.play() else { throw AudioError.failed(Loc.tr("The sound could not be played.")) }
            self.player = player
            self.onFinish = onFinish
        } catch let error as AudioError {
            throw error
        } catch {
            throw AudioError.failed(SystemFailure.describe(error).text)
        }
    }

    func startStream(sampleRate: Int, channels: Int, onFinish: @escaping @MainActor () -> Void) throws -> any PCMSink {
        stop()
        let sink = try PCMStreamSink(sampleRate: sampleRate, channels: channels, onFinish: onFinish)
        stream = sink
        return sink
    }

    func stop() {
        player?.stop()
        player = nil
        onFinish = nil
        stream?.stop()
        stream = nil
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        Task { @MainActor in
            let done = onFinish
            self.player = nil
            onFinish = nil
            done?()
        }
    }
}

/// Plays PCM16 while it arrives. The first sound waits for a short head start so a slow chunk does not stutter the
/// start; a short utterance starts when its end is known.
@MainActor
final class PCMStreamSink: PCMSink {
    private static let headStartSeconds = 0.2

    private let engine = AVAudioEngine()
    private let node = AVAudioPlayerNode()
    private let format: AVAudioFormat
    private let channels: Int
    private let sampleRate: Double
    private var onFinish: (@MainActor () -> Void)?
    private var queuedSeconds = 0.0
    private var scheduled = 0
    private var ended = false
    private var started = false
    private var stopped = false

    init(sampleRate: Int, channels: Int, onFinish: @escaping @MainActor () -> Void) throws {
        guard
            let format = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate),
                channels: AVAudioChannelCount(channels),
                interleaved: false)
        else { throw AudioError.failed(Loc.tr("The sound could not be played.")) }
        self.format = format
        self.channels = channels
        self.sampleRate = Double(sampleRate)
        self.onFinish = onFinish
        engine.attach(node)
        engine.connect(node, to: engine.mainMixerNode, format: format)
        do {
            try engine.start()
        } catch {
            throw AudioError.failed(SystemFailure.describe(error).text)
        }
    }

    func append(_ pcm: Data) {
        guard !stopped, !ended else { return }
        let frames = pcm.count / (2 * channels)
        guard frames > 0, let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)),
            let target = buffer.floatChannelData
        else { return }
        buffer.frameLength = AVAudioFrameCount(frames)
        pcm.withUnsafeBytes { raw in
            let samples = raw.bindMemory(to: Int16.self)
            for frame in 0..<frames {
                for channel in 0..<channels {
                    target[channel][frame] = Float(Int16(littleEndian: samples[frame * channels + channel])) / 32768
                }
            }
        }
        scheduled += 1
        queuedSeconds += Double(frames) / sampleRate
        node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            Task { @MainActor in self?.played() }
        }
        if !started, queuedSeconds >= Self.headStartSeconds { begin() }
    }

    func finish() {
        guard !stopped else { return }
        ended = true
        if !started, scheduled > 0 { begin() }
        completeIfDrained()
    }

    func stop() {
        guard !stopped else { return }
        stopped = true
        onFinish = nil
        node.stop()
        engine.stop()
    }

    private func begin() {
        started = true
        node.play()
    }

    private func played() {
        guard !stopped else { return }
        scheduled -= 1
        completeIfDrained()
    }

    private func completeIfDrained() {
        guard ended, scheduled <= 0, !stopped else { return }
        stopped = true
        node.stop()
        engine.stop()
        let done = onFinish
        onFinish = nil
        done?()
    }
}

/// Reads a chosen audio file and its length.
enum AudioFileReader {
    struct Loaded {
        var data: Data
        var name: String
        var fileExtension: String
        var duration: Double?
    }

    static func load(_ url: URL) async -> Loaded? {
        guard let data = try? Data(contentsOf: url, options: .mappedIfSafe) else { return nil }
        let asset = AVURLAsset(url: url)
        let seconds = (try? await asset.load(.duration)).map(CMTimeGetSeconds)
        let duration = seconds.flatMap { $0.isFinite && $0 > 0 ? $0 : nil }
        return Loaded(data: data, name: url.lastPathComponent, fileExtension: url.pathExtension, duration: duration)
    }

    @MainActor static func choose() -> URL? {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.prompt = Loc.tr("Choose")
        return panel.runModal() == .OK ? panel.url : nil
    }
}

enum WAVSaver {
    /// Asks where to save and writes the file; returns an error text, or nil when saved or cancelled.
    @MainActor static func save(_ wav: Data, suggestedName: String = "speech.wav") -> String? {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.wav]
        panel.nameFieldStringValue = suggestedName
        guard panel.runModal() == .OK, let url = panel.url else { return nil }
        do {
            try wav.write(to: url, options: .atomic)
            return nil
        } catch {
            return SystemFailure.describe(error).text
        }
    }
}
