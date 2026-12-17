import Foundation

/// One download of the disk image to a file in `directory`: reports bytes as they arrive, can be cancelled, and
/// leaves nothing behind on failure.
final class ImageDownload: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private let configuration: URLSessionConfiguration
    private let directory: URL
    private let limit: Int64
    private let onProgress: @Sendable (Int64) -> Void
    private var continuation: CheckedContinuation<URL, any Error>?
    private var task: URLSessionDownloadTask?
    private var session: URLSession?
    private var cancelled = false
    private var failure: UpdateError?
    private var received: URL?
    private var lastReported: Int64 = 0

    /// Progress is reported in steps of this many bytes.
    private static let reportStep: Int64 = 256 * 1024

    /// `limit` is the size the feed promised: a file that grows past it is stopped at once.
    init(
        configuration: URLSessionConfiguration, directory: URL, limit: Int64,
        onProgress: @escaping @Sendable (Int64) -> Void
    ) {
        self.configuration = configuration
        self.directory = directory
        self.limit = limit
        self.onProgress = onProgress
    }

    func cancel() {
        let task = lock.withLock {
            cancelled = true
            return self.task
        }
        task?.cancel()
    }

    /// Returns the downloaded file. Throws `CancellationError` when cancelled.
    func run(_ url: URL) async throws -> URL {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<URL, any Error>) in
                let session = URLSession(configuration: configuration, delegate: self, delegateQueue: nil)
                let task = session.downloadTask(with: url)
                let alreadyCancelled = lock.withLock {
                    self.continuation = continuation
                    self.session = session
                    self.task = task
                    return cancelled
                }
                if alreadyCancelled {
                    session.invalidateAndCancel()
                    finish(.failure(CancellationError()))
                } else {
                    task.resume()
                }
            }
        } onCancel: {
            cancel()
        }
    }

    private func finish(_ result: Result<URL, any Error>) {
        let (continuation, session, file) = lock.withLock {
            let taken = (self.continuation, self.session, received)
            self.continuation = nil
            self.session = nil
            received = nil
            return taken
        }
        session?.finishTasksAndInvalidate()
        guard let continuation else {
            if let file { try? FileManager.default.removeItem(at: file) }
            return
        }
        if case .failure = result, let file { try? FileManager.default.removeItem(at: file) }
        continuation.resume(with: result)
    }

    // MARK: URLSessionDownloadDelegate

    func urlSession(
        _ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
    ) {
        if (downloadTask.response as? HTTPURLResponse)?.statusCode != 200 {
            lock.withLock { failure = .badAnswer }
            downloadTask.cancel()
            return
        }
        if totalBytesWritten > limit {
            lock.withLock { failure = .damaged }
            downloadTask.cancel()
            return
        }
        let report = lock.withLock {
            guard totalBytesWritten - lastReported >= Self.reportStep else { return false }
            lastReported = totalBytesWritten
            return true
        }
        if report { onProgress(totalBytesWritten) }
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        guard (downloadTask.response as? HTTPURLResponse)?.statusCode == 200 else {
            lock.withLock { failure = .badAnswer }
            return
        }
        let file = directory.appending(path: "silica-update-\(UUID().uuidString).dmg")
        do {
            try FileManager.default.moveItem(at: location, to: file)
            lock.withLock { received = file }
        } catch {
            lock.withLock { failure = .notOpened(error.localizedDescription) }
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
        let (cancelled, failure, file) = lock.withLock { (self.cancelled, self.failure, received) }
        if let failure { return finish(.failure(failure)) }
        if cancelled { return finish(.failure(CancellationError())) }
        if let error {
            let code = (error as? URLError)?.code
            return finish(.failure(code == .cancelled ? CancellationError() : UpdateError.noAnswer))
        }
        guard let file else { return finish(.failure(UpdateError.badAnswer)) }
        onProgress(limit)
        finish(.success(file))
    }

    /// A redirect may go to another host (GitHub hands files to its own store) but never to another scheme.
    func urlSession(
        _ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void
    ) {
        let same = request.url?.scheme == task.originalRequest?.url?.scheme
        if !same { lock.withLock { failure = .badAnswer } }
        completionHandler(same ? request : nil)
    }
}
