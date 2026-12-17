import Darwin
import Foundation

/// Finds programs that run from inside a folder, so a bundle is never replaced under a live process.
public enum ProcessScan {
    /// Pids other than this process whose executable lies inside `folder`.
    public static func pids(inside folder: URL, excluding own: Int32 = getpid()) -> [Int32] {
        let root = realPath(folder) + "/"
        let capacity = proc_listallpids(nil, 0)
        guard capacity > 0 else { return [] }
        var all = [Int32](repeating: 0, count: Int(capacity) + 64)
        let count = proc_listallpids(&all, Int32(all.count * MemoryLayout<Int32>.stride))
        guard count > 0 else { return [] }
        var found: [Int32] = []
        var buffer = [UInt8](repeating: 0, count: 4 * Int(MAXPATHLEN))
        for pid in all.prefix(Int(count)) where pid > 0 && pid != own {
            let length = proc_pidpath(pid, &buffer, UInt32(buffer.count))
            guard length > 0 else { continue }
            if String(decoding: buffer.prefix(Int(length)), as: UTF8.self).hasPrefix(root) { found.append(pid) }
        }
        return found
    }

    /// The path as the kernel reports it (`/private/var`, not `/var`); the plain path when it cannot be resolved.
    private static func realPath(_ url: URL) -> String {
        var buffer = [CChar](repeating: 0, count: Int(PATH_MAX))
        guard realpath(url.path, &buffer) != nil else { return url.standardizedFileURL.path }
        return String(decoding: buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }
}
