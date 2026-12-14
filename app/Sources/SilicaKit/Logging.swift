import os

/// Loggers by area. Messages never contain keys or prompt text; hosts are marked private.
public enum Log {
    public static let subsystem = "dev.silica.admin"
    public static let connection = Logger(subsystem: subsystem, category: "connection")
    public static let models = Logger(subsystem: subsystem, category: "models")
    public static let requests = Logger(subsystem: subsystem, category: "requests")
    public static let settings = Logger(subsystem: subsystem, category: "settings")
}
