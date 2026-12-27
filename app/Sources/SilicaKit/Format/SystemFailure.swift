import Foundation

/// Turns errors the operating system raises (files, audio devices, the audio engine) into sentences from the
/// catalogue. The system's own text stays as the detail: it follows the system language, not the app's.
public enum SystemFailure {
    /// Codes of `AVFoundationErrorDomain` (`AVError.Code`).
    private enum AVCode {
        static let sessionNotRunning = -11803
        static let deviceAlreadyUsedByAnotherSession = -11804
        static let noDataCaptured = -11805
        static let diskFull = -11807
        static let deviceNotConnected = -11814
        static let deviceInUseByAnotherApplication = -11815
        static let mediaServicesWereReset = -11819
    }

    /// `OSStatus` codes of Core Audio files and formats (four-character codes).
    private enum AudioStatus {
        static let unsupportedFileType = 1_954_115_647  // 'typ?'
        static let unsupportedDataFormat = 1_718_449_215  // 'fmt?'
        static let invalidFile = 1_685_348_671  // 'dta?'
    }

    public static func describe(_ error: any Error) -> LocalizedReason {
        if let audio = error as? AudioError {
            return LocalizedReason(summary: audio.errorDescription ?? "", detail: nil)
        }
        let nsError = error as NSError
        let raw = nsError.localizedDescription
        guard let summary = summary(domain: nsError.domain, code: nsError.code) else {
            return LocalizedReason(
                summary: Loc.tr("The system reported an error. Its own words are shown below."), detail: raw,
                isRecognised: false)
        }
        return LocalizedReason(summary: summary, detail: raw == summary ? nil : raw)
    }

    private static func summary(domain: String, code: Int) -> String? {
        if domain == NSURLErrorDomain { return networkSummary(code) }
        switch (domain, code) {
        case (NSCocoaErrorDomain, NSFileNoSuchFileError), (NSCocoaErrorDomain, NSFileReadNoSuchFileError),
            (NSPOSIXErrorDomain, Int(ENOENT)):
            return Loc.tr("The file or folder does not exist.")
        case (NSCocoaErrorDomain, NSFileWriteNoPermissionError), (NSCocoaErrorDomain, NSFileReadNoPermissionError),
            (NSPOSIXErrorDomain, Int(EACCES)), (NSPOSIXErrorDomain, Int(EPERM)):
            return Loc.tr("The app has no permission for this file or folder.")
        case (NSCocoaErrorDomain, NSFileWriteOutOfSpaceError), (NSPOSIXErrorDomain, Int(ENOSPC)),
            ("AVFoundationErrorDomain", AVCode.diskFull):
            return Loc.tr("The disk is full.")
        case (NSCocoaErrorDomain, NSFileWriteVolumeReadOnlyError), (NSPOSIXErrorDomain, Int(EROFS)):
            return Loc.tr("The disk is read-only.")
        case (NSCocoaErrorDomain, NSFileWriteInvalidFileNameError):
            return Loc.tr("The file name is not valid.")
        case ("AVFoundationErrorDomain", AVCode.deviceNotConnected):
            return Loc.tr("The audio device is not connected.")
        case ("AVFoundationErrorDomain", AVCode.deviceInUseByAnotherApplication),
            ("AVFoundationErrorDomain", AVCode.deviceAlreadyUsedByAnotherSession):
            return Loc.tr("Another application is using the audio device.")
        case ("AVFoundationErrorDomain", AVCode.mediaServicesWereReset),
            ("AVFoundationErrorDomain", AVCode.sessionNotRunning):
            return Loc.tr("The audio system was reset. Try again.")
        case ("AVFoundationErrorDomain", AVCode.noDataCaptured):
            return Loc.tr("Nothing was recorded.")
        case (NSOSStatusErrorDomain, AudioStatus.unsupportedFileType),
            (NSOSStatusErrorDomain, AudioStatus.unsupportedDataFormat),
            (NSOSStatusErrorDomain, AudioStatus.invalidFile):
            return Loc.tr("The audio is not in a format the Mac can play.")
        default:
            return nil
        }
    }

    private static func networkSummary(_ code: Int) -> String? {
        switch code {
        case NSURLErrorNotConnectedToInternet: Loc.tr("The Mac is not connected to the network.")
        case NSURLErrorCannotConnectToHost:
            Loc.tr("Nothing answers at the server address. Check that the server is running.")
        case NSURLErrorCannotFindHost, NSURLErrorDNSLookupFailed: Loc.tr("The server's name cannot be found.")
        case NSURLErrorTimedOut: Loc.tr("The server did not answer in time.")
        case NSURLErrorNetworkConnectionLost: Loc.tr("The connection to the server was lost.")
        case NSURLErrorSecureConnectionFailed, NSURLErrorServerCertificateUntrusted,
            NSURLErrorServerCertificateHasBadDate,
            NSURLErrorServerCertificateNotYetValid, NSURLErrorServerCertificateHasUnknownRoot,
            NSURLErrorClientCertificateRejected:
            Loc.tr("A secure connection to the server could not be made. Check the server's certificate.")
        default: nil
        }
    }
}
