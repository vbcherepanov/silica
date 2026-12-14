import Foundation
import Security

/// Generic-password items in the user's login keychain. Nothing is written anywhere else.
public struct KeychainSecretStore: SecretStore {
    private let service: String

    public init(service: String = "dev.silica.admin") {
        self.service = service
    }

    private func baseQuery(account: String) -> [CFString: Any] {
        [kSecClass: kSecClassGenericPassword, kSecAttrService: service, kSecAttrAccount: account]
    }

    public func read(account: String) throws -> Secret? {
        var query = baseQuery(account: account)
        query[kSecReturnData] = true
        query[kSecMatchLimit] = kSecMatchLimitOne
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        if status == errSecItemNotFound { return nil }
        guard status == errSecSuccess else { throw SecretStoreError.keychain(status: status) }
        guard let data = item as? Data, let text = String(data: data, encoding: .utf8) else {
            throw SecretStoreError.invalidData
        }
        return Secret(text)
    }

    /// Asks for attributes only: the secret stays locked, so no authorisation dialog can appear (for example
    /// after an update changed the app's code signature).
    public func exists(account: String) -> Bool {
        var query = baseQuery(account: account)
        query[kSecReturnAttributes] = true
        query[kSecMatchLimit] = kSecMatchLimitOne
        return SecItemCopyMatching(query as CFDictionary, nil) == errSecSuccess
    }

    public func write(_ secret: Secret, account: String) throws {
        let data = Data(secret.reveal().utf8)
        let update = SecItemUpdate(
            baseQuery(account: account) as CFDictionary, [kSecValueData: data] as CFDictionary)
        if update == errSecSuccess { return }
        guard update == errSecItemNotFound else { throw SecretStoreError.keychain(status: update) }
        var attributes = baseQuery(account: account)
        attributes[kSecValueData] = data
        attributes[kSecAttrAccessible] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        let status = SecItemAdd(attributes as CFDictionary, nil)
        guard status == errSecSuccess else { throw SecretStoreError.keychain(status: status) }
    }

    public func delete(account: String) throws {
        let status = SecItemDelete(baseQuery(account: account) as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else {
            throw SecretStoreError.keychain(status: status)
        }
    }
}
