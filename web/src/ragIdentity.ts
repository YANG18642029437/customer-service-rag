export const RAG_USER_ID_STORAGE_KEY = 'customer-service-rag:user-id'

export type RagIdentityStorage = {
  getItem: (key: string) => string | null
  setItem: (key: string, value: string) => void
}

export function resolveRagUserId(
  storage?: RagIdentityStorage,
  createId: () => string = () => createIdWithPrefix('user'),
): string {
  const stored = safeGetItem(storage, RAG_USER_ID_STORAGE_KEY)
  if (stored) return stored

  const userId = createId()
  safeSetItem(storage, RAG_USER_ID_STORAGE_KEY, userId)
  return userId
}

export function createRagSessionId(
  createId: () => string = () => createIdWithPrefix('session'),
): string {
  return createId()
}

function createIdWithPrefix(prefix: string): string {
  const randomId =
    typeof crypto !== 'undefined' && 'randomUUID' in crypto
      ? crypto.randomUUID()
      : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`
  return `${prefix}-${randomId}`
}

function safeGetItem(
  storage: RagIdentityStorage | undefined,
  key: string,
): string | null {
  try {
    return storage?.getItem(key) ?? null
  } catch {
    return null
  }
}

function safeSetItem(
  storage: RagIdentityStorage | undefined,
  key: string,
  value: string,
): void {
  try {
    storage?.setItem(key, value)
  } catch {
    // Identity persistence is useful for observability, but not critical.
  }
}
