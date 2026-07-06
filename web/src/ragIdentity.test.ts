import { describe, expect, it } from 'vitest'

import {
  RAG_USER_ID_STORAGE_KEY,
  createRagSessionId,
  resolveRagUserId,
} from './ragIdentity'

class MemoryStorage {
  private readonly values = new Map<string, string>()

  getItem(key: string) {
    return this.values.get(key) ?? null
  }

  setItem(key: string, value: string) {
    this.values.set(key, value)
  }
}

describe('rag identity helpers', () => {
  it('reuses a persisted user id from storage', () => {
    const storage = new MemoryStorage()
    storage.setItem(RAG_USER_ID_STORAGE_KEY, 'user-existing')

    expect(resolveRagUserId(storage, () => 'user-new')).toBe('user-existing')
  })

  it('creates and persists an anonymous user id when none exists', () => {
    const storage = new MemoryStorage()

    const userId = resolveRagUserId(storage, () => 'anon-1')

    expect(userId).toBe('anon-1')
    expect(storage.getItem(RAG_USER_ID_STORAGE_KEY)).toBe('anon-1')
  })

  it('creates a fresh session id for a chat runtime', () => {
    expect(createRagSessionId(() => 'session-1')).toBe('session-1')
  })
})
