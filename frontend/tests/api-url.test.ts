import { describe, expect, it } from 'vitest'
import { getChatApiUrl } from '../src/api-url'

describe('getChatApiUrl', () => {
  it('removes a trailing /api from an absolute backend URL', () => {
    expect(getChatApiUrl('https://support.example.com/api/')).toBe(
      'https://support.example.com/chat/ask',
    )
  })

  it('keeps the local /api proxy when no backend URL is configured', () => {
    expect(getChatApiUrl()).toBe('/api/chat/ask')
  })

  it('keeps relative API paths unchanged', () => {
    expect(getChatApiUrl('/api')).toBe('/api/chat/ask')
  })
})
