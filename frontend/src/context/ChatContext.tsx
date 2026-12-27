import { useCallback, useMemo, useRef, useState, type ReactNode } from 'react'
import { ChatContext, type ChatMessage } from './chat-context'

interface ChatResponse {
  reply: string
}

const apiBaseUrl = import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, '') || '/api'

function isChatResponse(payload: unknown): payload is ChatResponse {
  return (
    typeof payload === 'object' &&
    payload !== null &&
    'reply' in payload &&
    typeof payload.reply === 'string' &&
    payload.reply.trim().length > 0
  )
}

export function ChatProvider({ children }: { children: ReactNode }) {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [isSending, setIsSending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const requestInProgress = useRef(false)

  const sendMessage = useCallback(async (message: string) => {
    const content = message.trim()
    if (!content || requestInProgress.current) return

    requestInProgress.current = true
    setError(null)
    setIsSending(true)
    setMessages((current) => [
      ...current,
      { id: crypto.randomUUID(), role: 'user', content },
    ])

    try {
      const response = await fetch(`${apiBaseUrl}/chat/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: content }),
      })

      if (!response.ok) {
        throw new Error(`The support service returned an error (${response.status}). Please try again.`)
      }

      const payload: unknown = await response.json()
      if (!isChatResponse(payload)) {
        throw new Error('The support service returned an unexpected response. Please try again.')
      }

      setMessages((current) => [
        ...current,
        { id: crypto.randomUUID(), role: 'assistant', content: payload.reply.trim() },
      ])
    } catch (cause) {
      setError(
        cause instanceof TypeError
          ? 'Could not connect to FinBase support. Check that the backend is running and try again.'
          : cause instanceof Error
            ? cause.message
            : 'Something went wrong while contacting FinBase support. Please try again.',
      )
    } finally {
      requestInProgress.current = false
      setIsSending(false)
    }
  }, [])

  const resetConversation = useCallback(() => {
    if (requestInProgress.current) return
    setMessages([])
    setError(null)
  }, [])

  const value = useMemo(
    () => ({ messages, isSending, error, sendMessage, resetConversation }),
    [messages, isSending, error, sendMessage, resetConversation],
  )

  return <ChatContext.Provider value={value}>{children}</ChatContext.Provider>
}
