import { createContext } from 'react'

export type MessageRole = 'assistant' | 'user'

export interface ChatMessage {
  id: string
  role: MessageRole
  content: string
}

export interface ChatContextValue {
  messages: ChatMessage[]
  isSending: boolean
  error: string | null
  sendMessage: (message: string) => Promise<void>
  resetConversation: () => void
}

export const ChatContext = createContext<ChatContextValue | null>(null)
