import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import ReactMarkdown from 'react-markdown'
import { useChat } from './context/useChat'
import './App.css'

const suggestedQuestions = [
  {
    label: 'Cards & payments',
    question: 'What fees and limits should I know about for my FinBase card?',
    icon: 'card',
  },
  {
    label: 'Savings & deposits',
    question: 'What should I know before opening a fixed deposit?',
    icon: 'savings',
  },
  {
    label: 'Personal loans',
    question: 'What are the eligibility requirements for a personal loan?',
    icon: 'loan',
  },
  {
    label: 'KYC & security',
    question: 'How can I keep my FinBase account secure?',
    icon: 'security',
  },
] as const

function BrandMark({ small = false }: { small?: boolean }) {
  return (
    <span className={`brand-mark${small ? ' brand-mark--small' : ''}`} aria-hidden="true">
      <svg viewBox="0 0 40 40" fill="none">
        <path d="M20 5.5c-7.3 0-13.2 5.9-13.2 13.2 0 8.4 7.1 13.7 13.2 15.8 6.1-2.1 13.2-7.4 13.2-15.8C33.2 11.4 27.3 5.5 20 5.5Z" />
        <path d="M20 28.6c0-7.2 3.5-12.4 9.2-16.1M20 28.6c-.4-4.9-2.7-8.7-7.2-11.6" />
      </svg>
    </span>
  )
}

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const common = {
    width: size,
    height: size,
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.7,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    'aria-hidden': true as const,
  }

  if (name === 'card') {
    return <svg {...common}><rect x="3" y="5" width="18" height="14" rx="3" /><path d="M3 10h18M7 15h3" /></svg>
  }
  if (name === 'savings') {
    return <svg {...common}><path d="M5 10h14M6 10V6l6-3 6 3v4M4 20h16M6 10v10m4-10v10m4-10v10m4-10v10" /></svg>
  }
  if (name === 'loan') {
    return <svg {...common}><path d="M12 3v18m5-13c-.8-1.2-2.4-2-4.6-2-2.5 0-4.4 1.2-4.4 3s1.7 2.7 4.1 3.2 4.1 1.2 4.1 3.2-1.9 3.6-4.6 3.6c-2.1 0-3.8-.7-4.7-2" /></svg>
  }
  if (name === 'security') {
    return <svg {...common}><path d="M12 3 19 6v5.2c0 4.3-2.8 7.8-7 9.8-4.2-2-7-5.5-7-9.8V6l7-3Z" /><path d="m9 12 2 2 4-4" /></svg>
  }
  if (name === 'plus') {
    return <svg {...common}><path d="M12 5v14M5 12h14" /></svg>
  }
  if (name === 'send') {
    return <svg {...common}><path d="m21 3-7.2 18-3.7-7.1L3 10.2 21 3Z" /><path d="m10.1 13.9 4-4" /></svg>
  }
  if (name === 'sparkle') {
    return <svg {...common}><path d="m12 3 1.7 5.3L19 10l-5.3 1.7L12 17l-1.7-5.3L5 10l5.3-1.7L12 3Z" /><path d="m19 16 .8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16Z" /></svg>
  }
  if (name === 'arrow') {
    return <svg {...common}><path d="M7 17 17 7M7 7h10v10" /></svg>
  }
  return <svg {...common}><circle cx="12" cy="12" r="9" /><path d="M12 11v5m0-8h.01" /></svg>
}

function App() {
  const { messages, isSending, error, sendMessage, resetConversation } = useChat()
  const [draft, setDraft] = useState('')
  const conversationEnd = useRef<HTMLDivElement>(null)

  useEffect(() => {
    conversationEnd.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages, isSending])

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const content = draft.trim()
    if (!content || isSending) return

    setDraft('')
    void sendMessage(content)
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      const form = event.currentTarget.form
      form?.requestSubmit()
    }
  }

  const askSuggestedQuestion = (question: string) => {
    if (!isSending) void sendMessage(question)
  }

  return (
    <main className="app-shell">
      <aside className="sidebar glass-panel">
        <a className="brand" href="/" aria-label="FinBase home">
          <BrandMark />
          <span className="brand-copy">
            <strong>finbase</strong>
            <span>PERSONAL FINANCE</span>
          </span>
        </a>

        <button className="new-chat-button" onClick={resetConversation} type="button" disabled={isSending}>
          <Icon name="plus" size={17} />
          <span>New conversation</span>
        </button>

        <div className="sidebar-heading">EXPLORE TOPICS</div>
        <nav className="topic-list" aria-label="Suggested support topics">
          {suggestedQuestions.map((item) => (
            <button
              className="topic-button"
              key={item.label}
              onClick={() => askSuggestedQuestion(item.question)}
              type="button"
              disabled={isSending}
            >
              <span className="topic-icon"><Icon name={item.icon} size={17} /></span>
              <span>{item.label}</span>
              <Icon name="arrow" size={14} />
            </button>
          ))}
        </nav>

        <div className="sidebar-spacer" />

        <div className="source-note">
          <span className="source-note-icon"><Icon name="security" size={17} /></span>
          <div>
            <strong>Document-grounded answers</strong>
            <p>Uses FinBase product and policy documents.</p>
          </div>
        </div>

        <div className="sidebar-footer">
          <span className="support-avatar"><BrandMark small /></span>
          <span><strong>FinBase Support</strong><small>Customer support assistant</small></span>
        </div>
      </aside>

      <section className="chat-panel glass-panel" aria-label="FinBase customer support chat">
        <header className="chat-header">
          <div className="assistant-identity">
            <span className="assistant-avatar"><BrandMark small /></span>
            <div>
              <div className="assistant-title">FinBase assistant</div>
              <div className="assistant-status">AI-powered banking support</div>
            </div>
          </div>
          <div className="header-actions">
            <button className="header-new-chat" onClick={resetConversation} type="button" disabled={isSending} aria-label="Start a new conversation">
              <Icon name="plus" size={17} />
              <span>New chat</span>
            </button>
            <div className="header-badge"><Icon name="info" size={15} /> Product &amp; policy support</div>
          </div>
        </header>

        <div className="conversation" aria-live="polite">
          {messages.length === 0 ? (
            <div className="welcome-state">
              <div className="welcome-eyebrow"><Icon name="sparkle" size={15} /> YOUR FINANCIAL LIFE, SIMPLIFIED</div>
              <h1>How can we help<br /><span>you today?</span></h1>
              <p className="welcome-copy">
                Ask a question about your FinBase products. We’ll find a clear answer in our official documents.
              </p>
              <div className="suggestions-heading">A GOOD PLACE TO START</div>
              <div className="suggestion-grid">
                {suggestedQuestions.map((item) => (
                  <button
                    className="suggestion-card"
                    key={item.label}
                    onClick={() => askSuggestedQuestion(item.question)}
                    type="button"
                    disabled={isSending}
                  >
                    <span className="suggestion-icon"><Icon name={item.icon} size={19} /></span>
                    <span className="suggestion-text">
                      <strong>{item.label}</strong>
                      <small>{item.question}</small>
                    </span>
                    <span className="suggestion-arrow"><Icon name="arrow" size={15} /></span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message) => (
                <article className={`message message--${message.role}`} key={message.id}>
                  {message.role === 'assistant' && (
                    <span className="message-avatar"><BrandMark small /></span>
                  )}
                  <div className="message-content">
                    <div className="message-author">{message.role === 'assistant' ? 'FinBase assistant' : 'You'}</div>
                    <div className="message-bubble">
                      {message.role === 'assistant' ? <ReactMarkdown>{message.content}</ReactMarkdown> : message.content}
                    </div>
                  </div>
                </article>
              ))}
              {isSending && (
                <div className="message message--assistant">
                  <span className="message-avatar"><BrandMark small /></span>
                  <div className="message-content">
                    <div className="message-author">FinBase assistant</div>
                    <div className="message-bubble typing-bubble" role="status" aria-label="FinBase is preparing an answer">
                      <span /><span /><span />
                    </div>
                  </div>
                </div>
              )}
              <div ref={conversationEnd} />
            </div>
          )}
        </div>

        <div className="composer-area">
          {error && <div className="error-banner" role="alert"><Icon name="info" size={17} />{error}</div>}
          <form className="composer" onSubmit={submit}>
            <label className="sr-only" htmlFor="chat-message">Your message</label>
            <textarea
              id="chat-message"
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask anything about your FinBase account..."
              rows={1}
              value={draft}
              disabled={isSending}
            />
            <button
              className="send-button"
              disabled={!draft.trim() || isSending}
              type="submit"
              aria-label="Send message"
            >
              <Icon name="send" size={18} />
            </button>
          </form>
          <div className="composer-hint">
            <span><Icon name="sparkle" size={13} /> Sources included where available</span>
            <span>Enter to send <i /> Shift + Enter for a new line</span>
          </div>
        </div>
      </section>
    </main>
  )
}

export default App
