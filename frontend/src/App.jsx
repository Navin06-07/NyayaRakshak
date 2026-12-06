import React, { useEffect, useRef, useState } from 'react'
import { marked } from 'marked'
import './App.css'
import {
  NyayRakshakLogo,
  PlusIcon,
  MessageSquareIcon,
  SendIcon,
  TrashIcon,
  CopyIcon,
  CheckIcon,
  ChevronDownIcon,
  ChevronRightIcon,
  SidebarIcon,
  BookOpenIcon,
} from './icons'

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

marked.setOptions({
  gfm: true,
  breaks: true,
})

// ===================== AUTH PAGE =====================
function AuthPage({ onLogin }) {
  const [mode, setMode] = useState('login') // 'login' | 'signup'
  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')
    setLoading(true)
    try {
      if (mode === 'signup') {
        const res = await fetch(`${API_URL}/auth/register`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name, email, password }),
        })
        const data = await res.json()
        if (!res.ok) throw new Error(data.detail || 'Registration failed')
        onLogin(data.user)
      } else {
        const res = await fetch(`${API_URL}/auth/login`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ email, password }),
        })
        const data = await res.json()
        if (!res.ok) throw new Error(data.detail || 'Login failed')
        onLogin(data.user)
      }
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="auth-overlay">
      <div className="auth-card">
        <div className="auth-logo">
          <NyayRakshakLogo size={36} />
        </div>
        <h1 className="auth-title">NyayaRakshak</h1>
        <p className="auth-subtitle">AI Legal Assistant · BNS 2023</p>

        <div className="auth-tabs">
          <button
            id="auth-tab-login"
            type="button"
            className={`auth-tab ${mode === 'login' ? 'active' : ''}`}
            onClick={() => { setMode('login'); setError('') }}
          >
            Login
          </button>
          <button
            id="auth-tab-signup"
            type="button"
            className={`auth-tab ${mode === 'signup' ? 'active' : ''}`}
            onClick={() => { setMode('signup'); setError('') }}
          >
            Sign Up
          </button>
        </div>

        <form className="auth-form" onSubmit={handleSubmit}>
          {mode === 'signup' && (
            <div className="auth-field">
              <label htmlFor="auth-name">Full Name</label>
              <input
                id="auth-name"
                type="text"
                placeholder="Arjun Sharma"
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
                autoComplete="name"
              />
            </div>
          )}
          <div className="auth-field">
            <label htmlFor="auth-email">Email</label>
            <input
              id="auth-email"
              type="email"
              placeholder="you@example.com"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
              autoComplete="email"
            />
          </div>
          <div className="auth-field">
            <label htmlFor="auth-password">Password</label>
            <input
              id="auth-password"
              type="password"
              placeholder={mode === 'signup' ? 'Min. 6 characters' : '••••••••'}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
              autoComplete={mode === 'signup' ? 'new-password' : 'current-password'}
            />
          </div>

          {error && <div className="auth-error">{error}</div>}

          <button
            id="auth-submit-btn"
            type="submit"
            className="auth-submit"
            disabled={loading}
          >
            {loading ? 'Please wait…' : mode === 'login' ? 'Login' : 'Create Account'}
          </button>
        </form>

        <p className="auth-switch">
          {mode === 'login' ? "Don't have an account? " : 'Already have an account? '}
          <button
            type="button"
            className="auth-switch-link"
            onClick={() => { setMode(mode === 'login' ? 'signup' : 'login'); setError('') }}
          >
            {mode === 'login' ? 'Sign Up' : 'Login'}
          </button>
        </p>
      </div>
    </div>
  )
}

// ===================== MAIN APP =====================
function App() {
  const [user, setUser] = useState(() => {
    try { return JSON.parse(localStorage.getItem('nyay_user')) } catch { return null }
  })
  const [sessions, setSessions] = useState([])
  const [currentSessionId, setCurrentSessionId] = useState('')
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [isSidebarOpen, setIsSidebarOpen] = useState(true)
  const [copiedIdx, setCopiedIdx] = useState(null)
  const [expandedCitations, setExpandedCitations] = useState({})
  const [chromaStats, setChromaStats] = useState({ total_vector_chunks: 430 })

  const feedRef = useRef(null)
  const textareaRef = useRef(null)

  const handleLogin = (userData) => {
    localStorage.setItem('nyay_user', JSON.stringify(userData))
    setUser(userData)
  }

  const handleLogout = () => {
    localStorage.removeItem('nyay_user')
    setUser(null)
    setSessions([])
    setMessages([])
    setCurrentSessionId('')
  }

  // Initialize sessions and status on load
  useEffect(() => {
    if (user) initApp()
  }, [user])

  // Auto-scroll on new messages
  useEffect(() => {
    feedRef.current?.scrollTo({ top: feedRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages, isLoading])

  // Auto-adjust textarea height
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 180)}px`
    }
  }, [input])

  const initApp = async () => {
    await fetchStats()
    await loadSessions()
  }

  const fetchStats = async () => {
    try {
      const res = await fetch(`${API_URL}/indexing-status`)
      if (res.ok) {
        const data = await res.json()
        setChromaStats(data)
      }
    } catch {
      // Backend starting up
    }
  }

  const loadSessions = async () => {
    try {
      const res = await fetch(`${API_URL}/sessions`)
      if (res.ok) {
        const data = await res.json()
        setSessions(data)
        if (data.length > 0) {
          selectSession(data[0].id)
        } else {
          startNewChat()
        }
      }
    } catch {
      startNewChat()
    }
  }

  const selectSession = async (sessionId) => {
    setCurrentSessionId(sessionId)
    setIsLoading(true)
    setExpandedCitations({})
    try {
      const res = await fetch(`${API_URL}/sessions/${sessionId}/messages`)
      if (res.ok) {
        const data = await res.json()
        setMessages(data)
      }
    } catch {
      setMessages([])
    } finally {
      setIsLoading(false)
    }
  }

  const startNewChat = async () => {
    try {
      const res = await fetch(`${API_URL}/new-chat`, { method: 'POST' })
      if (res.ok) {
        const data = await res.json()
        setCurrentSessionId(data.session_id)
        setMessages([])
        setInput('')
        setExpandedCitations({})
      }
    } catch {
      const fallbackId = 'sess_' + Math.random().toString(36).substring(2, 9)
      setCurrentSessionId(fallbackId)
      setMessages([])
    }
  }

  const handleDeleteSession = async (e, sessionId) => {
    e.stopPropagation()
    try {
      await fetch(`${API_URL}/sessions/${sessionId}`, { method: 'DELETE' })
      const updated = sessions.filter((s) => s.id !== sessionId)
      setSessions(updated)
      if (currentSessionId === sessionId) {
        if (updated.length > 0) {
          selectSession(updated[0].id)
        } else {
          startNewChat()
        }
      }
    } catch {
      // Error handling
    }
  }

  const handleSendMessage = async () => {
    const textToSend = input.trim()
    if (!textToSend || !currentSessionId || isLoading) return

    const userMessage = { role: 'user', content: textToSend }
    const nextMessages = [...messages, userMessage]
    setMessages(nextMessages)
    setInput('')
    setIsLoading(true)

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: currentSessionId,
          message: textToSend,
          history: nextMessages.map((m) => ({ role: m.role, content: m.content })),
        }),
      })

      if (!response.ok) {
        throw new Error(`Server error ${response.status}`)
      }

      const data = await response.json()
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: data.reply,
          citations: data.citations || [],
        },
      ])

      // Refresh sessions list so new title appears in sidebar
      const sessRes = await fetch(`${API_URL}/sessions`)
      if (sessRes.ok) {
        const sessData = await sessRes.json()
        setSessions(sessData)
      }
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `An error occurred while analyzing the legal corpus: ${err.message}. Please check if the backend is running.`,
          citations: [],
        },
      ])
    } finally {
      setIsLoading(false)
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSendMessage()
    }
  }

  const copyMessage = (text, idx) => {
    navigator.clipboard.writeText(text)
    setCopiedIdx(idx)
    setTimeout(() => setCopiedIdx(null), 2000)
  }

  const toggleCitation = (idx) => {
    setExpandedCitations((prev) => ({ ...prev, [idx]: !prev[idx] }))
  }

  // Show auth page if not logged in
  if (!user) return <AuthPage onLogin={handleLogin} />

  return (
    <div className="chatgpt-layout">
      {/* ================= CHATGPT SIDEBAR ================= */}
      <aside className={`sidebar ${!isSidebarOpen ? 'collapsed' : ''}`}>
        <div className="sidebar-header">
          <div className="sidebar-brand">
            <NyayRakshakLogo size={24} />
            <span className="brand-text">NyayaRakshak</span>
          </div>
          <button
            type="button"
            className="new-chat-action"
            onClick={startNewChat}
            title="New Chat"
          >
            <PlusIcon size={16} />
          </button>
        </div>

        <button type="button" className="new-chat-bar" onClick={startNewChat}>
          <PlusIcon size={16} />
          <span>New consultation</span>
        </button>

        {/* History Sessions List */}
        <div className="history-section">
          <div className="history-label">Recent Consultations</div>

          {sessions.length === 0 ? (
            <div className="empty-history-text">No previous consultations</div>
          ) : (
            sessions.map((sess) => (
              <div
                key={sess.id}
                className={`history-item ${sess.id === currentSessionId ? 'active' : ''}`}
                onClick={() => selectSession(sess.id)}
              >
                <div className="history-item-left">
                  <MessageSquareIcon size={15} />
                  <span className="history-title" title={sess.title}>
                    {sess.title}
                  </span>
                </div>
                <button
                  type="button"
                  className="history-delete-btn"
                  onClick={(e) => handleDeleteSession(e, sess.id)}
                  title="Delete chat"
                >
                  <TrashIcon size={13} />
                </button>
              </div>
            ))
          )}
        </div>

        {/* Sidebar Footer — user info + logout */}
        <div className="sidebar-footer">
          <div className="chroma-indicator">
            <span className="chroma-pulse-badge">
              <span className="green-dot"></span>
              ChromaDB RAG
            </span>
            <span>{chromaStats.total_vector_chunks ?? 430} Chunks</span>
          </div>
          <div className="sidebar-user-row">
            <div className="sidebar-user-info">
              <div className="sidebar-user-avatar">{user.name.charAt(0).toUpperCase()}</div>
              <span className="sidebar-user-name" title={user.email}>{user.name}</span>
            </div>
            <button
              id="logout-btn"
              type="button"
              className="logout-btn"
              onClick={handleLogout}
              title="Logout"
            >
              ⏏
            </button>
          </div>
        </div>
      </aside>

      {/* ================= MAIN CHAT AREA ================= */}
      <main className="main-chat">
        {/* Top Header */}
        <header className="top-header">
          <div className="header-left">
            <button
              type="button"
              className="sidebar-toggle-btn"
              onClick={() => setIsSidebarOpen(!isSidebarOpen)}
              title="Toggle sidebar"
            >
              <SidebarIcon size={18} />
            </button>
            <div className="header-model-title">
              <span>NyayaRakshak</span>
              <span className="header-version-pill">BNS 2023</span>
            </div>
          </div>
        </header>

        {/* Messages Scroll Area */}
        <div className="chat-scroll-area" ref={feedRef}>
          {messages.length === 0 ? (
            /* Clean Empty Hero State */
            <div className="chat-empty-hero">
              <div className="empty-logo-wrapper">
                <NyayRakshakLogo size={32} />
              </div>
              <h1 className="empty-title">What legal question can I help with today?</h1>
              <p className="empty-subtitle">
                Comprehensive legal analysis powered by Bharatiya Nyaya Sanhita (BNS 2023), IPC mapping, bail guidelines, and Supreme Court rulings.
              </p>
            </div>
          ) : (
            <div className="chat-content-container">
              {messages.map((msg, idx) => (
                <div key={idx} className={`message-entry ${msg.role}`}>
                  {msg.role === 'user' ? (
                    <div className="user-bubble">{msg.content}</div>
                  ) : (
                    <div className="assistant-message-block">
                      <div className="assistant-avatar">
                        <NyayRakshakLogo size={18} />
                      </div>
                      <div className="assistant-body">
                        <div
                          className="markdown-body"
                          dangerouslySetInnerHTML={{ __html: marked.parse(msg.content) }}
                        />

                        {/* Citations Pill Accordion */}
                        {msg.citations && msg.citations.length > 0 && (
                          <div className="citations-wrapper">
                            <button
                              type="button"
                              className="citations-toggle"
                              onClick={() => toggleCitation(idx)}
                            >
                              <BookOpenIcon size={13} />
                              <span>
                                {expandedCitations[idx] ? 'Hide Legal Sources' : `View ${msg.citations.length} Verified Sources`}
                              </span>
                              {expandedCitations[idx] ? (
                                <ChevronDownIcon size={12} />
                              ) : (
                                <ChevronRightIcon size={12} />
                              )}
                            </button>

                            {expandedCitations[idx] && (
                              <div className="citations-drawer">
                                {msg.citations.map((cit, cIdx) => (
                                  <div key={cIdx} className="citation-card">
                                    <div className="citation-meta">
                                      <span>{cit.source} • Page {cit.page}</span>
                                      <span className="citation-type">{cit.law_type}</span>
                                    </div>
                                    <div className="citation-text">
                                      "{cit.snippet}"
                                    </div>
                                  </div>
                                ))}
                              </div>
                            )}
                          </div>
                        )}

                        <div className="message-actions">
                          <button
                            type="button"
                            className="action-btn"
                            onClick={() => copyMessage(msg.content, idx)}
                          >
                            {copiedIdx === idx ? <CheckIcon size={13} /> : <CopyIcon size={13} />}
                            <span>{copiedIdx === idx ? 'Copied' : 'Copy'}</span>
                          </button>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              ))}

              {isLoading && (
                <div className="message-entry assistant">
                  <div className="assistant-message-block">
                    <div className="assistant-avatar">
                      <NyayRakshakLogo size={18} />
                    </div>
                    <div className="typing-row">
                      <div className="typing-bubbles">
                        <div className="typing-dot"></div>
                        <div className="typing-dot"></div>
                        <div className="typing-dot"></div>
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Floating Bottom Composer */}
        <div className="composer-dock">
          <div className="composer-capsule">
            <textarea
              ref={textareaRef}
              className="composer-textarea"
              placeholder="Ask any legal question (e.g. 'I fought with my neighbour and broke his head...')"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              rows={1}
            />
            <button
              type="button"
              className="send-action-btn"
              onClick={handleSendMessage}
              disabled={isLoading || !input.trim()}
              title="Send message"
            >
              <SendIcon size={15} />
            </button>
          </div>
          <div className="composer-disclaimer">
            NyayaRakshak provides statutory awareness under BNS 2023 & IPC. Always verify with a legal practitioner.
          </div>
        </div>
      </main>
    </div>
  )
}

export default App
