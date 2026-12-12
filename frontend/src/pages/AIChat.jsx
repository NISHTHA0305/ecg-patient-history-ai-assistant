
import { useEffect, useRef, useState } from 'react'
import { MessageCircle, Send, Plus, Sparkles, UserRound } from 'lucide-react'
import { getPatients } from '../api/patients'
import { sendChatMessage } from '../api/chat'
import { asArray, patientId, patientName } from '../utils/data'
import { usePatient } from '../context/PatientContext'
import ChatMessage from '../components/ChatMessage'
import LoadingSpinner from '../components/LoadingSpinner'
import EmptyState from '../components/EmptyState'

const suggestions = [
  'Summarize this patient’s ECG history.',
  'What was the latest ECG prediction?',
  'Compare the latest two ECG records.',
  'What clinical notes are available?',
  'What was the probability of the latest prediction?'
]

export default function AIChat() {
  const {
    selectedPatient,
    setSelectedPatient,
    chatSession,
    setChatSession,
    messages,
    setMessages
  } = usePatient()

  const [patients, setPatients] = useState([])
  const [patient, setPatient] = useState(
    selectedPatient ? patientId(selectedPatient) : ''
  )
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [fetching, setFetching] = useState(true)
  const [error, setError] = useState('')

  const endRef = useRef(null)

  useEffect(() => {
    getPatients()
      .then(raw => setPatients(asArray(raw)))
      .catch(e => setError(e.userMessage || 'Could not load patient list.'))
      .finally(() => setFetching(false))
  }, [])

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  const startNew = () => {
    setChatSession(null)
    setMessages([])
    setError('')
  }

  const choosePatient = id => {
    setPatient(id)

    const p = patients.find(x => patientId(x) === id)
    setSelectedPatient(p || null)

    if (chatSession && chatSession.patientId !== id) {
      startNew()
    }
  }

  const send = async text => {
    const question = (text ?? input).trim()

    if (!question || loading) return

    if (!patient) {
      setError('Select a patient before starting a conversation.')
      return
    }

    setError('')
    setInput('')

    setMessages(prev => [
      ...prev,
      { role: 'user', content: question }
    ])

    setLoading(true)

    try {
      const data = await sendChatMessage({
        patientId: patient,
        sessionId: chatSession?.sessionId,
        question
      })

      if (data?.status && data.status !== 'success') {
        throw new Error(
          data.message || 'The assistant could not complete the request.'
        )
      }

      const sid = data.session_id || chatSession?.sessionId

      if (sid) {
        setChatSession({
          sessionId: sid,
          patientId: patient
        })
      }

      setMessages(prev => [
        ...prev,
        {
          role: 'assistant',
          content: data.response || data.answer ||
            'The backend returned no response text.'
        }
      ])
    } catch (e) {
      setError(e.userMessage || e.message || 'Message could not be sent.')

      setMessages(prev => [
        ...prev,
        {
          role: 'assistant',
          content: 'I could not retrieve a response. Please review the error above and try again.'
        }
      ])
    } finally {
      setLoading(false)
    }
  }

  const activePatient =
    patients.find(p => patientId(p) === patient) || selectedPatient

  return (
    <div className="chat-page">
      <section className="panel chat-panel">
        <div className="chat-header">
          <div className="chat-title">
            <div className="chat-title-icon">
              <Sparkles size={19} />
            </div>
            <div>
              <h3>Patient AI Assistant</h3>
              <p>Connected to your existing Gemini-powered backend agent</p>
            </div>
          </div>

          <button
            className="btn btn-outline btn-small"
            onClick={startNew}
          >
            <Plus size={15} /> New chat
          </button>
        </div>

        <div className="chat-controls">
          <label>Patient context</label>

          {fetching ? (
            <LoadingSpinner />
          ) : (
            <select
              className="field-control"
              value={patient}
              onChange={e => choosePatient(e.target.value)}
            >
              <option value="">Select patient to begin</option>
              {patients.map((p, i) => (
                <option key={patientId(p) || i} value={patientId(p)}>
                  {patientName(p)} · {patientId(p)}
                </option>
              ))}
            </select>
          )}

          {activePatient && (
            <span className="context-chip">
              <UserRound size={13} />
              Context: {patientName(activePatient)} ({patientId(activePatient)})
            </span>
          )}

          {chatSession && (
            <span className="session-chip">Session active</span>
          )}
        </div>

        <div className="chat-body">
          {messages.length === 0 ? (
            <div className="chat-welcome">
              <div className="welcome-icon">
                <MessageCircle size={24} />
              </div>

              <h2>How can I help with this patient?</h2>

              <p>
                Ask questions about ECG history and clinical notes.
                Answers are retrieved from the connected backend agent.
              </p>

              <div className="suggestion-grid">
                {suggestions.map(s => (
                  <button
                    key={s}
                    onClick={() => send(s)}
                    disabled={!patient || loading}
                  >
                    {s}<span>↗</span>
                  </button>
                ))}
              </div>

              {!patient && (
                <small>Select a patient above to enable suggested questions.</small>
              )}
            </div>
          ) : (
            <div className="message-list">
              {messages.map((m, i) => (
                <ChatMessage
                  key={i}
                  role={m.role}
                  content={m.content}
                />
              ))}

              {loading && (
                <div className="typing">
                  <span /><span /><span />
                  Assistant is thinking…
                </div>
              )}

              <div ref={endRef} />
            </div>
          )}
        </div>

        {error && (
          <div className="alert error chat-error">{error}</div>
        )}

        <form
          className="chat-compose"
          onSubmit={e => {
            e.preventDefault()
            send()
          }}
        >
          <input
            value={input}
            onChange={e => setInput(e.target.value)}
            placeholder={
              patient
                ? 'Ask a question about this patient…'
                : 'Select a patient to start'
            }
            disabled={!patient || loading}
          />

          <button
            className="send-button"
            type="submit"
            disabled={!patient || !input.trim() || loading}
          >
            <Send size={17} />
          </button>
        </form>

        <div className="chat-disclaimer">
          AI-generated responses are based on backend retrieval and should be reviewed by a qualified clinician.
        </div>
      </section>
    </div>
  )
}
