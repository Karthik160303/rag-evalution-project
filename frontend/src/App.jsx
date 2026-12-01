
import { useState } from 'react'
import './App.css'
import { sendQuestion } from './services/api'

function App() {
  const [activePage, setActivePage] = useState('chat')
  const [question, setQuestion] = useState('')
  const [loading, setLoading] = useState(false)
  const [sources, setSources] = useState([])

  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      text: 'Hello! I am your RAG assistant. Ask me a question about your uploaded documents.',
    },
  ])

  const handleSend = async (event) => {
    event.preventDefault()

    const query = question.trim()

    if (!query || loading) return

    // Display the user's question immediately.
    setMessages((previousMessages) => [
      ...previousMessages,
      {
        role: 'user',
        text: query,
      },
    ])

    setQuestion('')
    setSources([])
    setLoading(true)

    try {
      // Send the question to the FastAPI backend.
      const result = await sendQuestion(query, 5)

      // Display the actual answer from the RAG pipeline.
      setMessages((previousMessages) => [
        ...previousMessages,
        {
          role: 'assistant',
          text: result.answer,
        },
      ])

      // Store retrieved document chunks.
      setSources(result.sources || [])
    } catch (error) {
      // Display an error if the API request fails.
      setMessages((previousMessages) => [
        ...previousMessages,
        {
          role: 'assistant',
          text: `Error: ${error.message}`,
        },
      ])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app-container">

      {/* Sidebar */}
      <aside className="sidebar">

        <div className="brand">
          <div className="brand-icon">R</div>
          <div>
            <h2>RAG Studio</h2>
            <span>Document Intelligence</span>
          </div>
        </div>

        <div className="sidebar-section">
          <p className="section-label">WORKSPACE</p>

          <button
            className={`nav-item ${activePage === 'chat' ? 'active' : ''}`}
            onClick={() => setActivePage('chat')}
          >
            <span>◉</span> Chat Assistant
          </button>

          <button
            className={`nav-item ${activePage === 'evaluation' ? 'active' : ''}`}
            onClick={() => setActivePage('evaluation')}
          >
            <span>▥</span> Evaluation
          </button>
        </div>

        <div className="sidebar-bottom">
          <div className="status-indicator"></div>
          <div>
            <strong>API integration</strong>
            <small>Local FastAPI backend</small>
          </div>
        </div>

      </aside>

      {/* Main content */}
      <main className="main-content">

        <header className="topbar">
          <div>
            <p className="breadcrumb">Workspace / {activePage}</p>
            <h1>
              {activePage === 'chat'
                ? 'Chat Assistant'
                : 'Evaluation Dashboard'}
            </h1>
          </div>

          <div className="topbar-right">
            <span className="environment-label">LOCAL DEVELOPMENT</span>
            <div className="avatar">R</div>
          </div>
        </header>

        {activePage === 'chat' ? (

          <div className="workspace-grid">

            {/* Chat section */}
            <section className="chat-panel">

              <div className="chat-heading">
                <div>
                  <h2>Document Assistant</h2>
                  <p>Ask questions and explore your documents.</p>
                </div>
                <span className="demo-badge">LIVE API</span>
              </div>

              <div className="messages">

                {messages.map((message, index) => (
                  <div
                    key={index}
                    className={`message-row ${message.role}`}
                  >
                    <div className="message-avatar">
                      {message.role === 'assistant' ? 'AI' : 'YOU'}
                    </div>

                    <div className="message-content">
                      <strong>
                        {message.role === 'assistant'
                          ? 'RAG Assistant'
                          : 'You'}
                      </strong>
                      <p>{message.text}</p>
                    </div>
                  </div>
                ))}

                {loading && (
                  <div className="message-row assistant">
                    <div className="message-avatar">AI</div>
                    <div className="message-content">
                      <strong>RAG Assistant</strong>
                      <p>Searching documents and generating an answer...</p>
                    </div>
                  </div>
                )}

              </div>

              <form className="chat-form" onSubmit={handleSend}>
                <textarea
                  value={question}
                  onChange={(event) => setQuestion(event.target.value)}
                  placeholder="Ask a question about your documents..."
                  rows="2"
                  disabled={loading}
                />

                <div className="input-footer">
                  <span>
                    {loading
                      ? 'Generating your answer...'
                      : 'Enter your question to get started'}
                  </span>

                  <button
                    type="submit"
                    disabled={!question.trim() || loading}
                  >
                    {loading ? 'Thinking...' : 'Send →'}
                  </button>
                </div>
              </form>

            </section>

            {/* Sources section */}
            <aside className="sources-panel">

              <div className="sources-heading">
                <h2>Retrieved Sources</h2>
                <span>{sources.length}</span>
              </div>

              {sources.length === 0 ? (

                <div className="empty-sources">
                  <div className="empty-icon">▤</div>
                  <h3>No sources yet</h3>
                  <p>
                    Retrieved document chunks will appear here
                    after you ask a question.
                  </p>
                </div>

              ) : (

                <div className="sources-list">
                  {sources.map((source, index) => (
                    <div
                      className="source-card"
                      key={`${source.chunk_id}-${index}`}
                    >
                      <h3>Source {index + 1}</h3>

                      <p>
                        <strong>Document:</strong> {source.source}
                      </p>

                      <p>
                        <strong>Page:</strong> {source.page_number}
                      </p>

                      <p>
                        <strong>Relevance score:</strong>{' '}
                        {typeof source.score === 'number'
                          ? source.score.toFixed(3)
                          : 'N/A'}
                      </p>

                      <p className="source-text">
                        {source.text}
                      </p>
                    </div>
                  ))}
                </div>

              )}

              <div className="source-info">
                <strong>How retrieval works</strong>
                <p>
                  Your question is converted into an embedding.
                  Qdrant retrieves relevant document chunks, which
                  are passed to Ollama to generate an answer.
                </p>
              </div>

            </aside>

          </div>

        ) : (

          <section className="evaluation-page">
            <div className="evaluation-intro">
              <h2>Evaluation Overview</h2>
              <p>
                Performance metrics from your RAG evaluation pipeline.
              </p>
            </div>

            <div className="metric-grid">
              <div className="metric-card">
                <span>Precision@K</span>
                <h2>0.4667</h2>
                <small>Previous evaluation result</small>
              </div>

              <div className="metric-card">
                <span>Recall@K</span>
                <h2>1.0000</h2>
                <small>Previous evaluation result</small>
              </div>

              <div className="metric-card">
                <span>Faithfulness</span>
                <h2>0.9000</h2>
                <small>Previous evaluation result</small>
              </div>

              <div className="metric-card">
                <span>Answer Relevancy</span>
                <h2>0.9000</h2>
                <small>Previous evaluation result</small>
              </div>
            </div>

            <div className="evaluation-note">
              <strong>Sample evaluation data</strong>
              <p>
                These values are from your earlier evaluation run.
                Later, we'll load the latest results directly from
                your Python backend.
              </p>
            </div>
          </section>

        )}

      </main>
    </div>
  )
}

export default App

