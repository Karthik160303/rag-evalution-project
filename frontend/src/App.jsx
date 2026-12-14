
import { useState, useEffect } from 'react'
import './App.css'

import {
  sendQuestion,
  getDocuments,
  uploadDocument
} from './services/api'

function App() {
  const [activePage, setActivePage] = useState('chat')

  const [question, setQuestion] = useState('')
  const [loading, setLoading] = useState(false)

  const [sources, setSources] = useState([])

  // Document management states
  const [documents, setDocuments] = useState([])
  const [selectedDocumentId, setSelectedDocumentId] = useState('')
  const [uploading, setUploading] = useState(false)
  const [uploadStatus, setUploadStatus] = useState('')

  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      text: 'Hello! I am your RAG assistant. Ask me a question about your uploaded documents.',
    },
  ])

  // Fetch uploaded documents
  const fetchDocuments = async () => {
    try {
      const result = await getDocuments()
      setDocuments(result.documents || [])
    } catch (error) {
      console.error('Failed to load documents:', error)
    }
  }

  // Load documents when the component starts
  useEffect(() => {
    fetchDocuments()
  }, [])

  // Upload PDF
  const handleUpload = async (event) => {
    const file = event.target.files?.[0]

    if (!file) return

    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setUploadStatus('Please select a PDF file.')
      event.target.value = ''
      return
    }

    setUploading(true)
    setUploadStatus('Uploading and indexing PDF...')

    try {
      let result = await uploadDocument(file)

      // Handle exact duplicate
      if (result.status === 'duplicate') {
        setUploadStatus(
          'This PDF already exists. No duplicate was created.'
        )
        return
      }

      // Handle same filename with different content
      if (result.status === 'confirmation_required') {
        const suggestedName =
          result.suggested_filename || 'a new filename'

        const confirmed = window.confirm(
          `A document with this filename already exists.\n\n` +
          `Do you want to save this PDF as ${suggestedName}?`
        )

        if (!confirmed) {
          setUploadStatus('Upload cancelled. Existing document preserved.')
          return
        }

        result = await uploadDocument(file, true)
      }

      if (result.status === 'success') {
        setUploadStatus(
          `Successfully uploaded ${result.document.filename}. ` +
          `${result.pages_extracted} pages extracted and ` +
          `${result.chunks_indexed} chunks indexed.`
        )

        // Refresh the document list
        await fetchDocuments()
      } else {
        setUploadStatus(
          result.message || 'Upload completed with an unexpected response.'
        )
      }

    } catch (error) {
      setUploadStatus(`Upload failed: ${error.message}`)
    } finally {
      setUploading(false)
      event.target.value = ''
    }
  }

  // Send question to RAG backend
  const handleSend = async (event) => {
    event.preventDefault()

    const query = question.trim()

    if (!query || loading) return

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
      const result = await sendQuestion(
        query,
        5,
        selectedDocumentId || null
      )

      setMessages((previousMessages) => [
        ...previousMessages,
        {
          role: 'assistant',
          text: result.answer,
        },
      ])

      setSources(result.sources || [])

    } catch (error) {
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

              {/* PDF Upload section */}
              <div className="document-upload-section">

                <h3>Upload Documents</h3>

                <p>
                  Select a PDF to add it to your RAG knowledge base.
                </p>

                <input
                  type="file"
                  accept=".pdf,application/pdf"
                  onChange={handleUpload}
                  disabled={uploading}
                />

                {uploadStatus && (
                  <p className="upload-status">
                    {uploadStatus}
                  </p>
                )}

              </div>

              {/* Document selection */}
              <div className="document-selector">

                <label htmlFor="document-select">
                  Search in:
                </label>

                <select
                  id="document-select"
                  value={selectedDocumentId}
                  onChange={(event) =>
                    setSelectedDocumentId(event.target.value)
                  }
                >
                  <option value="">
                    All Documents
                  </option>

                  {documents.map((document) => (
                    <option
                      key={document.document_id}
                      value={document.document_id}
                    >
                      {document.filename}
                    </option>
                  ))}
                </select>

                <button
                  type="button"
                  onClick={fetchDocuments}
                >
                  Refresh
                </button>

                <span>
                  {documents.length} document(s)
                </span>

              </div>

              {/* Chat messages */}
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
                      <p>
                        Searching documents and generating an answer...
                      </p>
                    </div>
                  </div>
                )}

              </div>

              {/* Question input */}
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

            {/* Retrieved sources */}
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

                      <details>
                        <summary>View retrieved text</summary>

                        <p className="source-text">
                          {source.text}
                        </p>
                      </details>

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

          /* Evaluation Dashboard */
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
