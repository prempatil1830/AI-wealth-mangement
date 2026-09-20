import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { FileText, Upload, Trash2, CheckCircle, AlertCircle, Loader2, Search } from 'lucide-react';

export default function Documents({ user }) {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [status, setStatus] = useState({ type: '', text: '' });
  const [searchQuery, setSearchQuery] = useState('');

  // Q&A feature state
  const [qaInput, setQaInput] = useState('');
  const [qaLoading, setQaLoading] = useState(false);
  const [qaResult, setQaResult] = useState(null);

  useEffect(() => {
    fetchDocuments();
  }, []);

  const fetchDocuments = async () => {
    try {
      const res = await axios.get('/rag/documents');
      // The backend returns { documents: [...], count: ... }
      setDocuments(res.data.documents || []);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setUploading(true);
    setStatus({ type: 'info', text: 'Processing and embedding document...' });

    const formData = new FormData();
    formData.append('file', file);

    try {
      await axios.post('/rag/ingest/file', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      setStatus({ type: 'success', text: 'Document ingested successfully!' });
      fetchDocuments();
      setTimeout(() => setStatus({ type: '', text: '' }), 3000);
    } catch (err) {
      setStatus({ type: 'error', text: err.response?.data?.detail || 'Failed to ingest document.' });
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (source) => {
    if (!window.confirm(`Are you sure you want to remove "${source}"?`)) return;
    
    try {
      await axios.delete(`/rag/documents/${encodeURIComponent(source)}`);
      fetchDocuments();
    } catch (err) {
      alert('Failed to delete document.');
    }
  };

  const filteredDocs = Array.isArray(documents) ? documents.filter(doc => 
    doc.toLowerCase().includes(searchQuery.toLowerCase())
  ) : [];

  const handleAsk = async (e) => {
    e.preventDefault();
    if (!qaInput.trim() || qaLoading) return;
    setQaLoading(true);
    setQaResult(null);
    try {
      const res = await axios.post('/rag/query', {
        question: qaInput.trim()
      });
      setQaResult(res.data);
    } catch (err) {
      setQaResult({ error: 'Failed to retrieve answer. Please make sure documents are uploaded.' });
    } finally {
      setQaLoading(false);
    }
  };

  if (loading) {
    return <div className="loader-wrapper"><div className="spinner"></div></div>;
  }

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
        <h2 style={{ fontSize: '1.5rem', fontWeight: 500 }}>Knowledge Base</h2>
        <div style={{ display: 'flex', gap: '12px' }}>
          <div style={{ position: 'relative' }}>
            <Search size={18} style={{ position: 'absolute', left: 12, top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }} />
            <input 
              type="text" 
              placeholder="Search docs..." 
              value={searchQuery}
              onChange={e => setSearchQuery(e.target.value)}
              style={{ width: '250px', paddingLeft: '40px' }}
            />
          </div>
          <button className="btn btn-primary" onClick={() => document.getElementById('doc-upload').click()} disabled={uploading}>
            {uploading ? <Loader2 className="spinning" size={18} /> : <Upload size={18} />}
            Upload All Types
          </button>
          <input id="doc-upload" type="file" style={{ display: 'none' }} onChange={handleFileUpload} />
        </div>
      </div>

      {status.text && (
        <div className={`toast ${status.type === 'success' ? 'success' : status.type === 'error' ? 'error' : ''}`} style={{ marginBottom: '24px' }}>
          {status.type === 'success' ? <CheckCircle size={20} /> : <AlertCircle size={20} />}
          {status.text}
        </div>
      )}

      <div className="card" style={{ padding: 0 }}>
        <table style={{ width: '100%', borderCollapse: 'collapse' }}>
          <thead>
            <tr style={{ textAlign: 'left', borderBottom: '1px solid var(--border-light)' }}>
              <th style={{ padding: '16px 24px', color: 'var(--text-muted)', fontWeight: 500 }}>Document Source</th>
              <th style={{ padding: '16px 24px', color: 'var(--text-muted)', fontWeight: 500, textAlign: 'right' }}>Actions</th>
            </tr>
          </thead>
          <tbody>
            {filteredDocs.length > 0 ? filteredDocs.map((doc, idx) => (
              <tr key={idx} style={{ borderBottom: idx === filteredDocs.length - 1 ? 'none' : '1px solid var(--border-light)' }}>
                <td style={{ padding: '16px 24px', display: 'flex', alignItems: 'center', gap: '12px' }}>
                  <FileText size={20} color="var(--primary)" />
                  <span>{doc}</span>
                </td>
                <td style={{ padding: '16px 24px', textAlign: 'right' }}>
                  <button 
                    className="btn btn-secondary" 
                    style={{ padding: '8px', color: 'var(--error)', borderColor: 'rgba(239, 68, 68, 0.2)' }}
                    onClick={() => handleDelete(doc)}
                  >
                    <Trash2 size={16} />
                  </button>
                </td>
              </tr>
            )) : (
              <tr>
                <td colSpan="2" style={{ padding: '48px', textAlign: 'center', color: 'var(--text-muted)' }}>
                  No documents found. Start by uploading a financial file!
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Document Q&A Section */}
      <div className="card" style={{ marginTop: '24px', background: 'var(--bg-card)' }}>
        <h3 style={{ fontSize: '1.2rem', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Search size={20} color="var(--primary)" />
          Ask Your Documents
        </h3>
        <form onSubmit={handleAsk} style={{ display: 'flex', gap: '12px' }}>
          <input 
            type="text" 
            value={qaInput}
            onChange={(e) => setQaInput(e.target.value)}
            placeholder="Ask a question about the uploaded documents (e.g. What is the total portfolio value?)..." 
            style={{ flex: 1, padding: '12px 16px', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.2)' }}
            disabled={qaLoading}
          />
          <button type="submit" className="btn btn-primary" disabled={qaLoading || !qaInput.trim()}>
            {qaLoading ? <Loader2 className="spinning" size={18} /> : 'Ask'}
          </button>
        </form>

        {qaResult && (
          <div style={{ marginTop: '20px', padding: '16px', background: 'rgba(59, 130, 246, 0.05)', borderLeft: '4px solid var(--primary)', borderRadius: '0 8px 8px 0' }}>
            {qaResult.error ? (
              <span style={{ color: 'var(--error)' }}>{qaResult.error}</span>
            ) : (
              <div>
                <p style={{ whiteSpace: 'pre-wrap', lineHeight: '1.6' }}>{qaResult.answer}</p>
                {qaResult.sources && qaResult.sources.length > 0 && (
                  <div style={{ marginTop: '12px', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                    <strong>Sources:</strong> {qaResult.sources.join(', ')}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      <div style={{ marginTop: '24px', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px' }}>
        <div className="card" style={{ background: 'rgba(59, 130, 246, 0.05)', borderLeft: '4px solid var(--primary)' }}>
          <h4>RAG Status</h4>
          <p className="text-muted" style={{ fontSize: '0.9rem', marginTop: '8px' }}>
            All documents are automatically split and embedded into the <strong>FAISS Vector Store</strong> using Google's <em>models/embedding-001</em>.
          </p>
        </div>
        <div className="card" style={{ background: 'rgba(16, 185, 129, 0.05)', borderLeft: '4px solid var(--success)' }}>
          <h4>Privacy</h4>
          <p className="text-muted" style={{ fontSize: '0.9rem', marginTop: '8px' }}>
            Documents are stored locally. The AI Chat can reference these files to provide context-aware financial advice.
          </p>
        </div>
      </div>
    </div>
  );
}
