import React, { useState, useEffect, useRef, useCallback } from 'react';
import axios from 'axios';
import {
  Upload, FileText, Trash2, Download, Search, Loader2,
  CheckCircle, AlertCircle, FileImage, FileVideo, FileAudio,
  File, Archive, Code, Table, HardDrive, CloudUpload, X
} from 'lucide-react';

// Map file extension to an icon + color
function getFileIcon(ext) {
  const images = ['png', 'jpg', 'jpeg', 'gif', 'webp', 'svg', 'bmp', 'ico'];
  const videos = ['mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', 'webm'];
  const audio = ['mp3', 'wav', 'ogg', 'flac', 'aac', 'm4a'];
  const code = ['py', 'js', 'jsx', 'ts', 'tsx', 'java', 'cpp', 'c', 'html', 'css', 'json', 'xml', 'yaml', 'yml'];
  const docs = ['pdf', 'doc', 'docx', 'txt', 'md', 'rtf'];
  const sheets = ['xlsx', 'xls', 'csv'];
  const archives = ['zip', 'rar', '7z', 'tar', 'gz'];

  const e = (ext || '').toLowerCase();
  if (images.includes(e)) return { icon: FileImage, color: '#f472b6' };
  if (videos.includes(e)) return { icon: FileVideo, color: '#a78bfa' };
  if (audio.includes(e)) return { icon: FileAudio, color: '#34d399' };
  if (code.includes(e)) return { icon: Code, color: '#60a5fa' };
  if (docs.includes(e)) return { icon: FileText, color: '#fbbf24' };
  if (sheets.includes(e)) return { icon: Table, color: '#2dd4bf' };
  if (archives.includes(e)) return { icon: Archive, color: '#fb923c' };
  return { icon: File, color: '#94a3b8' };
}

function formatBytes(bytes) {
  if (!bytes || bytes === 0) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(1))} ${sizes[i]}`;
}

function formatDate(dateStr) {
  if (!dateStr) return '—';
  try {
    const d = new Date(dateStr);
    return d.toLocaleDateString('en-US', {
      month: 'short', day: 'numeric', year: 'numeric',
      hour: '2-digit', minute: '2-digit',
    });
  } catch {
    return dateStr;
  }
}

export default function FileVault({ user }) {
  const [files, setFiles] = useState([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [status, setStatus] = useState({ type: '', text: '' });
  const [searchQuery, setSearchQuery] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef(null);

  const fetchFiles = useCallback(async () => {
    try {
      const res = await axios.get('/files/list');
      setFiles(res.data.files || []);
      setTotal(res.data.total || 0);
    } catch (err) {
      console.error('Failed to fetch files:', err);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchFiles();
  }, [fetchFiles]);

  const handleUpload = async (filesToUpload) => {
    if (!filesToUpload || filesToUpload.length === 0) return;

    setUploading(true);
    setUploadProgress(0);
    setStatus({ type: 'info', text: `Uploading ${filesToUpload.length} file(s)...` });

    let successCount = 0;
    let failCount = 0;

    for (let i = 0; i < filesToUpload.length; i++) {
      const file = filesToUpload[i];
      const formData = new FormData();
      formData.append('file', file);

      try {
        await axios.post('/files/upload', formData, {
          headers: { 'Content-Type': 'multipart/form-data' },
          onUploadProgress: (progressEvent) => {
            const fileProgress = ((i + progressEvent.loaded / progressEvent.total) / filesToUpload.length) * 100;
            setUploadProgress(Math.round(fileProgress));
          },
        });
        successCount++;
      } catch (err) {
        failCount++;
        console.error(`Failed to upload ${file.name}:`, err);
      }
    }

    setUploading(false);
    setUploadProgress(0);

    if (failCount === 0) {
      setStatus({ type: 'success', text: `${successCount} file(s) uploaded successfully!` });
    } else {
      setStatus({ type: 'error', text: `${successCount} uploaded, ${failCount} failed.` });
    }

    fetchFiles();
    setTimeout(() => setStatus({ type: '', text: '' }), 4000);
  };

  const handleFileInput = (e) => {
    handleUpload(Array.from(e.target.files));
    e.target.value = '';
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleUpload(Array.from(e.dataTransfer.files));
    }
  };

  const handleDownload = async (file) => {
    try {
      const response = await axios.get(`/files/download/${file.id}`, {
        responseType: 'blob',
      });
      const url = window.URL.createObjectURL(new Blob([response.data]));
      const link = document.createElement('a');
      link.href = url;
      link.setAttribute('download', file.filename);
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(url);
    } catch (err) {
      setStatus({ type: 'error', text: 'Failed to download file.' });
      setTimeout(() => setStatus({ type: '', text: '' }), 3000);
    }
  };

  const handleDelete = async (file) => {
    if (!window.confirm(`Delete "${file.filename}"? This cannot be undone.`)) return;

    try {
      await axios.delete(`/files/${file.id}`);
      setStatus({ type: 'success', text: `"${file.filename}" deleted.` });
      fetchFiles();
      setTimeout(() => setStatus({ type: '', text: '' }), 3000);
    } catch (err) {
      setStatus({ type: 'error', text: 'Failed to delete file.' });
      setTimeout(() => setStatus({ type: '', text: '' }), 3000);
    }
  };

  const filteredFiles = files.filter((f) =>
    f.filename.toLowerCase().includes(searchQuery.toLowerCase())
  );

  // Calculate total storage
  const totalStorage = files.reduce((sum, f) => sum + (f.size_bytes || 0), 0);

  if (loading) {
    return <div className="loader-wrapper"><div className="spinner" /></div>;
  }

  return (
    <div className="file-vault">
      {/* Header stats */}
      <div className="fv-stats-row">
        <div className="fv-stat-card">
          <HardDrive size={20} style={{ color: 'var(--primary)' }} />
          <div>
            <span className="fv-stat-value">{total}</span>
            <span className="fv-stat-label">Total Files</span>
          </div>
        </div>
        <div className="fv-stat-card">
          <CloudUpload size={20} style={{ color: 'var(--secondary)' }} />
          <div>
            <span className="fv-stat-value">{formatBytes(totalStorage)}</span>
            <span className="fv-stat-label">Storage Used</span>
          </div>
        </div>
      </div>

      {/* Drag & drop zone */}
      <div
        className={`fv-dropzone ${dragActive ? 'active' : ''} ${uploading ? 'uploading' : ''}`}
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
        onClick={() => !uploading && fileInputRef.current?.click()}
      >
        <input
          ref={fileInputRef}
          type="file"
          multiple
          style={{ display: 'none' }}
          onChange={handleFileInput}
        />

        {uploading ? (
          <div className="fv-upload-progress">
            <Loader2 size={28} className="spinning" style={{ color: 'var(--primary)' }} />
            <span className="fv-upload-progress-text">Uploading... {uploadProgress}%</span>
            <div className="fv-progress-bar">
              <div className="fv-progress-fill" style={{ width: `${uploadProgress}%` }} />
            </div>
          </div>
        ) : (
          <>
            <div className="fv-dropzone-icon">
              <Upload size={24} />
            </div>
            <p className="fv-dropzone-title">
              {dragActive ? 'Drop files here!' : 'Drag & Drop or Click to Upload'}
            </p>
            <p className="fv-dropzone-hint">
              Any file type supported • Max 100MB per file
            </p>
          </>
        )}
      </div>

      {/* Status toast */}
      {status.text && (
        <div className={`toast ${status.type === 'success' ? 'success' : status.type === 'error' ? 'error' : ''}`} style={{ marginBottom: '20px' }}>
          {status.type === 'success' ? <CheckCircle size={18} /> : <AlertCircle size={18} />}
          <span style={{ flex: 1 }}>{status.text}</span>
          <button
            onClick={() => setStatus({ type: '', text: '' })}
            style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer', padding: 0 }}
          >
            <X size={16} />
          </button>
        </div>
      )}

      {/* Search & toolbar */}
      <div className="fv-toolbar">
        <div className="fv-search-wrapper">
          <Search size={16} className="fv-search-icon" />
          <input
            type="text"
            placeholder="Search files..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="fv-search-input"
          />
        </div>
        <span className="fv-file-count">
          {filteredFiles.length} of {total} files
        </span>
      </div>

      {/* Files grid */}
      {filteredFiles.length > 0 ? (
        <div className="fv-grid">
          {filteredFiles.map((file) => {
            const { icon: Icon, color } = getFileIcon(file.extension);
            return (
              <div key={file.id} className="fv-file-card">
                <div className="fv-file-icon" style={{ background: `${color}15`, color }}>
                  <Icon size={22} />
                </div>
                <div className="fv-file-info">
                  <span className="fv-file-name" title={file.filename}>
                    {file.filename}
                  </span>
                  <div className="fv-file-meta">
                    <span>{formatBytes(file.size_bytes)}</span>
                    <span className="fv-file-dot">•</span>
                    <span>{formatDate(file.uploaded_at)}</span>
                  </div>
                </div>
                <div className="fv-file-actions">
                  <button
                    className="fv-action-btn fv-download-btn"
                    onClick={() => handleDownload(file)}
                    title="Download"
                  >
                    <Download size={15} />
                  </button>
                  <button
                    className="fv-action-btn fv-delete-btn"
                    onClick={() => handleDelete(file)}
                    title="Delete"
                  >
                    <Trash2 size={15} />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="fv-empty">
          <Upload size={40} style={{ color: 'var(--text-muted)', marginBottom: '16px' }} />
          <p className="fv-empty-title">No files yet</p>
          <p className="fv-empty-desc">
            Upload any file — documents, images, spreadsheets, code, and more.
          </p>
        </div>
      )}
    </div>
  );
}
