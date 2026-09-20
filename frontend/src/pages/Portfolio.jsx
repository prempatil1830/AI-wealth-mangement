import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import { RefreshCw, TrendingUp, TrendingDown, Activity, DollarSign, Upload, X, FileText, CheckCircle, AlertCircle, BarChart3, ArrowRightLeft } from 'lucide-react';

export default function Portfolio({ user }) {
  const getCurrencySymbol = (currency) => {
    if (currency === 'INR') return '₹';
    if (currency === 'EUR') return '€';
    if (currency === 'GBP') return '£';
    return '$';
  };

  const [portfolios, setPortfolios] = useState([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [showUpload, setShowUpload] = useState(false);
  
  // Vault File Selection State
  const [vaultFiles, setVaultFiles] = useState([]);
  const [selectedFileId, setSelectedFileId] = useState('');
  const [newPortfolioName, setNewPortfolioName] = useState('');
  const [uploading, setUploading] = useState(false);
  const [uploadMsg, setUploadMsg] = useState({ type: '', text: '' });

  // Optimize & Rebalance State
  const [optimizeResult, setOptimizeResult] = useState(null);
  const [optimizeLoading, setOptimizeLoading] = useState(null);
  const [optimizeError, setOptimizeError] = useState(null);
  const [rebalanceResult, setRebalanceResult] = useState(null);
  const [rebalanceLoading, setRebalanceLoading] = useState(null);
  const [rebalanceError, setRebalanceError] = useState(null);

  useEffect(() => {
    fetchPortfolios();
  }, [user]);

  const fetchVaultFiles = async () => {
    try {
      const res = await axios.get('/files/list');
      setVaultFiles(res.data.files || []);
    } catch (e) {
      console.error('Failed to fetch vault files', e);
    }
  };

  useEffect(() => {
    if (showUpload) {
      fetchVaultFiles();
    }
  }, [showUpload]);

  const fetchPortfolios = async () => {
    try {
      const res = await axios.get(`/portfolio/user/${user.user_id}`);
      setPortfolios(res.data);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  const handleRefreshPrices = async (portfolioId) => {
    setRefreshing(true);
    try {
      await axios.post(`/portfolio/${portfolioId}/refresh-prices`);
      await fetchPortfolios();
    } catch (e) {
      console.error(e);
      alert('Failed to refresh market prices. Check backend logs.');
    } finally {
      setRefreshing(false);
    }
  };

  const handleUpload = async () => {
    if (!selectedFileId || !newPortfolioName) {
      setUploadMsg({ type: 'error', text: 'Please select a file and name your portfolio.' });
      return;
    }

    setUploading(true);
    setUploadMsg({ type: '', text: '' });

    try {
      const res = await axios.post(`/portfolio/from-vault`, {
        user_id: user.user_id,
        file_id: selectedFileId,
        name: newPortfolioName
      });

      setUploadMsg({ type: 'success', text: `Portfolio "${res.data.name}" created with ${res.data.holdings?.length || 0} holdings!` });
      
      setTimeout(() => {
        setShowUpload(false);
        setSelectedFileId('');
        setNewPortfolioName('');
        setUploadMsg({ type: '', text: '' });
        fetchPortfolios();
      }, 2000);

    } catch (err) {
      console.error(err);
      const detail = err.response?.data?.detail;
      let msg = 'Failed to analyze and save portfolio.';
      
      if (typeof detail === 'string') {
        msg = detail;
      } else if (Array.isArray(detail)) {
        msg = detail.map(d => d.msg || JSON.stringify(d)).join('; ');
      }
      
      setUploadMsg({ type: 'error', text: msg });
    } finally {
      setUploading(false);
    }
  };

  const handleOptimize = async (portfolioId) => {
    setOptimizeLoading(portfolioId);
    setOptimizeError(null);
    setOptimizeResult(null);
    setRebalanceResult(null);
    try {
      const res = await axios.post(`/portfolio/${portfolioId}/optimize?optimization_target=max_sharpe`);
      setOptimizeResult({ portfolioId, ...res.data });
    } catch (err) {
      const detail = err.response?.data?.detail || 'Optimization failed. Ensure you have 2+ holdings with market data.';
      setOptimizeError({ portfolioId, message: detail });
    } finally {
      setOptimizeLoading(null);
    }
  };

  const handleRebalance = async (portfolioId) => {
    setRebalanceLoading(portfolioId);
    setRebalanceError(null);
    setRebalanceResult(null);
    setOptimizeResult(null);
    try {
      const res = await axios.post(`/portfolio/${portfolioId}/rebalance`);
      setRebalanceResult({ portfolioId, ...res.data });
    } catch (err) {
      const detail = err.response?.data?.detail || 'Rebalance failed. Refresh prices first and ensure 2+ holdings.';
      setRebalanceError({ portfolioId, message: detail });
    } finally {
      setRebalanceLoading(null);
    }
  };


  if (loading) {
    return <div className="loader-wrapper"><div className="spinner"></div></div>;
  }

  return (
    <div style={{ position: 'relative' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
        <h2 style={{ fontSize: '1.5rem', fontWeight: 500 }}>Your Portfolios</h2>
        <button className="btn btn-primary" onClick={() => setShowUpload(true)}>
          <FileText size={18} /> Create from Vault
        </button>
      </div>

      {showUpload && (
        <div style={{
          position: 'fixed', top: 0, left: 0, width: '100%', height: '100%',
          background: 'rgba(0,0,0,0.8)', zIndex: 100, display: 'flex',
          alignItems: 'center', justifyContent: 'center', backdropFilter: 'blur(4px)'
        }}>
          <div className="card" style={{ width: '100%', maxWidth: '520px', position: 'relative', animation: 'fadeInUp 0.3s ease' }}>
            <button 
              onClick={() => { setShowUpload(false); setSelectedFileId(''); setNewPortfolioName(''); setUploadMsg({ type: '', text: '' }); }}
              style={{ position: 'absolute', top: 16, right: 16, background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer' }}
            >
              <X size={24} />
            </button>
            <h3 style={{ marginBottom: '8px', fontSize: '1.2rem' }}>Create Portfolio from Vault</h3>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem', marginBottom: '24px' }}>
              Select a previously uploaded file from your vault to automatically extract and import holdings.
            </p>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
              <div>
                <label style={{ display: 'block', marginBottom: '8px', fontSize: '0.82rem', color: 'var(--text-muted)', fontWeight: 500 }}>Select File from Vault</label>
                <select 
                  value={selectedFileId}
                  onChange={(e) => {
                    setSelectedFileId(e.target.value);
                    if (!newPortfolioName && e.target.value) {
                      const selectedFile = vaultFiles.find(f => f.id === e.target.value);
                      if (selectedFile) {
                         setNewPortfolioName(selectedFile.filename.replace(/\.[^/.]+$/, ""));
                      }
                    }
                  }}
                  style={{ width: '100%', padding: '10px 14px', borderRadius: '8px', border: '1px solid var(--border-light)', background: 'var(--bg-card)', color: 'var(--text-main)', fontSize: '0.9rem' }}
                >
                  <option value="">-- Choose a file --</option>
                  {vaultFiles.map(f => (
                    <option key={f.id} value={f.id}>{f.filename}</option>
                  ))}
                </select>
                {vaultFiles.length === 0 && (
                  <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '6px' }}>No files found in vault. Upload files in the File Vault first.</p>
                )}
              </div>

              <div>
                <label style={{ display: 'block', marginBottom: '8px', fontSize: '0.82rem', color: 'var(--text-muted)', fontWeight: 500 }}>Portfolio Name</label>
                <input 
                  type="text" 
                  value={newPortfolioName}
                  onChange={e => setNewPortfolioName(e.target.value)}
                  placeholder="e.g. Retirement Fund"
                />
              </div>

              {uploadMsg.text && (
                <div style={{
                  display: 'flex', alignItems: 'center', gap: '10px',
                  padding: '12px 16px', borderRadius: '10px',
                  background: uploadMsg.type === 'success' ? 'rgba(16, 185, 129, 0.1)' : 'rgba(239, 68, 68, 0.1)',
                  border: `1px solid ${uploadMsg.type === 'success' ? 'rgba(16, 185, 129, 0.2)' : 'rgba(239, 68, 68, 0.2)'}`,
                  color: uploadMsg.type === 'success' ? '#34d399' : '#f87171',
                  fontSize: '0.88rem',
                  animation: 'slideIn 0.3s ease',
                }}>
                  {uploadMsg.type === 'success' ? <CheckCircle size={16} /> : <AlertCircle size={16} />}
                  <span>{uploadMsg.text}</span>
                </div>
              )}

              <button 
                className="btn btn-primary" 
                onClick={handleUpload} 
                disabled={uploading || !selectedFileId}
                style={{ marginTop: '4px' }}
              >
                {uploading ? <div className="spinner" style={{ width: 18, height: 18, borderWidth: 2 }} /> : (
                  <><Upload size={16} /> Upload</>
                )}
              </button>
            </div>
          </div>
        </div>
      )}

      {portfolios.length === 0 ? (
        <div className="card" style={{ textAlign: 'center', padding: '64px 24px' }}>
          <DollarSign size={48} color="var(--primary)" style={{ marginBottom: '16px' }} />
          <h3>No portfolios found</h3>
          <p style={{ color: 'var(--text-muted)', marginTop: '8px', maxWidth: '400px', margin: '8px auto 0' }}>
            Click the button above to upload a CSV file with columns: <strong>Ticker, Quantity, Price</strong>
          </p>
        </div>
      ) : (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(350px, 1fr))', gap: '24px' }}>
          {portfolios.map(p => (
            <div key={p.portfolio_id} className="card" style={{ display: 'flex', flexDirection: 'column' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '16px' }}>
                <div>
                  <h3 style={{ fontSize: '1.2rem', marginBottom: '4px' }}>{p.name}</h3>
                  <div className="badge badge-info">{p.holding_count} positions</div>
                </div>
                <button 
                  className="btn btn-secondary" 
                  style={{ padding: '8px', borderRadius: '50%' }}
                  onClick={() => handleRefreshPrices(p.portfolio_id)}
                  disabled={refreshing}
                  title="Refresh Live Prices"
                >
                  <RefreshCw size={16} className={refreshing ? 'spinning' : ''} />
                </button>
              </div>

              <div style={{ background: 'rgba(0,0,0,0.2)', padding: '16px', borderRadius: '12px', marginBottom: '16px' }}>
                <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: '4px' }}>Total Value</p>
                <h2 style={{ fontSize: '2rem', fontWeight: 700, margin: 0 }}>
                  {getCurrencySymbol(p.currency)}{(p.total_value || 0).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}
                </h2>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px', marginTop: '16px' }}>
                <button 
                  className="btn btn-secondary" 
                  style={{ fontSize: '0.8rem', padding: '8px' }}
                  onClick={() => handleOptimize(p.portfolio_id)}
                  disabled={optimizeLoading === p.portfolio_id}
                >
                  {optimizeLoading === p.portfolio_id ? <div className="spinner" style={{ width: 14, height: 14, borderWidth: 2 }} /> : <Activity size={14} />} Optimize
                </button>
                <button 
                  className="btn btn-secondary" 
                  style={{ fontSize: '0.8rem', padding: '8px' }}
                  onClick={() => handleRebalance(p.portfolio_id)}
                  disabled={rebalanceLoading === p.portfolio_id}
                >
                  {rebalanceLoading === p.portfolio_id ? <div className="spinner" style={{ width: 14, height: 14, borderWidth: 2 }} /> : <RefreshCw size={14} />} Rebalance
                </button>
              </div>

              {/* ── Optimize Result Panel ── */}
              {optimizeResult && optimizeResult.portfolioId === p.portfolio_id && (
                <div className="suggestion-panel">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '14px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <BarChart3 size={18} color="var(--primary)" />
                      <span style={{ fontWeight: 600, fontSize: '0.95rem' }}>AI Optimal Allocation</span>
                    </div>
                    <button onClick={() => setOptimizeResult(null)} style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer' }}><X size={16} /></button>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '10px', marginBottom: '16px' }}>
                    <div className="suggestion-stat">
                      <span className="suggestion-stat-label">Exp. Return</span>
                      <span className="suggestion-stat-value" style={{ color: 'var(--success)' }}>{(optimizeResult.expected_return * 100).toFixed(2)}%</span>
                    </div>
                    <div className="suggestion-stat">
                      <span className="suggestion-stat-label">Volatility</span>
                      <span className="suggestion-stat-value" style={{ color: 'var(--warning)' }}>{(optimizeResult.expected_volatility * 100).toFixed(2)}%</span>
                    </div>
                    <div className="suggestion-stat">
                      <span className="suggestion-stat-label">Sharpe Ratio</span>
                      <span className="suggestion-stat-value" style={{ color: 'var(--primary)' }}>{optimizeResult.expected_sharpe?.toFixed(3)}</span>
                    </div>
                  </div>

                  <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginBottom: '10px', fontWeight: 500 }}>Recommended Weights</p>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                    {Object.entries(optimizeResult.optimal_weights || {}).sort((a,b) => b[1]-a[1]).map(([ticker, weight]) => (
                      <div key={ticker} style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                        <span style={{ fontSize: '0.82rem', fontWeight: 600, minWidth: '70px' }}>{ticker}</span>
                        <div style={{ flex: 1, height: '6px', borderRadius: '3px', background: 'rgba(255,255,255,0.06)' }}>
                          <div style={{ width: `${(weight * 100).toFixed(1)}%`, height: '100%', borderRadius: '3px', background: 'linear-gradient(90deg, var(--primary), var(--secondary))' }} />
                        </div>
                        <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', minWidth: '48px', textAlign: 'right' }}>{(weight * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                  <p style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '12px', fontStyle: 'italic' }}>Based on Markowitz MVO with {optimizeResult.frontier_summary?.n_simulations?.toLocaleString()} Monte Carlo simulations. Past performance ≠ future results.</p>
                </div>
              )}

              {/* ── Rebalance Result Panel ── */}
              {rebalanceResult && rebalanceResult.portfolioId === p.portfolio_id && (
                <div className="suggestion-panel">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '14px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <ArrowRightLeft size={18} color="var(--secondary)" />
                      <span style={{ fontWeight: 600, fontSize: '0.95rem' }}>Rebalancing Plan</span>
                    </div>
                    <button onClick={() => setRebalanceResult(null)} style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer' }}><X size={16} /></button>
                  </div>

                  {rebalanceResult.trades && rebalanceResult.trades.length > 0 ? (
                    <>
                      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '10px', marginBottom: '16px' }}>
                        <div className="suggestion-stat">
                          <span className="suggestion-stat-label">Target Sharpe</span>
                          <span className="suggestion-stat-value" style={{ color: 'var(--primary)' }}>{rebalanceResult.expected_improvement?.target_sharpe}</span>
                        </div>
                        <div className="suggestion-stat">
                          <span className="suggestion-stat-label">Target Return</span>
                          <span className="suggestion-stat-value" style={{ color: 'var(--success)' }}>{rebalanceResult.expected_improvement?.target_return}%</span>
                        </div>
                        <div className="suggestion-stat">
                          <span className="suggestion-stat-label">Target Vol.</span>
                          <span className="suggestion-stat-value" style={{ color: 'var(--warning)' }}>{rebalanceResult.expected_improvement?.target_volatility}%</span>
                        </div>
                      </div>

                      <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginBottom: '10px', fontWeight: 500 }}>Suggested Trades</p>
                      <div style={{ overflowX: 'auto' }}>
                        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.8rem' }}>
                          <thead>
                            <tr style={{ borderBottom: '1px solid var(--border-light)' }}>
                              <th style={{ textAlign: 'left', padding: '6px 8px', color: 'var(--text-muted)', fontWeight: 500 }}>Ticker</th>
                              <th style={{ textAlign: 'center', padding: '6px 8px', color: 'var(--text-muted)', fontWeight: 500 }}>Action</th>
                              <th style={{ textAlign: 'right', padding: '6px 8px', color: 'var(--text-muted)', fontWeight: 500 }}>Current</th>
                              <th style={{ textAlign: 'center', padding: '6px 4px', color: 'var(--text-muted)' }}>→</th>
                              <th style={{ textAlign: 'left', padding: '6px 8px', color: 'var(--text-muted)', fontWeight: 500 }}>Target</th>
                              <th style={{ textAlign: 'right', padding: '6px 8px', color: 'var(--text-muted)', fontWeight: 500 }}>Shares</th>
                            </tr>
                          </thead>
                          <tbody>
                            {rebalanceResult.trades.map((t, i) => (
                              <tr key={i} style={{ borderBottom: '1px solid rgba(255,255,255,0.03)' }}>
                                <td style={{ padding: '7px 8px', fontWeight: 600 }}>{t.ticker}</td>
                                <td style={{ textAlign: 'center', padding: '7px 8px' }}>
                                  <span className={`badge ${t.action === 'BUY' ? 'badge-success' : 'badge-error'}`}>{t.action}</span>
                                </td>
                                <td style={{ textAlign: 'right', padding: '7px 8px', color: 'var(--text-muted)' }}>{(t.current_weight * 100).toFixed(1)}%</td>
                                <td style={{ textAlign: 'center', padding: '7px 4px', color: 'var(--text-muted)' }}>→</td>
                                <td style={{ padding: '7px 8px' }}>{(t.target_weight * 100).toFixed(1)}%</td>
                                <td style={{ textAlign: 'right', padding: '7px 8px', color: 'var(--text-muted)' }}>≈{t.estimated_shares?.toFixed(1)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </>
                  ) : (
                    <p style={{ fontSize: '0.88rem', color: 'var(--success)', textAlign: 'center', padding: '12px 0' }}>✓ Portfolio is already well-balanced. No trades needed.</p>
                  )}
                  <p style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '12px', fontStyle: 'italic' }}>Rebalancing targets Max Sharpe allocation. Trade values are estimates — verify with your broker.</p>
                </div>
              )}

              {/* ── Error Panels ── */}
              {optimizeError && optimizeError.portfolioId === p.portfolio_id && (
                <div className="suggestion-panel suggestion-error">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
                    <div style={{ display: 'flex', alignItems: 'flex-start', gap: '8px' }}>
                      <AlertCircle size={16} color="var(--error)" style={{ marginTop: '2px', flexShrink: 0 }} />
                      <span style={{ fontSize: '0.85rem' }}>{optimizeError.message}</span>
                    </div>
                    <button onClick={() => setOptimizeError(null)} style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer', flexShrink: 0 }}><X size={14} /></button>
                  </div>
                </div>
              )}
              {rebalanceError && rebalanceError.portfolioId === p.portfolio_id && (
                <div className="suggestion-panel suggestion-error">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
                    <div style={{ display: 'flex', alignItems: 'flex-start', gap: '8px' }}>
                      <AlertCircle size={16} color="var(--error)" style={{ marginTop: '2px', flexShrink: 0 }} />
                      <span style={{ fontSize: '0.85rem' }}>{rebalanceError.message}</span>
                    </div>
                    <button onClick={() => setRebalanceError(null)} style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer', flexShrink: 0 }}><X size={14} /></button>
                  </div>
                </div>
              )}

              <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '16px', paddingTop: '16px', borderTop: '1px solid var(--border-light)' }}>
                <div>
                  <p style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>Total P&L</p>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '4px', color: (p.total_pnl || 0) >= 0 ? 'var(--success)' : 'var(--error)', fontWeight: 600 }}>
                    {(p.total_pnl || 0) >= 0 ? <TrendingUp size={16} /> : <TrendingDown size={16} />}
                    {getCurrencySymbol(p.currency)}{Math.abs(p.total_pnl || 0).toLocaleString()}
                  </div>
                </div>
                <div style={{ textAlign: 'right' }}>
                  <p style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>Return</p>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '4px', color: (p.total_pnl_pct || 0) >= 0 ? 'var(--success)' : 'var(--error)', fontWeight: 600 }}>
                    {(p.total_pnl_pct || 0) >= 0 ? '+' : '-'}{Math.abs(p.total_pnl_pct || 0).toFixed(2)}%
                  </div>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
