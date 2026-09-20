import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { ShieldAlert, RefreshCw, BarChart2, AlertTriangle, CheckCircle, Loader2 } from 'lucide-react';

export default function RiskAnalysis({ user }) {
  const [portfolios, setPortfolios] = useState([]);
  const [selectedPortfolio, setSelectedPortfolio] = useState('');
  const [metrics, setMetrics] = useState(null);
  const [alerts, setAlerts] = useState([]);
  const [recommendations, setRecommendations] = useState([]);
  const [loading, setLoading] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState('');

  // 1. Fetch user's portfolios
  useEffect(() => {
    const fetchPorts = async () => {
      try {
        const res = await axios.get(`/portfolio/user/${user.user_id}`);
        setPortfolios(res.data);
        if (res.data.length > 0) {
          setSelectedPortfolio(res.data[0].portfolio_id);
        }
      } catch (err) {
        console.error("Failed to fetch portfolios", err);
      }
    };
    fetchPorts();
  }, [user]);

  // 2. Fetch latest metrics when portfolio selection changes
  useEffect(() => {
    if (!selectedPortfolio) return;
    fetchLatestMetrics(selectedPortfolio);
  }, [selectedPortfolio]);

  const fetchLatestMetrics = async (pid) => {
    setLoading(true);
    setError('');
    try {
      const res = await axios.get(`/risk/${pid}/latest`);
      setMetrics(res.data);
    } catch (err) {
      if (err.response?.status === 404) {
        setMetrics(null); // No metrics yet — user needs to generate
      } else {
        setError('Failed to fetch risk metrics.');
      }
    } finally {
      setLoading(false);
    }
  };

  const handleGenerateRisk = async () => {
    if (!selectedPortfolio) return;
    setGenerating(true);
    setError('');
    try {
      // First refresh prices to ensure holdings have weights
      try {
        await axios.post(`/portfolio/${selectedPortfolio}/refresh-prices`);
      } catch (refreshErr) {
        // If refresh fails, still try the risk assessment
        console.warn('Price refresh failed, attempting risk assessment anyway:', refreshErr);
      }

      // Call the correct endpoint: POST /risk/assess with JSON body
      const res = await axios.post('/risk/assess', {
        portfolio_id: selectedPortfolio,
        lookback_days: 252,
        benchmark_ticker: 'SPY',
      });

      // Response contains: { metrics, alerts, recommendations }
      setMetrics(res.data.metrics);
      setAlerts(res.data.alerts || []);
      setRecommendations(res.data.recommendations || []);
    } catch (err) {
      console.error(err);
      const detail = err.response?.data?.detail;
      if (typeof detail === 'string') {
        setError(detail);
      } else if (Array.isArray(detail)) {
        setError(detail.map(d => d.msg || JSON.stringify(d)).join('; '));
      } else {
        setError('Analysis failed. Ensure your portfolio has multiple valid holdings with refreshed prices.');
      }
    } finally {
      setGenerating(false);
    }
  };

  // Helper: safe percentage display
  const pct = (val) => val != null ? `${(val * 100).toFixed(2)}%` : 'N/A';
  const num = (val, decimals = 2) => val != null ? val.toFixed(decimals) : 'N/A';

  // Risk level badge
  const getRiskBadge = (level) => {
    const styles = {
      low: { bg: 'rgba(16, 185, 129, 0.15)', color: '#34d399', label: 'Low Risk' },
      medium: { bg: 'rgba(245, 158, 11, 0.15)', color: '#fbbf24', label: 'Medium Risk' },
      high: { bg: 'rgba(239, 68, 68, 0.15)', color: '#f87171', label: 'High Risk' },
      very_high: { bg: 'rgba(220, 38, 38, 0.2)', color: '#ef4444', label: 'Very High Risk' },
    };
    const s = styles[level] || styles.medium;
    return (
      <span style={{ padding: '6px 14px', borderRadius: 999, background: s.bg, color: s.color, fontSize: '0.82rem', fontWeight: 600 }}>
        {s.label}
      </span>
    );
  };

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px', gap: '16px', flexWrap: 'wrap' }}>
        <h2 style={{ fontSize: '1.5rem', fontWeight: 500, display: 'flex', alignItems: 'center', gap: '8px' }}>
          <ShieldAlert color="var(--error)" /> Risk Profile
        </h2>
        <div style={{ display: 'flex', gap: '12px', alignItems: 'center' }}>
          {portfolios.length > 0 && (
            <select 
              value={selectedPortfolio} 
              onChange={e => setSelectedPortfolio(e.target.value)}
              style={{ width: '250px' }}
            >
              {portfolios.map(p => (
                <option key={p.portfolio_id} value={p.portfolio_id}>{p.name}</option>
              ))}
            </select>
          )}
          {selectedPortfolio && (
            <button className="btn btn-primary" onClick={handleGenerateRisk} disabled={generating}>
              {generating ? <Loader2 size={16} className="spinning" /> : <RefreshCw size={16} />}
              {generating ? 'Analyzing...' : 'Run Analysis'}
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="toast error" style={{ marginBottom: '20px' }}>
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
      )}

      {!selectedPortfolio ? (
        <div className="card" style={{ textAlign: 'center', padding: '64px' }}>
          <ShieldAlert size={48} color="var(--text-muted)" style={{ marginBottom: '16px' }} />
          <h3>No Portfolio Selected</h3>
          <p style={{ color: 'var(--text-muted)', marginTop: '8px' }}>
            Create a portfolio first, then return here to analyze risk.
          </p>
        </div>
      ) : loading ? (
        <div className="card" style={{ textAlign: 'center', padding: '64px' }}>
          <div className="spinner" style={{ margin: '0 auto' }} />
        </div>
      ) : metrics ? (
        <div>
          {/* Risk level header */}
          <div style={{ marginBottom: '24px', display: 'flex', alignItems: 'center', gap: '12px' }}>
            {metrics.risk_level && getRiskBadge(metrics.risk_level)}
            {metrics.calculated_at && (
              <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                Last calculated: {new Date(metrics.calculated_at).toLocaleString()}
              </span>
            )}
          </div>

          {/* Key metrics grid */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(250px, 1fr))', gap: '16px', marginBottom: '24px' }}>
            {/* Sharpe Ratio */}
            <div className="card" style={{ borderLeft: '4px solid var(--success)' }}>
              <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '4px', display: 'flex', justifyContent: 'space-between' }}>
                Sharpe Ratio <BarChart2 size={14} />
              </p>
              <h2 style={{ fontSize: '2.2rem', fontWeight: 700, margin: '8px 0' }}>
                {num(metrics.sharpe_ratio)}
              </h2>
              <p style={{ fontSize: '0.78rem', color: (metrics.sharpe_ratio || 0) > 1 ? 'var(--success)' : 'var(--warning)' }}>
                {(metrics.sharpe_ratio || 0) > 1 ? 'Excellent risk-adjusted returns' : 'Needs optimization'}
              </p>
            </div>

            {/* Volatility */}
            <div className="card" style={{ borderLeft: '4px solid var(--warning)' }}>
              <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '4px', display: 'flex', justifyContent: 'space-between' }}>
                Annual Volatility <BarChart2 size={14} />
              </p>
              <h2 style={{ fontSize: '2.2rem', fontWeight: 700, margin: '8px 0' }}>
                {pct(metrics.annualized_volatility)}
              </h2>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>Annualized standard deviation</p>
            </div>

            {/* VaR 95% */}
            <div className="card" style={{ borderLeft: '4px solid var(--error)' }}>
              <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '4px', display: 'flex', justifyContent: 'space-between' }}>
                95% Value at Risk <ShieldAlert size={14} />
              </p>
              <h2 style={{ fontSize: '2.2rem', fontWeight: 700, margin: '8px 0' }}>
                {pct(metrics.var_95)}
              </h2>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>Max expected 1-day loss</p>
            </div>

            {/* Sortino Ratio */}
            <div className="card" style={{ borderLeft: '4px solid var(--primary)' }}>
              <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '4px', display: 'flex', justifyContent: 'space-between' }}>
                Sortino Ratio <BarChart2 size={14} />
              </p>
              <h2 style={{ fontSize: '2.2rem', fontWeight: 700, margin: '8px 0' }}>
                {num(metrics.sortino_ratio)}
              </h2>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>Downside risk-adjusted return</p>
            </div>

            {/* Annualized Return */}
            <div className="card" style={{ borderLeft: '4px solid var(--secondary)' }}>
              <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '4px', display: 'flex', justifyContent: 'space-between' }}>
                Annualized Return <BarChart2 size={14} />
              </p>
              <h2 style={{ fontSize: '2.2rem', fontWeight: 700, margin: '8px 0', color: (metrics.annualized_return || 0) >= 0 ? 'var(--success)' : 'var(--error)' }}>
                {pct(metrics.annualized_return)}
              </h2>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>Expected yearly return</p>
            </div>

            {/* Diversification Score */}
            <div className="card" style={{ borderLeft: '4px solid #2dd4bf' }}>
              <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '4px', display: 'flex', justifyContent: 'space-between' }}>
                Diversification <BarChart2 size={14} />
              </p>
              <h2 style={{ fontSize: '2.2rem', fontWeight: 700, margin: '8px 0' }}>
                {metrics.diversification_score != null ? `${(metrics.diversification_score * 100).toFixed(0)}/100` : 'N/A'}
              </h2>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>Portfolio diversification score</p>
            </div>
          </div>

          {/* Systemic Risk Panel */}
          <div className="card" style={{ marginBottom: '24px' }}>
            <h3 style={{ fontSize: '1.1rem', marginBottom: '16px' }}>Systemic Risk Assessment</h3>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(180px, 1fr))', gap: '24px' }}>
              <div>
                <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem' }}>Max Drawdown</p>
                <h3 style={{ fontSize: '1.4rem', color: 'var(--error)', margin: '4px 0' }}>{pct(metrics.max_drawdown)}</h3>
                <p style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Worst peak-to-trough decline</p>
              </div>
              <div>
                <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem' }}>Current Drawdown</p>
                <h3 style={{ fontSize: '1.4rem', margin: '4px 0' }}>{pct(metrics.current_drawdown)}</h3>
                <p style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Current unrealized drawdown</p>
              </div>
              <div>
                <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem' }}>Portfolio Beta</p>
                <h3 style={{ fontSize: '1.4rem', margin: '4px 0' }}>{num(metrics.beta)}</h3>
                <p style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>vs S&P 500 benchmark</p>
              </div>
              <div>
                <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem' }}>CVaR (Expected Shortfall)</p>
                <h3 style={{ fontSize: '1.4rem', color: 'var(--error)', margin: '4px 0' }}>{pct(metrics.cvar_95)}</h3>
                <p style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Average loss beyond VaR</p>
              </div>
            </div>
          </div>

          {/* Alerts section */}
          {alerts.length > 0 && (
            <div className="card" style={{ marginBottom: '24px', borderLeft: '4px solid var(--warning)' }}>
              <h3 style={{ fontSize: '1.1rem', marginBottom: '12px', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <AlertTriangle size={18} color="var(--warning)" /> Risk Alerts ({alerts.length})
              </h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                {alerts.map((alert, i) => (
                  <div key={i} style={{
                    padding: '12px 16px', borderRadius: '8px',
                    background: alert.severity === 'critical' ? 'rgba(239, 68, 68, 0.08)' : 'rgba(245, 158, 11, 0.08)',
                    border: `1px solid ${alert.severity === 'critical' ? 'rgba(239, 68, 68, 0.15)' : 'rgba(245, 158, 11, 0.15)'}`,
                    fontSize: '0.88rem',
                    color: alert.severity === 'critical' ? '#f87171' : '#fbbf24',
                  }}>
                    {alert.message}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Recommendations */}
          {recommendations.length > 0 && (
            <div className="card" style={{ borderLeft: '4px solid var(--success)' }}>
              <h3 style={{ fontSize: '1.1rem', marginBottom: '12px', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <CheckCircle size={18} color="var(--success)" /> Recommendations
              </h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                {recommendations.map((rec, i) => (
                  <div key={i} style={{
                    padding: '10px 14px', borderRadius: '8px',
                    background: 'rgba(16, 185, 129, 0.06)',
                    border: '1px solid rgba(16, 185, 129, 0.12)',
                    fontSize: '0.88rem', color: '#94a3b8',
                  }}>
                    {rec}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      ) : (
        <div className="card" style={{ textAlign: 'center', padding: '64px' }}>
          <ShieldAlert size={48} color="var(--error)" style={{ marginBottom: '16px' }} />
          <h3>No Risk Data Found</h3>
          <p style={{ color: 'var(--text-muted)', margin: '12px auto 24px auto', maxWidth: '440px' }}>
            Risk metrics are calculated from historical price data of your holdings. 
            Make sure your portfolio has at least 2 holdings with valid ticker symbols, 
            then click "Run Analysis" to generate the risk profile.
          </p>
          <button className="btn btn-primary" onClick={handleGenerateRisk} disabled={generating}>
            {generating ? <Loader2 size={18} className="spinning" /> : <RefreshCw size={18} />}
            {generating ? 'Analyzing...' : 'Generate Risk Analysis'}
          </button>
        </div>
      )}
    </div>
  );
}
