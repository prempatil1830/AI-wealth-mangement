import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { LogIn, UserPlus, Shield, Eye, EyeOff, ArrowRight, Sparkles } from 'lucide-react';

export default function Login({ onLogin }) {
  const [activeTab, setActiveTab] = useState('login');
  const [userId, setUserId] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [particles, setParticles] = useState([]);

  // Generate animated particles on mount
  useEffect(() => {
    const pts = Array.from({ length: 30 }, (_, i) => ({
      id: i,
      x: Math.random() * 100,
      y: Math.random() * 100,
      size: Math.random() * 3 + 1,
      duration: Math.random() * 20 + 10,
      delay: Math.random() * 5,
    }));
    setParticles(pts);
  }, []);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setSuccess('');

    if (!userId.trim() || !password.trim()) {
      setError('Please fill in all fields.');
      return;
    }

    if (activeTab === 'register' && password.length < 6) {
      setError('Password must be at least 6 characters.');
      return;
    }

    setLoading(true);
    try {
      const endpoint = activeTab === 'login' ? '/auth/login' : '/auth/register';
      const payload = activeTab === 'register'
        ? { user_id: userId, email: userId, password }
        : { user_id: userId, password };
      const response = await axios.post(endpoint, payload);

      const data = response.data;

      // Store the JWT token
      if (data.token) {
        localStorage.setItem('wealth_token', data.token);
        axios.defaults.headers.common['Authorization'] = `Bearer ${data.token}`;
      }

      if (activeTab === 'register') {
        setSuccess('Account created! Logging you in...');
        setTimeout(() => {
          onLogin({ user_id: data.user_id, id: data.id, token: data.token });
        }, 800);
      } else {
        onLogin({ user_id: data.user_id, id: data.id, token: data.token });
      }
    } catch (err) {
      setError(err.response?.data?.detail || 'Connection failed. Please check the backend server.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="login-page">
      {/* Animated background particles */}
      <div className="login-particles">
        {particles.map((p) => (
          <div
            key={p.id}
            className="particle"
            style={{
              left: `${p.x}%`,
              top: `${p.y}%`,
              width: `${p.size}px`,
              height: `${p.size}px`,
              animationDuration: `${p.duration}s`,
              animationDelay: `${p.delay}s`,
            }}
          />
        ))}
      </div>

      {/* Decorative gradient orbs */}
      <div className="login-orb login-orb-1" />
      <div className="login-orb login-orb-2" />
      <div className="login-orb login-orb-3" />

      <div className="login-container">
        {/* Left: Brand panel */}
        <div className="login-brand-panel">
          <div className="login-brand-content">
            <div className="login-brand-icon">
              <Sparkles size={32} />
            </div>
            <h1 className="login-brand-title">WealthAI</h1>
            <p className="login-brand-subtitle">
              Your AI-powered financial intelligence platform
            </p>

            <div className="login-brand-features">
              <div className="login-feature-item">
                <div className="login-feature-dot" />
                <span>Real-time portfolio analytics</span>
              </div>
              <div className="login-feature-item">
                <div className="login-feature-dot" />
                <span>AI-driven risk assessment</span>
              </div>
              <div className="login-feature-item">
                <div className="login-feature-dot" />
                <span>Secure document vault</span>
              </div>
              <div className="login-feature-item">
                <div className="login-feature-dot" />
                <span>Multi-agent financial advisor</span>
              </div>
            </div>

            <div className="login-brand-badge">
              <Shield size={14} />
              <span>Enterprise-grade security with JWT authentication</span>
            </div>
          </div>
        </div>

        {/* Right: Form panel */}
        <div className="login-form-panel">
          <div className="login-form-container">
            {/* Tab selector */}
            <div className="login-tabs">
              <button
                className={`login-tab ${activeTab === 'login' ? 'active' : ''}`}
                onClick={() => { setActiveTab('login'); setError(''); setSuccess(''); }}
              >
                <LogIn size={16} />
                Sign In
              </button>
              <button
                className={`login-tab ${activeTab === 'register' ? 'active' : ''}`}
                onClick={() => { setActiveTab('register'); setError(''); setSuccess(''); }}
              >
                <UserPlus size={16} />
                Create Account
              </button>
            </div>

            <div className="login-form-body">
              <h2 className="login-form-title">
                {activeTab === 'login' ? 'Welcome back' : 'Get started'}
              </h2>
              <p className="login-form-desc">
                {activeTab === 'login'
                  ? 'Sign in to access your financial dashboard'
                  : 'Create an account to start managing your wealth'}
              </p>

              {/* Error toast */}
              {error && (
                <div className="login-toast login-toast-error">
                  <span>{error}</span>
                </div>
              )}

              {/* Success toast */}
              {success && (
                <div className="login-toast login-toast-success">
                  <span>{success}</span>
                </div>
              )}

              <form onSubmit={handleSubmit} className="login-form">
                <div className="login-field">
                  <label htmlFor="login-user-id">User ID</label>
                  <input
                    id="login-user-id"
                    type="text"
                    value={userId}
                    onChange={(e) => setUserId(e.target.value)}
                    placeholder="e.g. john_doe"
                    autoComplete="username"
                    required
                  />
                </div>

                <div className="login-field">
                  <label htmlFor="login-password">Password</label>
                  <div className="login-password-wrapper">
                    <input
                      id="login-password"
                      type={showPassword ? 'text' : 'password'}
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      placeholder="••••••••"
                      autoComplete={activeTab === 'login' ? 'current-password' : 'new-password'}
                      required
                    />
                    <button
                      type="button"
                      className="login-password-toggle"
                      onClick={() => setShowPassword(!showPassword)}
                      tabIndex={-1}
                    >
                      {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                    </button>
                  </div>
                  {activeTab === 'register' && (
                    <span className="login-field-hint">Minimum 6 characters</span>
                  )}
                </div>

                <button type="submit" className="login-submit-btn" disabled={loading}>
                  {loading ? (
                    <div className="spinner" style={{ width: 20, height: 20, borderWidth: 2 }} />
                  ) : (
                    <>
                      {activeTab === 'login' ? 'Sign In' : 'Create Account'}
                      <ArrowRight size={18} />
                    </>
                  )}
                </button>
              </form>
            </div>

            <div className="login-footer">
              <p>Powered by <strong>Google Gemini</strong> & <strong>LangGraph</strong></p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
