import React, { useState, useEffect } from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';
import axios from 'axios';

// Pages & Components
import Login from './pages/Login';
import DashboardLayout from './components/DashboardLayout';
import Portfolio from './pages/Portfolio';
import Chat from './pages/Chat';
import RiskAnalysis from './pages/RiskAnalysis';
import Documents from './pages/Documents';
import FileVault from './pages/FileVault';

// Axios global defaults
axios.defaults.baseURL = import.meta.env.VITE_API_BASE_URL || '/api/v1';
axios.defaults.headers.common['Content-Type'] = 'application/json';

function App() {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    // Restore session from localStorage + validate JWT
    const restoreSession = async () => {
      const storedUser = localStorage.getItem('wealth_user');
      const storedToken = localStorage.getItem('wealth_token');

      if (storedUser && storedToken) {
        // Set the auth header for all requests
        axios.defaults.headers.common['Authorization'] = `Bearer ${storedToken}`;

        try {
          // Validate the token is still valid
          await axios.get('/auth/me');
          setUser(JSON.parse(storedUser));
        } catch (err) {
          // Token expired or invalid — clear session
          console.warn('Session expired, logging out.');
          localStorage.removeItem('wealth_user');
          localStorage.removeItem('wealth_token');
          delete axios.defaults.headers.common['Authorization'];
        }
      }
      setLoading(false);
    };

    restoreSession();
  }, []);

  const login = (userData) => {
    setUser(userData);
    localStorage.setItem('wealth_user', JSON.stringify(userData));
    if (userData.token) {
      localStorage.setItem('wealth_token', userData.token);
      axios.defaults.headers.common['Authorization'] = `Bearer ${userData.token}`;
    }
  };

  const logout = () => {
    setUser(null);
    localStorage.removeItem('wealth_user');
    localStorage.removeItem('wealth_token');
    delete axios.defaults.headers.common['Authorization'];
  };

  if (loading) {
    return (
      <div className="app-container" style={{ justifyContent: 'center', alignItems: 'center' }}>
        <div style={{ textAlign: 'center' }}>
          <div className="spinner" style={{ margin: '0 auto 16px' }} />
          <p style={{ color: 'var(--text-muted)' }}>Verifying session...</p>
        </div>
      </div>
    );
  }

  return (
    <Routes>
      <Route path="/login" element={!user ? <Login onLogin={login} /> : <Navigate to="/" />} />

      {/* Protected Routes inside DashboardLayout */}
      <Route element={user ? <DashboardLayout user={user} onLogout={logout} /> : <Navigate to="/login" />}>
        <Route path="/" element={<Navigate to="/portfolio" />} />
        <Route path="/portfolio" element={<Portfolio user={user} />} />
        <Route path="/chat" element={<Chat user={user} />} />
        <Route path="/risk" element={<RiskAnalysis user={user} />} />
        <Route path="/docs" element={<Documents user={user} />} />
        <Route path="/vault" element={<FileVault user={user} />} />
      </Route>

      <Route path="*" element={<Navigate to="/" />} />
    </Routes>
  );
}

export default App;
