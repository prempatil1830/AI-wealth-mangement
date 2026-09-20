import React from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import { LayoutDashboard, MessageSquare, AlertTriangle, FileText, Upload, LogOut } from 'lucide-react';

export default function DashboardLayout({ user, onLogout }) {
  const navItems = [
    { name: 'Portfolio', path: '/portfolio', icon: <LayoutDashboard size={20} /> },
    { name: 'AI Chat', path: '/chat', icon: <MessageSquare size={20} /> },
    { name: 'Risk Analysis', path: '/risk', icon: <AlertTriangle size={20} /> },
    { name: 'Documents', path: '/docs', icon: <FileText size={20} /> },
    { name: 'File Vault', path: '/vault', icon: <Upload size={20} /> }
  ];

  return (
    <div className="app-container">
      {/* Sidebar */}
      <aside className="sidebar">
        <div style={{ padding: '12px 0 32px 0', textAlign: 'center' }}>
          <span style={{ fontSize: '2rem' }}>💎</span>
          <h2 className="gradient-text" style={{ margin: '4px 0 0 0', fontSize: '1.5rem' }}>WealthAI</h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.75rem', marginTop: '4px' }}>
            Email: {user?.email}
          </p>
        </div>

        <nav style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '8px' }}>
          {navItems.map((item) => (
            <NavLink
              key={item.name}
              to={item.path}
              className={({ isActive }) => `btn ${isActive ? 'btn-primary' : 'btn-secondary'}`}
              style={({ isActive }) => ({
                justifyContent: 'flex-start',
                background: isActive ? 'var(--primary)' : 'transparent',
                border: 'none',
                color: isActive ? 'white' : 'var(--text-muted)',
                boxShadow: isActive ? '0 4px 14px 0 rgba(59,130,246,0.39)' : 'none'
              })}
            >
              {item.icon} {item.name}
            </NavLink>
          ))}
        </nav>

        <div style={{ marginTop: 'auto', paddingTop: '24px', borderTop: '1px solid var(--border-light)' }}>
          <button 
            className="btn btn-secondary" 
            onClick={onLogout} 
            style={{ width: '100%', justifyContent: 'center', borderColor: 'var(--error)', color: '#f87171' }}
          >
            <LogOut size={18} /> Sign Out
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="main-content">
        <header style={{ marginBottom: '32px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h1 style={{ fontSize: '1.8rem', fontWeight: 600 }}>
            {navItems.find(item => window.location.pathname.startsWith(item.path))?.name || 'Overview'}
          </h1>
          <div className="badge badge-success">Live Market Data Active</div>
        </header>

        {/* Dynamic Outlet for nested routes */}
        <div style={{ height: 'calc(100% - 70px)', overflowY: 'auto', paddingRight: '12px' }}>
          <Outlet />
        </div>
      </main>
    </div>
  );
}
