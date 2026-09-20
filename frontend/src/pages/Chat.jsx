import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import { Send, Bot, User, ShieldAlert, Cpu, TrendingUp, PieChart } from 'lucide-react';

export default function Chat({ user }) {
  const [messages, setMessages] = useState([
    { role: 'assistant', text: `Hello! I am your AI Wealth Management agent. I can access live stock prices, optimize your portfolio, or assess market risk. How can I help you today?` }
  ]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const scrollRef = useRef(null);

  // Auto-scroll to bottom
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages]);

  // Load chat history
  useEffect(() => {
    const loadHistory = async () => {
      if (!user?.user_id) return;
      try {
        const sessionId = `react_${user.user_id}_session`;
        const res = await axios.get(`/chat/history/${sessionId}`);
        if (res.data && res.data.length > 0) {
          // res.data is array of {role, content, created_at}
          const historyMsgs = res.data.map(m => ({
            role: m.role,
            text: m.content
          }));
          setMessages(historyMsgs);
        }
      } catch (err) {
        console.error("Failed to load chat history:", err);
      }
    };
    loadHistory();
  }, [user]);

  const handleSend = async (e) => {
    e.preventDefault();
    if (!input.trim() || loading) return;

    const userMsg = input.trim();
    setMessages(prev => [...prev, { role: 'user', text: userMsg }]);
    setInput('');
    setLoading(true);

    try {
      // Simulate real-time API call mapping
      const res = await axios.post('/chat/message', {
        message: userMsg,
        session_id: `react_${user.user_id}_session`,
        user_id: user.user_id
      });
      
      const reply = res.data;
      setMessages(prev => [...prev, { 
        role: 'assistant', 
        text: reply.message,
        agent: reply.agent_used,
        sources: reply.sources 
      }]);
    } catch (err) {
      setMessages(prev => [...prev, { role: 'assistant', text: 'Sorry, I encountered an error communicating with the backend.' }]);
    } finally {
      setLoading(false);
    }
  };

  const getAgentBadge = (agentId) => {
    if (!agentId) return null;
    let icon, color, label;
    
    switch (agentId) {
      case 'financial_agent': icon = <TrendingUp size={12}/>; color = 'var(--primary)'; label = 'Financial Agent'; break;
      case 'risk_agent': icon = <ShieldAlert size={12}/>; color = 'var(--error)'; label = 'Risk Agent'; break;
      case 'portfolio_agent': icon = <PieChart size={12}/>; color = 'var(--success)'; label = 'Portfolio Agent'; break;
      case 'parallel_runner': icon = <Cpu size={12}/>; color = 'var(--secondary)'; label = 'Parallel Agents'; break;
      default: icon = <Bot size={12}/>; color = 'var(--text-muted)'; label = 'Gen-AI Planner';
    }
    
    return (
      <span style={{ fontSize: '0.7rem', padding: '2px 8px', borderRadius: '4px', background: `${color}20`, color: color, display: 'inline-flex', alignItems: 'center', gap: '4px', marginLeft: '8px' }}>
        {icon} {label}
      </span>
    );
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', background: 'var(--bg-card)', borderRadius: '16px', border: '1px solid var(--border-light)', overflow: 'hidden' }}>
      
      {/* Chat Messages */}
      <div ref={scrollRef} style={{ flex: 1, overflowY: 'auto', padding: '24px', display: 'flex', flexDirection: 'column', gap: '20px' }}>
        {messages.map((msg, idx) => (
          <div key={idx} style={{ 
            display: 'flex', 
            gap: '16px', 
            alignSelf: msg.role === 'user' ? 'flex-end' : 'flex-start',
            flexDirection: msg.role === 'user' ? 'row-reverse' : 'row',
            maxWidth: '85%'
          }}>
            <div style={{ 
              width: '36px', height: '36px', borderRadius: '50%', flexShrink: 0, 
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              background: msg.role === 'user' ? 'var(--primary)' : 'rgba(255,255,255,0.1)'
            }}>
              {msg.role === 'user' ? <User size={20}/> : <Bot size={20} color="var(--primary)"/>}
            </div>
            
            <div style={{ 
              background: msg.role === 'user' ? 'var(--primary)' : 'rgba(15,23,42,0.8)',
              padding: '16px', borderRadius: '12px',
              borderTopRightRadius: msg.role === 'user' ? '0' : '12px',
              borderTopLeftRadius: msg.role === 'user' ? '12px' : '0',
              border: msg.role === 'user' ? 'none' : '1px solid var(--border-light)',
            }}>
              {msg.agent && <div style={{ marginBottom: '8px' }}>{getAgentBadge(msg.agent)}</div>}
              <div style={{ whiteSpace: 'pre-wrap', lineHeight: '1.5' }}>{msg.text}</div>
              {msg.sources && msg.sources.length > 0 && (
                <div style={{ marginTop: '12px', paddingTop: '8px', borderTop: '1px solid rgba(255,255,255,0.1)', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                  Sources: {msg.sources.join(', ')}
                </div>
              )}
            </div>
          </div>
        ))}
        {loading && (
          <div style={{ display: 'flex', gap: '16px', alignSelf: 'flex-start' }}>
            <div style={{ width: '36px', height: '36px', borderRadius: '50%', background: 'rgba(255,255,255,0.1)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Bot size={20} color="var(--primary)"/>
            </div>
            <div style={{ padding: '16px', background: 'rgba(15,23,42,0.8)', borderRadius: '12px', borderTopLeftRadius: 0, display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span className="spinner" style={{ width: '16px', height: '16px', borderWidth: '2px' }}></span>
              <span style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>AI is thinking...</span>
            </div>
          </div>
        )}
      </div>

      {/* Input Area */}
      <div style={{ padding: '20px', background: 'rgba(0,0,0,0.3)', borderTop: '1px solid var(--border-light)' }}>
        <form onSubmit={handleSend} style={{ display: 'flex', gap: '12px' }}>
          <input 
            type="text" 
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask about markets, analyze your portfolio, or assess risk..." 
            style={{ flex: 1, padding: '16px 20px', borderRadius: '999px', border: '1px solid rgba(255,255,255,0.2)' }}
            disabled={loading}
          />
          <button type="submit" className="btn btn-primary" style={{ borderRadius: '50%', width: '52px', height: '52px', padding: 0 }} disabled={loading}>
            <Send size={20} />
          </button>
        </form>
      </div>

    </div>
  );
}
