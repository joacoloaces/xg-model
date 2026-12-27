import { useState, useEffect, useCallback } from 'react';
import Pitch from './components/Pitch';
import ShotPanel from './components/ShotPanel';
import ShotLog from './components/ShotLog';
import { predictXg, getFeatureOptions, checkHealth } from './api';
import { defaultShotParams, uid, formatXg } from './utils';

export default function App() {
  // Estado principal
  const [shots, setShots] = useState([]);
  const [params, setParams] = useState(defaultShotParams());
  const [loading, setLoading] = useState(false);
  const [lastShot, setLastShot] = useState(null);
  const [players, setPlayers] = useState([]);   // freeze frame: { id, x, y, teammate, goalkeeper }
  const [mode, setMode] = useState('shot');     // 'shot' | 'gk' | 'defender' | 'teammate'
  const [featureOptions, setFeatureOptions] = useState(null);
  const [apiOnline, setApiOnline] = useState(false);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState('params'); // 'params' | 'log'

  // Totales
  const totalXg = shots.reduce((sum, s) => sum + s.xg, 0);
  const totalShots = shots.length;

  // Health check y opciones al montar
  useEffect(() => {
    checkHealth().then(setApiOnline);
    getFeatureOptions().then(setFeatureOptions).catch(() => {});
    // Re-check periodically
    const interval = setInterval(() => checkHealth().then(setApiOnline), 15000);
    return () => clearInterval(interval);
  }, []);

  // Click en el campo → predecir
  const handlePitchClick = useCallback(async (x, y) => {
    if (!apiOnline) {
      setError('El servidor API no está disponible. Iniciá el backend con: uvicorn api.server:app');
      setTimeout(() => setError(null), 5000);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const shotData = {
        ...params, x, y,
        players: players.map(({ x, y, teammate, goalkeeper }) => ({ x, y, teammate, goalkeeper })),
      };
      const result = await predictXg(shotData);
      const isPenalty = result.model_used === 'penalty';
      const newShot = {
        id: uid(),
        // un penal siempre se tira desde el punto de penal
        x: isPenalty ? result.geometry.x : x,
        y: isPenalty ? result.geometry.y : y,
        xg: result.xg,
        modelUsed: result.model_used,
        nPlayers: players.length,
        params: { ...shotData },
        timestamp: new Date().toLocaleTimeString(),
      };
      setShots(prev => [...prev, newShot]);
      setLastShot(newShot);
    } catch (err) {
      setError(err.message);
      setTimeout(() => setError(null), 5000);
    } finally {
      setLoading(false);
    }
  }, [params, players, apiOnline]);

  // Jugadores del freeze frame
  const addPlayer = useCallback((kind, x, y) => {
    setPlayers(prev => {
      if (kind === 'gk') {
        // un solo portero rival: si ya existe, se mueve
        const rest = prev.filter(p => !p.goalkeeper);
        return [...rest, { id: uid(), x, y, teammate: false, goalkeeper: true }];
      }
      if (prev.length >= 21) return prev;
      return [...prev, { id: uid(), x, y, teammate: kind === 'teammate', goalkeeper: false }];
    });
  }, []);

  const movePlayer = useCallback((id, x, y) => {
    setPlayers(prev => prev.map(p => (p.id === id ? { ...p, x, y } : p)));
  }, []);

  const removePlayer = useCallback((id) => {
    setPlayers(prev => prev.filter(p => p.id !== id));
  }, []);

  const deleteShot = useCallback((id) => {
    setShots(prev => prev.filter(s => s.id !== id));
    setLastShot(prev => (prev?.id === id ? null : prev));
  }, []);

  const clearAll = useCallback(() => {
    setShots([]);
    setLastShot(null);
  }, []);

  return (
    <div className="app">
      {/* Header */}
      <header className="app-header">
        <div className="app-logo">
          <div className="app-logo-icon">⚽</div>
          <div>
            <h1>xG Simulator</h1>
            <span>Expected Goals — Modelo con StatsBomb Open Data</span>
          </div>
        </div>
        <div className="app-header-stats">
          <div className="header-stat">
            <span className="header-stat-label">Tiros</span>
            <span className="header-stat-value">{totalShots}</span>
          </div>
          <div className="header-stat">
            <span className="header-stat-label">xG Total</span>
            <span className="header-stat-value xg">{formatXg(totalXg)}</span>
          </div>
          <div className="header-stat">
            <span className="header-stat-label">
              API <span className={`status-dot ${apiOnline ? 'online' : 'offline'}`} />
            </span>
            <span className="header-stat-value" style={{ fontSize: '0.8rem', color: apiOnline ? 'var(--accent-success)' : 'var(--accent-danger)' }}>
              {apiOnline ? 'Online' : 'Offline'}
            </span>
          </div>
        </div>
      </header>

      {/* Error banner */}
      {error && (
        <div className="error-banner">
          <span>⚠️</span>
          {error}
        </div>
      )}

      {/* Main content */}
      <main className="app-content">
        {/* Pitch area */}
        <div className="pitch-area">
          <Pitch
            shots={shots}
            onPitchClick={handlePitchClick}
            lastShot={lastShot}
            loading={loading}
            players={players}
            mode={mode}
            onModeChange={setMode}
            onAddPlayer={addPlayer}
            onMovePlayer={movePlayer}
            onRemovePlayer={removePlayer}
            onClearPlayers={() => setPlayers([])}
          />
          {loading && (
            <div className="pitch-hint" style={{ opacity: 1 }}>
              <div className="spinner" />
              Calculando xG...
            </div>
          )}
        </div>

        {/* Sidebar */}
        <aside className="sidebar">
          {/* Tabs */}
          <div className="panel-tabs">
            <button
              className={`panel-tab ${activeTab === 'params' ? 'active' : ''}`}
              onClick={() => setActiveTab('params')}
            >
              ⚙️ Parámetros
            </button>
            <button
              className={`panel-tab ${activeTab === 'log' ? 'active' : ''}`}
              onClick={() => setActiveTab('log')}
            >
              📊 Registro
              {totalShots > 0 && <span className="panel-badge">{totalShots}</span>}
            </button>
          </div>

          {/* Tab content */}
          {activeTab === 'params' ? (
            <div style={{ flex: 1, overflowY: 'auto' }}>
              <ShotPanel
                params={params}
                setParams={setParams}
                featureOptions={featureOptions}
              />
            </div>
          ) : (
            <ShotLog
              shots={shots}
              onDeleteShot={deleteShot}
              onClearAll={clearAll}
            />
          )}
        </aside>
      </main>
    </div>
  );
}
