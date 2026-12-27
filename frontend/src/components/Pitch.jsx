import { useRef, useState, useCallback } from 'react';
import { xgColor, formatXg } from '../utils';

/**
 * Campo de fútbol interactivo (SVG).
 * Coordenadas StatsBomb: 120x80 yardas. Portería en x=120, postes y=36/y=44.
 * Solo se muestra la mitad ofensiva (x >= 55) para mayor detalle.
 *
 * Modos:
 *   shot      click = tirar desde ese punto
 *   gk        click = colocar el portero rival (solo uno; se mueve si ya existe)
 *   defender  click = añadir un defensor rival
 *   teammate  click = añadir un compañero
 * En cualquier modo: arrastrar un jugador lo mueve; doble click o click derecho lo quita.
 */

const FIELD_X_MIN = 55;
const FIELD_X_MAX = 122;
const FIELD_Y_MIN = -2;
const FIELD_Y_MAX = 82;
const VB_W = FIELD_X_MAX - FIELD_X_MIN;
const VB_H = FIELD_Y_MAX - FIELD_Y_MIN;
const PLAYER_R = 1.1;

const MODES = [
  { id: 'shot', label: '⚽ Tirar' },
  { id: 'gk', label: '🧤 Portero' },
  { id: 'defender', label: '🛡️ Defensor' },
  { id: 'teammate', label: '👕 Compañero' },
];

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const round1 = (v) => Math.round(v * 10) / 10;

function playerStyle(p) {
  if (p.goalkeeper) return { fill: '#facc15', stroke: '#713f12' };
  if (p.teammate) return { fill: '#60a5fa', stroke: '#1e3a8a' };
  return { fill: '#f87171', stroke: '#7f1d1d' };
}

export default function Pitch({
  shots, onPitchClick, lastShot, loading,
  players, mode, onModeChange, onAddPlayer, onMovePlayer, onRemovePlayer, onClearPlayers,
}) {
  const svgRef = useRef(null);
  const dragRef = useRef(null);   // { id, moved }
  const [hoverCoord, setHoverCoord] = useState(null);

  const getSvgCoords = useCallback((e) => {
    const svg = svgRef.current;
    if (!svg) return null;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const ctm = svg.getScreenCTM();
    if (!ctm) return null;
    const p = pt.matrixTransform(ctm.inverse());
    return { x: p.x, y: p.y };
  }, []);

  const inField = (c) => c && c.x >= 60 && c.x <= 120 && c.y >= 0 && c.y <= 80;

  const handleClick = useCallback((e) => {
    if (dragRef.current) {   // el click viene de soltar un jugador (arrastrado o no): no es un tiro
      dragRef.current = null;
      return;
    }
    const c = getSvgCoords(e);
    if (!inField(c)) return;
    const x = round1(c.x), y = round1(c.y);
    if (mode === 'shot') {
      if (!loading) onPitchClick(x, y);
    } else {
      onAddPlayer(mode, x, y);
    }
  }, [getSvgCoords, onPitchClick, onAddPlayer, loading, mode]);

  const handlePointerMove = useCallback((e) => {
    const c = getSvgCoords(e);
    if (dragRef.current && c && (e.buttons & 1)) {
      dragRef.current.moved = true;
      onMovePlayer(dragRef.current.id, round1(clamp(c.x, FIELD_X_MIN, 120)), round1(clamp(c.y, 0, 80)));
      return;
    }
    if (inField(c)) {
      setHoverCoord({ x: c.x, y: c.y });
    } else {
      setHoverCoord(null);
    }
  }, [getSvgCoords, onMovePlayer]);

  const startDrag = (id) => (e) => {
    e.stopPropagation();
    svgRef.current?.setPointerCapture?.(e.pointerId);
    dragRef.current = { id, moved: false };
  };

  const endDrag = (e) => {
    // dragRef se limpia en el click que sigue al pointerup (para no confundirlo con un tiro)
    svgRef.current?.releasePointerCapture?.(e.pointerId);
  };

  const removePlayer = (id) => (e) => {
    e.preventDefault();
    e.stopPropagation();
    onRemovePlayer(id);
  };

  const showCone = mode === 'shot' && hoverCoord && !loading;

  return (
    <div className="pitch-container">
      {/* Barra de herramientas */}
      <div className="pitch-toolbar">
        {MODES.map(m => (
          <button
            key={m.id}
            type="button"
            className={`toggle-chip ${mode === m.id ? 'active' : ''}`}
            onClick={() => onModeChange(m.id)}
          >
            {m.label}
          </button>
        ))}
        {players.length > 0 && (
          <button type="button" className="toggle-chip" onClick={onClearPlayers}>
            🧹 Quitar jugadores ({players.length})
          </button>
        )}
      </div>

      <svg
        ref={svgRef}
        className={`pitch-svg mode-${mode}`}
        viewBox={`${FIELD_X_MIN} ${FIELD_Y_MIN} ${VB_W} ${VB_H}`}
        preserveAspectRatio="xMidYMid meet"
        onClick={handleClick}
        onPointerMove={handlePointerMove}
        onPointerUp={endDrag}
        onMouseLeave={() => setHoverCoord(null)}
      >
        <defs>
          <pattern id="grass" patternUnits="userSpaceOnUse" width="4" height="80">
            <rect width="2" height="80" fill="#1a6b3c" />
            <rect x="2" width="2" height="80" fill="#1e7a44" opacity="0.3" />
          </pattern>
          <linearGradient id="goalGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#fff" stopOpacity="0.9" />
            <stop offset="100%" stopColor="#fff" stopOpacity="0.4" />
          </linearGradient>
          <filter id="shotGlow" x="-100%" y="-100%" width="300%" height="300%">
            <feGaussianBlur stdDeviation="0.6" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
          <radialGradient id="dangerZone" cx="120" cy="40" r="30" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#ef4444" stopOpacity="0.08" />
            <stop offset="100%" stopColor="#ef4444" stopOpacity="0" />
          </radialGradient>
        </defs>

        <rect x={FIELD_X_MIN} y={FIELD_Y_MIN} width={VB_W} height={VB_H} fill="url(#grass)" />
        <circle cx="120" cy="40" r="30" fill="url(#dangerZone)" />

        {/* Líneas */}
        <rect x="60" y="0" width="60" height="80" className="pitch-line" />
        <line x1="60" y1="0" x2="60" y2="80" className="pitch-line" />
        <path d="M 60,30 A 10,10 0 0,1 60,50" className="pitch-line" />
        <rect x="102" y="18" width="18" height="44" className="pitch-line" />
        <rect x="114" y="30" width="6" height="20" className="pitch-line" />
        <circle cx="108" cy="40" r="0.4" fill="rgba(255,255,255,0.8)" />
        <path d="M 102,33.5 A 10,10 0 0,0 102,46.5" className="pitch-line" />

        {/* Portería */}
        <rect x="120" y="36" width="2.5" height="8" fill="none" stroke="url(#goalGrad)" strokeWidth="0.5" />
        {[36, 38, 40, 42, 44].map(y => (
          <line key={y} x1="120.5" y1={y} x2="122.5" y2={y} stroke="rgba(255,255,255,0.2)" strokeWidth="0.15" />
        ))}
        <line x1="121" y1="36" x2="121" y2="44" stroke="rgba(255,255,255,0.2)" strokeWidth="0.15" />
        <line x1="122" y1="36" x2="122" y2="44" stroke="rgba(255,255,255,0.2)" strokeWidth="0.15" />
        <circle cx="120" cy="36" r="0.35" fill="#fff" />
        <circle cx="120" cy="44" r="0.35" fill="#fff" />

        {[10, 20, 30].map(r => (
          <path
            key={r}
            d={`M ${120 - r},${40 - r * 0.8} A ${r},${r} 0 0,1 ${120 - r},${40 + r * 0.8}`}
            className="pitch-line-thin"
            opacity="0.2"
          />
        ))}

        {/* Cono de tiro (zona en la que un jugador tapa la portería) */}
        {showCone && (
          <polygon
            points={`${hoverCoord.x},${hoverCoord.y} 120,36 120,44`}
            className="shot-cone"
          />
        )}

        {/* Tiros */}
        {shots.map((shot, i) => {
          const color = xgColor(shot.xg);
          const isLatest = i === shots.length - 1;
          return (
            <g key={shot.id} className="shot-marker">
              {isLatest && (
                <circle cx={shot.x} cy={shot.y} className="shot-marker-ring" stroke={color} r="1.5" />
              )}
              <circle
                cx={shot.x} cy={shot.y}
                r={isLatest ? 1.8 : 1.3}
                fill={color}
                fillOpacity={isLatest ? 0.9 : 0.7}
                className={`shot-marker-circle ${isLatest ? 'shot-marker-new' : ''}`}
                filter={isLatest ? 'url(#shotGlow)' : undefined}
              />
              <title>{`xG: ${formatXg(shot.xg)} | (${shot.x}, ${shot.y})`}</title>
            </g>
          );
        })}

        {/* Jugadores del freeze frame */}
        {players.map(p => {
          const st = playerStyle(p);
          return (
            <g
              key={p.id}
              className="player-marker"
              onPointerDown={startDrag(p.id)}
              onDoubleClick={removePlayer(p.id)}
              onContextMenu={removePlayer(p.id)}
              onClick={(e) => { e.stopPropagation(); dragRef.current = null; }}
            >
              <circle cx={p.x} cy={p.y} r={PLAYER_R} fill={st.fill} stroke={st.stroke} strokeWidth="0.3" />
              {p.goalkeeper && (
                <text x={p.x} y={p.y + 0.45} textAnchor="middle" className="player-label">GK</text>
              )}
              <title>
                {`${p.goalkeeper ? 'Portero' : p.teammate ? 'Compañero' : 'Defensor'} (${p.x}, ${p.y}) — arrastrá para mover, doble click para quitar`}
              </title>
            </g>
          );
        })}

        {/* Cruz del cursor */}
        {hoverCoord && !loading && (
          <>
            <line x1={hoverCoord.x - 1.5} y1={hoverCoord.y} x2={hoverCoord.x + 1.5} y2={hoverCoord.y}
              stroke="rgba(255,255,255,0.4)" strokeWidth="0.2" />
            <line x1={hoverCoord.x} y1={hoverCoord.y - 1.5} x2={hoverCoord.x} y2={hoverCoord.y + 1.5}
              stroke="rgba(255,255,255,0.4)" strokeWidth="0.2" />
          </>
        )}
      </svg>

      {hoverCoord && (
        <div
          className="coord-tooltip"
          style={{
            left: `${((hoverCoord.x - FIELD_X_MIN) / VB_W) * 100}%`,
            top: `${((hoverCoord.y - FIELD_Y_MIN) / VB_H) * 100}%`,
          }}
        >
          ({hoverCoord.x.toFixed(1)}, {hoverCoord.y.toFixed(1)})
        </div>
      )}

      {lastShot && (
        <div className="xg-result-overlay">
          <div className="xg-result-label">Expected Goals</div>
          <div className="xg-result-value" style={{ color: xgColor(lastShot.xg) }}>
            {formatXg(lastShot.xg)}
          </div>
          <div className="xg-result-bar">
            <div
              className="xg-result-bar-fill"
              style={{
                width: `${Math.min(lastShot.xg * 100, 100)}%`,
                background: `linear-gradient(90deg, ${xgColor(lastShot.xg)}, ${xgColor(Math.min(lastShot.xg + 0.1, 1))})`,
              }}
            />
          </div>
          <div className="xg-result-detail">
            ≈ {Math.round(lastShot.xg * 100)}% probabilidad de gol
          </div>
          <div className={`model-badge ${lastShot.modelUsed === 'simple' ? 'simple' : 'full'}`}>
            {lastShot.modelUsed === 'penalty'
              ? 'Penal: conversión histórica (StatsBomb, sin tandas)'
              : lastShot.modelUsed === 'full'
                ? `Con posiciones (${lastShot.nPlayers} jugadores)`
                : 'Sin posiciones: xG medio para esa situación'}
          </div>
        </div>
      )}

      {shots.length === 0 && (
        <div className="pitch-hint">
          <span className="pitch-hint-icon">⚽</span>
          {mode === 'shot'
            ? 'Hacé click en el campo para simular un tiro. Colocá portero y defensores para un xG más preciso.'
            : 'Hacé click para colocar jugadores; después elegí "Tirar".'}
        </div>
      )}
    </div>
  );
}
