import { formatXg, xgColor, xgColorClass } from '../utils';

/**
 * Tabla de tiros acumulados con xG individual y total.
 */

export default function ShotLog({ shots, onDeleteShot, onClearAll }) {
  const totalXg = shots.reduce((sum, s) => sum + s.xg, 0);

  return (
    <>
      {/* Header */}
      <div className="panel-header" style={{ padding: '12px 16px', borderBottom: '1px solid var(--border-subtle)' }}>
        <span className="panel-title">
          <span className="panel-title-icon">📊</span>
          Registro de tiros
          {shots.length > 0 && <span className="panel-badge">{shots.length}</span>}
        </span>
        {shots.length > 0 && (
          <button className="btn btn-danger btn-sm" onClick={onClearAll}>
            Limpiar
          </button>
        )}
      </div>

      {/* Table */}
      <div className="shot-log">
        {shots.length === 0 ? (
          <div className="shot-log-empty">
            <div className="shot-log-empty-icon">🎯</div>
            <div>No hay tiros registrados</div>
            <div style={{ marginTop: 4, fontSize: '0.7rem' }}>
              Hacé click en el campo para simular
            </div>
          </div>
        ) : (
          <table className="shot-log-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Pos</th>
                <th>Parte</th>
                <th title="FF = con posiciones de jugadores">Mod.</th>
                <th>xG</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {shots.map((shot, i) => (
                <tr key={shot.id}>
                  <td style={{ color: 'var(--text-muted)', fontFamily: "'JetBrains Mono', monospace" }}>
                    {i + 1}
                  </td>
                  <td style={{ fontFamily: "'JetBrains Mono', monospace", fontSize: '0.7rem' }}>
                    ({shot.x}, {shot.y})
                  </td>
                  <td style={{ fontSize: '0.7rem' }}>
                    {shot.params?.shot_body_part === 'Right Foot' ? '🦶R' :
                     shot.params?.shot_body_part === 'Left Foot' ? '🦶L' :
                     shot.params?.shot_body_part === 'Head' ? '🗣️' : '❓'}
                  </td>
                  <td style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}
                      title={shot.modelUsed === 'full' ? `Con ${shot.nPlayers} jugadores colocados` : 'Sin posiciones'}>
                    {shot.modelUsed === 'penalty' ? 'PEN' : shot.modelUsed === 'full' ? `FF·${shot.nPlayers}` : '—'}
                  </td>
                  <td className={`shot-xg-cell ${xgColorClass(shot.xg)}`}>
                    <span className="shot-xg-dot" style={{ background: xgColor(shot.xg) }} />
                    {formatXg(shot.xg)}
                  </td>
                  <td>
                    <button className="shot-delete" onClick={() => onDeleteShot(shot.id)} title="Eliminar tiro">
                      ✕
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* Total xG footer */}
      {shots.length > 0 && (
        <div className="total-xg-bar">
          <span className="total-xg-label">
            Total xG ({shots.length} {shots.length === 1 ? 'tiro' : 'tiros'})
          </span>
          <span className="total-xg-value">{totalXg.toFixed(4)}</span>
        </div>
      )}
    </>
  );
}
