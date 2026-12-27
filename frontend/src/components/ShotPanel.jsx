import { useState } from 'react';

/**
 * Panel lateral con controles para configurar los parámetros del tiro.
 * Dividido en secciones colapsables: Tiro, Contexto, Defensa/Portero.
 */

function CollapsibleSection({ title, icon, defaultOpen = true, children }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <>
      <div className="section-divider" onClick={() => setOpen(!open)}>
        <span className={`section-divider-icon ${open ? 'open' : ''}`}>▶</span>
        <span className="section-divider-text">{icon} {title}</span>
      </div>
      <div className={`collapsible-content ${open ? 'open' : ''}`}>
        <div className="panel">
          {children}
        </div>
      </div>
    </>
  );
}

function Toggle({ label, checked, onChange }) {
  return (
    <button
      type="button"
      className={`toggle-chip ${checked ? 'active' : ''}`}
      onClick={() => onChange(!checked)}
    >
      {label}
    </button>
  );
}

function Slider({ label, value, onChange, min, max, step = 1, unit = '' }) {
  return (
    <div className="slider-group">
      <div className="slider-header">
        <span className="slider-label">{label}</span>
        <span className="slider-value">{value}{unit}</span>
      </div>
      <input
        type="range"
        min={min} max={max} step={step}
        value={value}
        onChange={e => onChange(parseFloat(e.target.value))}
      />
    </div>
  );
}

function Select({ label, value, onChange, options }) {
  return (
    <div className="form-group">
      <label className="form-label">{label}</label>
      <select className="form-select" value={value} onChange={e => onChange(e.target.value)}>
        {options.map(opt => (
          <option key={opt} value={opt}>{opt}</option>
        ))}
      </select>
    </div>
  );
}

export default function ShotPanel({ params, setParams, featureOptions }) {
  const set = (key) => (val) => setParams(prev => ({ ...prev, [key]: val }));

  const opts = featureOptions || {
    play_pattern: ['Regular Play', 'From Corner', 'From Free Kick', 'From Throw In', 'From Counter', 'Other'],
    shot_body_part: ['Right Foot', 'Left Foot', 'Head', 'Other'],
    shot_technique: ['Normal', 'Volley', 'Half Volley', 'Lob', 'Backheel', 'Diving Header', 'Overhead Kick'],
    shot_type: ['Open Play', 'Free Kick', 'Corner', 'Kick Off', 'Penalty'],
    prev_type: ['Pass', 'Carry', 'Dribble', 'Clearance', 'Interception', 'None'],
    kp_height: ['Ground Pass', 'Low Pass', 'High Pass', 'None'],
    kp_type: ['None', 'Through Ball', 'Cross', 'Cut Back', 'Switch'],
    kp_technique: ['None', 'Inswinging', 'Outswinging', 'Straight'],
  };

  return (
    <>
      {/* === TIRO === */}
      <CollapsibleSection title="Parámetros del tiro" icon="⚽" defaultOpen={true}>
        <div className="form-row">
          <Select label="Parte del cuerpo" value={params.shot_body_part} onChange={set('shot_body_part')} options={opts.shot_body_part} />
          <Select label="Técnica" value={params.shot_technique} onChange={set('shot_technique')} options={opts.shot_technique} />
        </div>
        <div className="form-row">
          <Select label="Tipo de jugada" value={params.play_pattern} onChange={set('play_pattern')} options={opts.play_pattern} />
          <Select label="Tipo de tiro" value={params.shot_type} onChange={set('shot_type')} options={opts.shot_type} />
        </div>

        <div style={{ marginTop: '8px' }}>
          <label className="form-label">Situación</label>
          <div className="toggle-grid">
            <Toggle label="Bajo presión" checked={params.under_pressure} onChange={set('under_pressure')} />
            <Toggle label="First time" checked={params.shot_first_time} onChange={set('shot_first_time')} />
            <Toggle label="Mano a mano" checked={params.shot_one_on_one} onChange={set('shot_one_on_one')} />
            <Toggle label="Arco vacío" checked={params.shot_open_goal} onChange={set('shot_open_goal')} />
            <Toggle label="Redirect" checked={params.shot_redirect} onChange={set('shot_redirect')} />
            <Toggle label="Post regate" checked={params.shot_follows_dribble} onChange={set('shot_follows_dribble')} />
            <Toggle label="Aéreo" checked={params.shot_aerial_won} onChange={set('shot_aerial_won')} />
          </div>
        </div>

        <div style={{ marginTop: '10px' }}>
          <div className="form-row">
            <Slider label="Minuto" value={params.minute} onChange={set('minute')} min={0} max={120} unit="'" />
            <Slider label="Periodo" value={params.period} onChange={set('period')} min={1} max={4} />
          </div>
          <Slider label="Dif. de goles" value={params.score_diff} onChange={set('score_diff')} min={-5} max={5} />
        </div>
      </CollapsibleSection>

      {/* === DEFENSA / PORTERO === */}
      <CollapsibleSection title="Defensa y portero" icon="🧤" defaultOpen={true}>
        <p className="panel-help">
          Colocá al <b>portero</b>, los <b>defensores</b> y los <b>compañeros</b> directamente en el
          campo con la barra de arriba. Se pueden arrastrar; doble click (o click derecho) los quita.
        </p>
        <p className="panel-help">
          Con jugadores colocados se usa el <b>modelo completo</b> (cono de tiro, portería visible,
          posición del portero…). Sin jugadores se usa el <b>modelo sin freeze frame</b>, que da el
          xG medio para esa situación.
        </p>
      </CollapsibleSection>

      {/* === CONTEXTO === */}
      <CollapsibleSection title="Contexto de la jugada" icon="📋" defaultOpen={false}>
        <div className="form-row">
          <Select label="Acción previa" value={params.prev_type} onChange={set('prev_type')} options={opts.prev_type} />
          <Select label="Altura del pase" value={params.kp_height} onChange={set('kp_height')} options={opts.kp_height} />
        </div>
        <div className="form-row">
          <Select label="Tipo pase clave" value={params.kp_type} onChange={set('kp_type')} options={opts.kp_type} />
          <Select label="Técnica pase" value={params.kp_technique} onChange={set('kp_technique')} options={opts.kp_technique} />
        </div>

        <div style={{ marginTop: '6px' }}>
          <label className="form-label">Pase clave</label>
          <div className="toggle-grid">
            <Toggle label="Hay pase clave" checked={params.has_key_pass} onChange={set('has_key_pass')} />
            <Toggle label="Centro" checked={params.kp_cross} onChange={set('kp_cross')} />
            <Toggle label="Pase filtrado" checked={params.kp_through_ball} onChange={set('kp_through_ball')} />
            <Toggle label="Cut-back" checked={params.kp_cut_back} onChange={set('kp_cut_back')} />
            <Toggle label="Cambio juego" checked={params.kp_switch} onChange={set('kp_switch')} />
          </div>
        </div>

        <div style={{ marginTop: '8px' }}>
          <Slider label="Seg. desde evento previo" value={params.secs_since_prev_event} onChange={set('secs_since_prev_event')} min={0} max={30} step={1} unit="s" />
          <Slider label="Duración posesión" value={params.poss_elapsed_s} onChange={set('poss_elapsed_s')} min={0} max={60} step={1} unit="s" />
          <Slider label="Pases en posesión" value={params.poss_n_passes} onChange={set('poss_n_passes')} min={0} max={20} />
          <Slider label="Progresión X" value={params.poss_progress_x} onChange={set('poss_progress_x')} min={0} max={60} step={1} unit=" yd" />
          <Slider label="Longitud conducción" value={params.carry_length} onChange={set('carry_length')} min={0} max={30} step={0.5} unit=" yd" />
        </div>
      </CollapsibleSection>
    </>
  );
}
