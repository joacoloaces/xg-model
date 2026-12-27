/**
 * Utilidades compartidas para el simulador de xG.
 */

/** Clasifica un xG en una clase de color CSS. */
export function xgColorClass(xg) {
  if (xg < 0.05) return 'xg-very-low';
  if (xg < 0.15) return 'xg-low';
  if (xg < 0.35) return 'xg-medium';
  if (xg < 0.60) return 'xg-high';
  return 'xg-very-high';
}

/** Color hex para un valor de xG (para SVG). */
export function xgColor(xg) {
  if (xg < 0.05) return '#6ee7b7';
  if (xg < 0.15) return '#fcd34d';
  if (xg < 0.35) return '#fb923c';
  if (xg < 0.60) return '#f87171';
  return '#ef4444';
}

/** Formatea xG con decimales fijos. */
export function formatXg(xg) {
  return xg.toFixed(4);
}

/** Genera un ID único simple. */
let idCounter = 0;
export function uid() {
  return `shot-${Date.now()}-${++idCounter}`;
}

/** Valores por defecto para un nuevo tiro. */
export function defaultShotParams() {
  return {
    minute: 45,
    period: 1,
    under_pressure: false,
    shot_first_time: false,
    shot_one_on_one: false,
    shot_open_goal: false,
    shot_redirect: false,
    shot_follows_dribble: false,
    shot_aerial_won: false,
    play_pattern: 'Regular Play',
    shot_body_part: 'Right Foot',
    shot_technique: 'Normal',
    shot_type: 'Open Play',
    score_diff: 0,
    secs_since_prev_event: 5.0,
    poss_elapsed_s: 10.0,
    poss_n_passes: 3,
    poss_progress_x: 30.0,
    secs_since_team_last_shot: 120.0,
    carry_length: 0.0,
    has_key_pass: true,
    kp_length: 10.0,
    kp_angle: 0.5,
    kp_start_x: 90.0,
    kp_start_y: 40.0,
    kp_cross: false,
    kp_through_ball: false,
    kp_cut_back: false,
    kp_switch: false,
    prev_same_team: true,
    prev_type: 'Pass',
    kp_height: 'Ground Pass',
    kp_type: 'None',
    kp_technique: 'None',
  };
}
