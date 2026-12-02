/**
 * Centralized Plotly chart construction, validation and sanitization.
 *
 * This module is intentionally DOM-free so it can be unit/integration tested
 * in Node (see tests/charts.test.mjs) while being consumed by app.js in the
 * browser.
 *
 * Root cause history: Plotly 2.27's `cleanData` does
 *     "marker" in trace && m(trace.marker, "line")
 * where m(t, k) is `k in t && ...`. A trace that *owns* a `marker` key whose
 * value is `undefined` (or `null`) therefore crashes Plotly with
 *     TypeError: Cannot use 'in' operator to search for 'line' in undefined
 * Every builder in this module guarantees that no trace ever contains a key
 * with an `undefined` value, and `sanitizeTrace` repairs/strips such keys
 * defensively for foreign input.
 */

// ============================================================================
// Channel palette (visual design — keep in sync with styles.css accents)
// ============================================================================

export const CHANNEL_COLORS = [
  '#58a6ff', '#f78166', '#3fb950', '#d2a8ff',
  '#ffa657', '#79b8ff', '#a371f7', '#ff7b72',
];

export function getChannelColor(index) {
  const i = Number.isInteger(index) && index >= 0 ? index : 0;
  return CHANNEL_COLORS[i % CHANNEL_COLORS.length];
}

// ============================================================================
// Schema constants (Plotly scatter trace)
// ============================================================================

const VALID_MODES = new Set([
  'lines', 'markers', 'lines+markers', 'text', 'none',
  'lines+text', 'markers+text', 'lines+markers+text',
]);

const VALID_DASHES = new Set([
  'solid', 'dot', 'dash', 'dashdot',
  'longdash', 'longdashdot', 'dashdotdot', 'longdashdotdot', '',
]);

const VALID_VISIBILITIES = new Set([true, false, 'legendonly', 'reversed', 'reversed+legendonly']);

const DROP = Symbol('drop');

// ============================================================================
// Low-level sanitization
// ============================================================================

function isPlainObject(v) {
  return v !== null && typeof v === 'object' && !Array.isArray(v) &&
    Object.getPrototypeOf(v) === Object.prototype;
}

/** Finite number, or null (renders as a gap in Plotly). */
export function toPoint(v) {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

/** Range helper: [start, start+1, ..., start+len-1]. */
export function xRange(start, len) {
  const out = [];
  for (let i = 0; i < len; i++) out.push(start + i);
  return out;
}

function sanitizeArrayElement(el) {
  if (el === undefined || el === null) return null;
  if (typeof el === 'number' && !Number.isFinite(el)) return null;
  if (isPlainObject(el)) return sanitizeObject(el);
  if (Array.isArray(el)) return el.map(sanitizeArrayElement);
  return el;
}

function sanitizeValue(value, key) {
  if (value === undefined) return DROP;
  if (typeof value === 'function' || typeof value === 'symbol') return DROP;
  if (typeof value === 'number' && !Number.isFinite(value)) {
    // Non-finite scalar attribute: drop it so Plotly's default applies.
    // (Non-finite *array elements* are handled in sanitizeArrayElement.)
    return DROP;
  }
  if (value === null) {
    // `null` on an object property means "unset" — drop the key entirely.
    // Plotly's cleanData dereferences attribute containers with the `in`
    // operator and Object.keys(), so `marker: null` / `line: null` crash it.
    // (null *elements inside arrays* are kept — they render as gaps.)
    return DROP;
  }
  if (Array.isArray(value)) return value.map(sanitizeArrayElement);
  if (isPlainObject(value)) return sanitizeObject(value);
  return value;
}

/**
 * Deep-copies a plain structure, removing:
 *  - any key whose value is `undefined` (the exact production crash trigger)
 *  - any key whose value is `null` when Plotly would dereference it
 *  - non-finite scalar attributes (NaN/Infinity)
 * and normalizing non-finite / undefined array elements to `null` (Plotly gap).
 * Never mutates the input.
 */
export function sanitizeObject(obj) {
  if (!isPlainObject(obj)) return null;
  const out = {};
  for (const key of Object.keys(obj)) {
    const v = sanitizeValue(obj[key], key);
    if (v !== DROP) out[key] = v;
  }
  return out;
}

/**
 * Coerces a data array to an array of finite numbers / nulls (Plotly gaps).
 * Accepts typed arrays and array-likes; returns [] for unusable input.
 */
export function sanitizeArray(arr) {
  if (Array.isArray(arr) || ArrayBuffer.isView(arr)) {
    return Array.from(arr, toPoint);
  }
  return [];
}

// ============================================================================
// Validation & repair of a single trace
// ============================================================================

function warn(msg, ...args) {
  // eslint-disable-next-line no-console
  console.warn(msg, ...args);
}

/**
 * Sanitizes + validates a single trace against Plotly's expected schema.
 *
 * - Repairs invalid `line` / `marker` / `mode` / `dash` / `visible` values
 *   with safe defaults (or drops them so Plotly's own defaults apply).
 * - Aligns x/y lengths (truncates to the shorter one).
 * - Returns a sanitized trace, or `null` when the trace is unusable.
 *
 * This never throws for malformed input; it reports via console.warn.
 */
export function validateTrace(trace, traceIndex = -1, context = '') {
  const tag = `validateTrace${context}${traceIndex >= 0 ? ` [${traceIndex}]` : ''}`;

  if (trace === null || trace === undefined) {
    warn(`${tag}: trace is null/undefined`);
    return null;
  }
  if (typeof trace !== 'object' || Array.isArray(trace)) {
    warn(`${tag}: trace is not a plain object (type: ${typeof trace})`);
    return null;
  }

  // Deep strip of undefined/null-container/non-finite values first.
  const t = sanitizeObject(trace);
  if (!t) {
    warn(`${tag}: trace could not be sanitized`);
    return null;
  }

  // --- type -------------------------------------------------------------
  if (t.type !== undefined && (typeof t.type !== 'string' || t.type.length === 0)) {
    delete t.type;
  }
  if (t.type === undefined) t.type = 'scatter';

  // --- x / y ------------------------------------------------------------
  if (!Array.isArray(t.x) || !Array.isArray(t.y)) {
    warn(`${tag}: x/y must be arrays (x: ${typeof t.x}, y: ${typeof t.y})`);
    return null;
  }
  if (t.x.length !== t.y.length) {
    warn(`${tag}: x/y length mismatch (x: ${t.x.length}, y: ${t.y.length}) — truncating`);
    const n = Math.min(t.x.length, t.y.length);
    t.x = t.x.slice(0, n);
    t.y = t.y.slice(0, n);
  }
  if (t.x.length === 0) {
    warn(`${tag}: x/y are empty`);
    return null;
  }
  if (!t.x.some(v => v !== null) || !t.y.some(v => v !== null)) {
    warn(`${tag}: no finite data points (all null)`);
    return null;
  }

  // --- mode -------------------------------------------------------------
  if (t.mode !== undefined) {
    if (typeof t.mode !== 'string' || !VALID_MODES.has(t.mode)) {
      warn(`${tag}: invalid mode "${t.mode}" — falling back to "lines"`);
      t.mode = 'lines';
    }
  } else {
    t.mode = 'lines';
  }

  // --- line -------------------------------------------------------------
  // A `line` value of null/undefined crashes Plotly's cleanData; repair it.
  if (t.line !== undefined && (typeof t.line !== 'object' || t.line === null || Array.isArray(t.line))) {
    warn(`${tag}: line is not an object — resetting`);
    delete t.line;
  }
  if (t.line === undefined) t.line = {};
  if (t.line.color !== undefined && (typeof t.line.color !== 'string' || t.line.color.length === 0)) {
    warn(`${tag}: invalid line.color "${t.line.color}" — dropped`);
    delete t.line.color;
  }
  if (t.line.width !== undefined &&
      (typeof t.line.width !== 'number' || !Number.isFinite(t.line.width) || t.line.width <= 0)) {
    warn(`${tag}: invalid line.width "${t.line.width}" — dropped`);
    delete t.line.width;
  }
  if (t.line.dash !== undefined && (typeof t.line.dash !== 'string' || !VALID_DASHES.has(t.line.dash))) {
    warn(`${tag}: invalid line.dash "${t.line.dash}" — dropped`);
    delete t.line.dash;
  }
  if (Object.keys(t.line).length === 0) delete t.line;

  // --- marker -----------------------------------------------------------
  if (t.marker !== undefined) {
    if (typeof t.marker !== 'object' || t.marker === null || Array.isArray(t.marker)) {
      warn(`${tag}: marker is not an object — dropped`);
      delete t.marker;
    } else {
      if (t.marker.size !== undefined &&
          (typeof t.marker.size !== 'number' || !Number.isFinite(t.marker.size) || t.marker.size <= 0)) {
        delete t.marker.size;
      }
      if (t.marker.symbol !== undefined && typeof t.marker.symbol !== 'string') {
        delete t.marker.symbol;
      }
      if (t.marker.color !== undefined &&
          (typeof t.marker.color !== 'string' && typeof t.marker.color !== 'number')) {
        delete t.marker.color;
      }
      if (Object.keys(t.marker).length === 0) delete t.marker;
    }
  }

  // --- visibility -------------------------------------------------------
  if (t.visible !== undefined && !VALID_VISIBILITIES.has(t.visible)) {
    warn(`${tag}: invalid visible "${t.visible}" — dropped`);
    delete t.visible;
  }

  // --- name -------------------------------------------------------------
  if (t.name !== undefined && (typeof t.name !== 'string' && typeof t.name !== 'number')) {
    delete t.name;
  }

  // --- hovertemplate must be a string -----------------------------------
  if (t.hovertemplate !== undefined && typeof t.hovertemplate !== 'string') {
    delete t.hovertemplate;
  }

  return t;
}

/**
 * Sanitizes and validates an array of traces. Returns only usable traces.
 * Accepts a non-array input gracefully (returns [] with a warning).
 */
export function validateTraces(traces, context = '') {
  if (!Array.isArray(traces)) {
    warn(`validateTraces${context}: traces is not an array (${typeof traces})`);
    return [];
  }

  const validTraces = [];
  const invalidIndices = [];

  traces.forEach((trace, index) => {
    const cleaned = validateTrace(trace, index, context);
    if (cleaned) validTraces.push(cleaned);
    else invalidIndices.push(index);
  });

  if (invalidIndices.length > 0) {
    warn(`validateTraces${context}: filtered out ${invalidIndices.length} invalid trace(s) at indices: ${invalidIndices.join(', ')}`);
  }

  return validTraces;
}

// ============================================================================
// Dataset helpers (DOM-free counterpart of api.js validateData)
// ============================================================================

/** True when `data` is a non-empty 2-D numeric dataset (timesteps × channels). */
export function isValidDataset(data) {
  if (!Array.isArray(data) || data.length === 0) return false;
  if (!Array.isArray(data[0]) || data[0].length === 0) return false;
  const n = data[0].length;
  for (const row of data) {
    if (!Array.isArray(row) || row.length !== n) return false;
  }
  return true;
}

/** Normalizes a channel selection into a sorted, de-duplicated, in-range list. */
export function normalizeChannels(visibleChannels, nChannels) {
  const all = [];
  for (let i = 0; i < nChannels; i++) all.push(i);

  let selected;
  if (visibleChannels === undefined || visibleChannels === null) {
    selected = all;
  } else if (typeof visibleChannels === 'number') {
    selected = [visibleChannels];
  } else if (visibleChannels instanceof Set || Array.isArray(visibleChannels)) {
    selected = Array.from(visibleChannels);
  } else {
    selected = all;
  }

  const out = [];
  for (const ch of selected) {
    if (typeof ch === 'number' && Number.isInteger(ch) && ch >= 0 && ch < nChannels && !out.includes(ch)) {
      out.push(ch);
    } else if (selected !== all) {
      warn(`normalizeChannels: dropped invalid channel index ${ch}`);
    }
  }
  out.sort((a, b) => a - b);
  return out.length > 0 ? out : all;
}

// ============================================================================
// Trace builders
// ============================================================================

export function createHistoricalTrace(data, channel, color, name, visible = true) {
  const y = new Array(data.length);
  for (let i = 0; i < data.length; i++) {
    const row = data[i];
    y[i] = Array.isArray(row) ? toPoint(row[channel]) : null;
  }
  return {
    x: xRange(0, data.length),
    y,
    mode: 'lines',
    name,
    line: { color, width: 1.5 },
    legendgroup: `ch${channel}`,
    showlegend: visible,
    hovertemplate: `Time: %{x}<br>Value: %{y:.4f}<extra>${name}</extra>`,
    visible,
  };
}

/**
 * Builds a forecast/prediction trace.
 *
 * IMPORTANT: the `marker` key is only added when a real marker object is
 * supplied. Never assign `marker: undefined` — Plotly 2.27 crashes on traces
 * that own a `marker` key with an undefined/null value (see module header).
 */
export function createForecastTrace(x, y, channel, color, name, dash = 'solid', marker = null, visible = true) {
  const safeDash = VALID_DASHES.has(dash) ? dash : 'solid';
  const safeMarker = (marker && typeof marker === 'object' && !Array.isArray(marker))
    ? sanitizeObject(marker)
    : null;

  const trace = {
    x: sanitizeArray(x),
    y: sanitizeArray(y),
    mode: safeMarker ? 'lines+markers' : 'lines',
    name,
    line: { color, width: safeDash === 'solid' ? 2 : 1.5, dash: safeDash },
    legendgroup: `ch${channel}`,
    showlegend: visible,
    hovertemplate: `Time: %{x}<br>${name}: %{y:.4f}<extra></extra>`,
    visible,
  };

  if (safeMarker && Object.keys(safeMarker).length > 0) {
    trace.marker = safeMarker;
  }

  return trace;
}

/** Extracts one channel column from a window of rows; missing/invalid → null. */
export function extractChannel(rows, channel) {
  if (!Array.isArray(rows)) return null;
  return rows.map(row => (Array.isArray(row) ? toPoint(row[channel]) : null));
}

/**
 * Normalizes a "window" of results (predictions/targets: [samples][horizon][channels]
 * or future_forecast: [steps][channels]) into a rectangular array of rows, or
 * null when there is nothing usable.
 */
export function normalizeWindow(windowData, nChannels) {
  if (!Array.isArray(windowData) || windowData.length === 0) return null;

  let rows = windowData;
  let fromCube = false;

  // predictions/targets arrive as [samples, horizon, channels] — take last sample.
  if (Array.isArray(rows[0]) && Array.isArray(rows[0][0])) {
    rows = rows[rows.length - 1];
    fromCube = true;
    if (!Array.isArray(rows) || rows.length === 0) return null;
  }

  // Single flat sample: [channels] (or horizon values for a single channel).
  if (rows.length > 0 && typeof rows[0] === 'number') {
    if (nChannels === 1) {
      rows = rows.map(v => [v]);
    } else if (rows.length === nChannels) {
      rows = [rows];
    } else {
      warn(`normalizeWindow: cannot interpret flat sample of length ${rows.length} for ${nChannels} channel(s)`);
      return null;
    }
  }

  const gapRow = () => new Array(nChannels).fill(null);
  const out = [];
  for (const row of rows) {
    if (Array.isArray(row)) {
      if (nChannels === 1 && row.length > 1) {
        // Single channel receiving a flat horizon row [v1, v2, ...]
        for (const v of row) out.push([v]);
      } else if (row.length === 0) {
        // Empty row → aligned gap (keeps time alignment with other rows)
        out.push(gapRow());
      } else if (fromCube || row.length === nChannels) {
        // Cube rows are trusted as horizon windows (short rows simply lack
        // those channels → null gaps); flat rows must match the channel count.
        out.push(row);
      } else {
        warn('normalizeWindow: row length does not match channel count — gap', row);
        out.push(gapRow());
      }
    } else if (typeof row === 'number' && nChannels === 1) {
      out.push([row]);
    } else {
      // Malformed row → aligned gap instead of shifting later rows
      warn('normalizeWindow: malformed row replaced with a gap', row);
      out.push(gapRow());
    }
  }

  if (out.length === 0) return null;

  // A window with no finite value at all is equivalent to no window:
  // its trace would be dropped later anyway — skip it up front.
  const hasFinite = out.some(r => r.some(v => typeof v === 'number' && Number.isFinite(v)));
  return hasFinite ? out : null;
}

/**
 * Builds all traces for the dataset overview chart.
 * Returns [] for unusable input (callers render a placeholder).
 */
export function buildDatasetTraces(data, visibleChannels) {
  if (!isValidDataset(data)) {
    warn('buildDatasetTraces: invalid dataset');
    return [];
  }
  const nChannels = data[0].length;
  const channels = normalizeChannels(visibleChannels, nChannels);
  return channels.map(ch => createHistoricalTrace(
    data, ch, getChannelColor(ch), `Channel ${ch + 1}`, true,
  ));
}

/**
 * Builds all traces for the forecast chart: historical, last-sample
 * predictions/targets, and the future forecast — for every visible channel.
 * Missing/malformed result segments are skipped; missing values render as
 * gaps (null) instead of fabricated zeros or a crash.
 * Returns [] for unusable input (callers render a placeholder).
 */
export function buildForecastTraces(data, result, visibleChannels) {
  if (!isValidDataset(data)) {
    warn('buildForecastTraces: invalid dataset');
    return [];
  }
  const nChannels = data[0].length;
  const nTimesteps = data.length;
  const channels = normalizeChannels(visibleChannels, nChannels);
  const traces = [];

  const predWindow = normalizeWindow(result?.predictions, nChannels);
  const targetWindow = normalizeWindow(result?.targets, nChannels);
  const futureWindow = normalizeWindow(result?.future_forecast, nChannels);

  for (const ch of channels) {
    const color = getChannelColor(ch);

    // Historical data
    traces.push(createHistoricalTrace(data, ch, color, `Ch ${ch + 1} Historical`, true));

    // Predictions (last test sample)
    if (predWindow) {
      const pred = extractChannel(predWindow, ch);
      const start = nTimesteps - pred.length;
      traces.push(createForecastTrace(
        xRange(start, pred.length), pred, ch, color,
        `Ch ${ch + 1} Predicted`, 'dash', null, true,
      ));
    }

    // Targets (last test sample)
    if (targetWindow) {
      const target = extractChannel(targetWindow, ch);
      const start = nTimesteps - target.length;
      traces.push(createForecastTrace(
        xRange(start, target.length), target, ch, color,
        `Ch ${ch + 1} Actual`, 'dot', null, true,
      ));
    }

    // Future forecast (beyond the dataset)
    if (futureWindow) {
      const forecast = extractChannel(futureWindow, ch);
      traces.push(createForecastTrace(
        xRange(nTimesteps, forecast.length), forecast, ch, color,
        `Ch ${ch + 1} Forecast`, 'solid', { size: 5, symbol: 'diamond' }, true,
      ));
    }
  }

  return traces;
}

/**
 * Builds traces for the training-curves chart.
 * Metric series are only included when they are non-empty arrays whose length
 * matches the epoch axis (previously mismatched arrays produced invalid
 * traces that had to be silently filtered out).
 * Returns [] for unusable metrics (callers render a placeholder).
 */
export function buildTrainingTraces(metrics) {
  if (!metrics || typeof metrics !== 'object') {
    warn('buildTrainingTraces: metrics is missing');
    return [];
  }

  const trainLoss = Array.isArray(metrics.train_loss) ? sanitizeArray(metrics.train_loss) : [];
  if (trainLoss.length === 0) {
    warn('buildTrainingTraces: train_loss is missing or empty');
    return [];
  }

  const epochs = xRange(1, trainLoss.length);
  const n = trainLoss.length;
  const traces = [];

  const series = [
    { key: 'train_loss', name: 'Train Loss', color: '#58a6ff', width: 2, dash: 'solid', group: 'loss', visible: true },
    { key: 'val_loss', name: 'Val Loss', color: '#f78166', width: 2, dash: 'solid', group: 'loss', visible: true },
    { key: 'train_mae', name: 'Train MAE', color: '#58a6ff', width: 1.5, dash: 'dot', group: 'mae', visible: 'legendonly' },
    { key: 'val_mae', name: 'Val MAE', color: '#f78166', width: 1.5, dash: 'dot', group: 'mae', visible: 'legendonly' },
    { key: 'train_rmse', name: 'Train RMSE', color: '#58a6ff', width: 1.5, dash: 'dash', group: 'rmse', visible: 'legendonly' },
    { key: 'val_rmse', name: 'Val RMSE', color: '#f78166', width: 1.5, dash: 'dash', group: 'rmse', visible: 'legendonly' },
  ];

  for (const s of series) {
    const raw = metrics[s.key];
    if (!Array.isArray(raw)) {
      if (raw !== undefined && raw !== null) {
        warn(`buildTrainingTraces: ${s.key} is not an array — skipped`);
      }
      continue;
    }
    if (raw.length !== n) {
      warn(`buildTrainingTraces: ${s.key} length ${raw.length} != ${n} epochs — skipped`);
      continue;
    }
    const y = sanitizeArray(raw);
    traces.push({
      x: epochs,
      y,
      mode: 'lines',
      name: s.name,
      line: { color: s.color, width: s.width, dash: s.dash },
      legendgroup: s.group,
      visible: s.visible,
    });
  }

  // Best epoch marker
  const bestEpoch = metrics.best_epoch;
  const valLoss = Array.isArray(metrics.val_loss) ? sanitizeArray(metrics.val_loss) : [];
  const finiteValLoss = valLoss.filter(v => v !== null);
  if (Number.isInteger(bestEpoch) && bestEpoch > 0 && bestEpoch <= n && finiteValLoss.length > 0) {
    let min = Math.min(...finiteValLoss);
    let max = Math.max(...finiteValLoss);
    if (min === max) {
      // Keep the marker visible for flat validation curves.
      const pad = Math.max(Math.abs(min) * 0.05, 1e-9);
      min -= pad;
      max += pad;
    }
    traces.push({
      x: [bestEpoch, bestEpoch],
      y: [min, max],
      mode: 'lines',
      name: `Best Epoch (${bestEpoch})`,
      line: { color: '#8b949e', width: 1, dash: 'dash' },
      showlegend: true,
      hoverinfo: 'skip',
    });
  }

  return traces;
}

// ============================================================================
// Layouts
// ============================================================================

export function createLayout(title, height = 450) {
  return {
    title: { text: title, font: { size: 14, color: '#e6edf3' } },
    template: 'plotly_dark',
    paper_bgcolor: '#0d1117',
    plot_bgcolor: '#0d1117',
    font: { family: '-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif', size: 11, color: '#8b949e' },
    height,
    margin: { t: 50, b: 50, l: 60, r: 30 },
    hovermode: 'x unified',
    hoverlabel: { bgcolor: '#161b22', bordercolor: '#30363d', font: { size: 11, family: 'monospace' } },
    xaxis: {
      title: { text: 'Time Step', font: { size: 11 } },
      gridcolor: '#21262d',
      zerolinecolor: '#30363d',
      showspikes: true,
      spikecolor: '#30363d',
      spikethickness: 1,
      spikedash: 'dot',
    },
    yaxis: {
      title: { text: 'Value', font: { size: 11 } },
      gridcolor: '#21262d',
      zerolinecolor: '#30363d',
    },
    legend: {
      orientation: 'h',
      yanchor: 'bottom',
      y: 1.02,
      xanchor: 'right',
      x: 1,
      bgcolor: 'rgba(13,17,23,0.8)',
      bordercolor: '#30363d',
      borderwidth: 1,
      font: { size: 11 },
      itemsizing: 'constant',
    },
    modebar: {
      orientation: 'v',
      bgcolor: 'rgba(13,17,23,0.9)',
      color: '#8b949e',
      activecolor: '#58a6ff',
    },
  };
}

export function createTrainingLayout(height = 450) {
  const layout = createLayout('Training Curves', height);
  layout.yaxis.type = 'log';
  layout.yaxis.title.text = 'Value (log scale)';
  layout.legend.itemsizing = 'constant';
  return layout;
}

/** Layout used when there is nothing to plot — keeps the UI meaningful. */
export function createEmptyLayout(title, message, height = 450) {
  const layout = createLayout(title, height);
  layout.annotations = [{
    text: message,
    xref: 'paper',
    yref: 'paper',
    x: 0.5,
    y: 0.5,
    showarrow: false,
    font: { color: '#8b949e', size: 14 },
  }];
  layout.xaxis.visible = false;
  layout.yaxis.visible = false;
  return layout;
}
