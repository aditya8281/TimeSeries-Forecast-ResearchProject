/**
 * Regression tests for the Plotly chart-construction pipeline.
 *
 * Discovered production failure (app.js → Plotly.newPlot → cleanData):
 *
 *   TypeError: Cannot use 'in' operator to search for 'line' in undefined
 *
 * Root cause: createForecastTrace() built traces with `marker: marker || undefined`,
 * i.e. traces that OWN a `marker` key with value `undefined`. Plotly 2.27's
 * minified cleanData contains (plotly-2.27.0.min.js line 8, col ~397127):
 *
 *   m(i,"line") && delete i.line,
 *   "marker" in i && (m(i.marker,"line") && delete i.marker.line, m(i,"marker") && delete i.marker)
 *
 * with (col ~392368):
 *
 *   function m(t,e){ return e in t && "object"==typeof t[e] && 0===Object.keys(t[e]).length }
 *
 * `"marker" in i` is TRUE for an own key with value `undefined`, so
 * `m(undefined, "line")` evaluates `e in t` with t === undefined → TypeError.
 *
 * `simulatePlotly227CleanData` below ports that exact minified logic so any
 * regression (reintroducing `marker: undefined`/`marker: null`, `line: null`,
 * null attribute containers, ...) fails this suite with the production error.
 *
 * Run: node --test tests/charts.test.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  CHANNEL_COLORS,
  getChannelColor,
  toPoint,
  xRange,
  sanitizeObject,
  sanitizeArray,
  validateTrace,
  validateTraces,
  isValidDataset,
  normalizeChannels,
  createHistoricalTrace,
  createForecastTrace,
  buildDatasetTraces,
  buildForecastTraces,
  buildTrainingTraces,
  extractChannel,
  normalizeWindow,
  createLayout,
  createTrainingLayout,
  createEmptyLayout,
} from '../src/static/charts.js';

// ============================================================================
// Faithful port of the Plotly 2.27.0 cleanData crash logic
// ============================================================================

/** Verbatim from plotly-2.27.0.min.js (function m, line 8 col ~392368). */
function plotlyM(t, e) {
  return e in t && 'object' == typeof t[e] && 0 === Object.keys(t[e]).length;
}

/**
 * The trace-cleaning tail of Object.cleanData, verbatim from
 * plotly-2.27.0.min.js line 8 col ~397127 (plus the leading `i.type`
 * dereference that opens each loop iteration).
 * Throws the production TypeError for unsafe traces.
 */
function simulatePlotly227CleanData(traces) {
  assert.ok(Array.isArray(traces), 'cleanData expects an array of traces');
  for (let r = 0; r < traces.length; r++) {
    const i = traces[r];
    // First dereference of each trace in real cleanData:
    void i.type;
    // The exact crashing tail:
    plotlyM(i, 'line') && delete i.line;
    'marker' in i && (plotlyM(i.marker, 'line') && delete i.marker.line, plotlyM(i, 'marker') && delete i.marker);
  }
}

/** Recursive assertion: no `undefined` values anywhere (JSON-unsound). */
function assertNoUndefinedValues(obj, path = 'root') {
  if (obj === undefined) {
    assert.fail(`found undefined value at ${path}`);
  }
  if (Array.isArray(obj)) {
    obj.forEach((v, i) => assertNoUndefinedValues(v, `${path}[${i}]`));
  } else if (obj !== null && typeof obj === 'object') {
    for (const k of Object.keys(obj)) {
      assertNoUndefinedValues(obj[k], `${path}.${k}`);
    }
  }
}

/** Recursive assertion: no key owns a null value for Plotly container attrs. */
const CONTAINER_ATTRS = ['marker', 'line', 'error_x', 'error_y', 'textfont', 'hoverlabel', 'colorbar'];
function assertNoNullContainers(obj, path = 'root') {
  if (Array.isArray(obj)) {
    obj.forEach((v, i) => assertNoNullContainers(v, `${path}[${i}]`));
  } else if (obj !== null && typeof obj === 'object') {
    for (const k of Object.keys(obj)) {
      if (CONTAINER_ATTRS.includes(k) && obj[k] === null) {
        assert.fail(`null container "${k}" at ${path}`);
      }
      assertNoNullContainers(obj[k], `${path}.${k}`);
    }
  }
}

function assertPlotlySafe(traces, label) {
  assertNoUndefinedValues(traces, label);
  assertNoNullContainers(traces, label);
  simulatePlotly227CleanData(traces); // throws the production TypeError if unsafe
}

// ============================================================================
// Synthetic fixtures
// ============================================================================

function makeDataset(nTimesteps = 60, nChannels = 3) {
  return Array.from({ length: nTimesteps }, (_, t) =>
    Array.from({ length: nChannels }, (_, c) =>
      Math.sin(t / (5 + c)) + c,
    ),
  );
}

function makeResult(nChannels = 3, horizon = 10, futureSteps = 20, nSamples = 4) {
  const sample = () => Array.from({ length: horizon }, (_, h) =>
    Array.from({ length: nChannels }, (_, c) => Math.cos(h / 3) + c),
  );
  return {
    predictions: Array.from({ length: nSamples }, sample),
    targets: Array.from({ length: nSamples }, sample),
    future_forecast: Array.from({ length: futureSteps }, (_, f) =>
      Array.from({ length: nChannels }, (_, c) => Math.sin(f / 4) + c),
    ),
    metrics: {
      train_loss: [1.0, 0.5, 0.25],
      val_loss: [1.1, 0.6, 0.3],
      best_epoch: 3,
      best_val_loss: 0.3,
      epoch_times: [1, 1, 1],
    },
    model_info: { model_type: 'lstm', parameters: 12345 },
  };
}

// ============================================================================
// THE regression: the original crash must be reproduced by the test harness
// and must be gone from production code
// ============================================================================

test('regression harness reproduces the original Plotly 2.27 TypeError', () => {
  // The exact legacy construction from the old createForecastTrace:
  const legacyTrace = {
    x: [0, 1],
    y: [1, 2],
    mode: 'lines',
    name: 'Ch 1 Predicted',
    line: { color: '#58a6ff', width: 2, dash: 'dash' },
    marker: null || undefined, // ← the old bug: `marker: marker || undefined`
  };

  assert.equal('marker' in legacyTrace, true, 'legacy trace owns a marker key');
  assert.throws(
    () => simulatePlotly227CleanData([legacyTrace]),
    (err) => err instanceof TypeError &&
      err.message === "Cannot use 'in' operator to search for 'line' in undefined",
    'the harness must reproduce the exact production error',
  );
});

test('createForecastTrace never emits a marker key when no marker is given', () => {
  const t = createForecastTrace([0, 1, 2], [1, 2, 3], 0, '#58a6ff', 'Ch 1 Predicted', 'dash');
  assert.equal('marker' in t, false, 'marker key must be ABSENT (not undefined)');
  assertPlotlySafe([t], 'forecastTrace');
});

test('createForecastTrace includes marker only when supplied', () => {
  const t = createForecastTrace(
    [0, 1], [1, 2], 0, '#58a6ff', 'Ch 1 Forecast', 'solid', { size: 5, symbol: 'diamond' },
  );
  assert.deepEqual(t.marker, { size: 5, symbol: 'diamond' });
  assert.equal(t.mode, 'lines+markers');
  assertPlotlySafe([t], 'forecastTraceWithMarker');
});

test('validateTraces repairs unsafe marker/line values (undefined, null, garbage)', () => {
  const base = { x: [0, 1], y: [1, 2], mode: 'lines', name: 't', line: { color: '#fff', width: 1 } };

  const cases = [
    { ...base, marker: undefined },      // ← production crash trigger
    { ...base, marker: null },           // ← would crash with "in null"
    { ...base, marker: 'not-an-object' },
    { ...base, line: undefined },        // ← Object.keys(null/undefined) crash path
    { ...base, line: null },
    { ...base, line: { color: 123, width: -5, dash: 'wavy' } },
    { ...base, mode: 'banana' },
    { ...base, visible: 'sometimes' },
    { ...base, hovertemplate: 42 },
  ];

  for (const [i, input] of cases.entries()) {
    const cleaned = validateTrace(input, i, ' [repair]');
    assert.ok(cleaned, `case ${i} should be repaired, not dropped`);
    assertNoUndefinedValues(cleaned, `case ${i}`);
    assertNoNullContainers(cleaned, `case ${i}`);
    assert.doesNotThrow(() => simulatePlotly227CleanData([cleaned]), `case ${i}`);
  }

  // marker explicitly removed; an invalid line is repaired so that no
  // unsafe container reaches Plotly (empty line object → key dropped)
  assert.equal('marker' in validateTrace({ ...base, marker: undefined }, 0), false);
  const repairedLine = validateTrace({ ...base, line: null }, 0);
  assert.ok(!('line' in repairedLine) || Object.keys(repairedLine.line).length === 0);
  assert.doesNotThrow(() => simulatePlotly227CleanData([repairedLine]));
});

test('validateTraces drops unusable traces instead of passing them to Plotly', () => {
  const good = createForecastTrace([0, 1], [1, 2], 0, '#58a6ff', 'ok', 'dash');
  const unusable = [
    null,
    undefined,
    'not a trace',
    42,
    [],
    { x: [], y: [] },
    { y: [1, 2] },                  // no x
    { x: [1, 2], y: [null, null] }, // all-null → dropped
  ];
  const repairable = [
    { x: [1, 2, 3], y: [1, 2] },    // length mismatch → truncated, kept
    { x: [1, 2], y: [1, 2], marker: { size: -1, symbol: 9, color: {} } }, // repaired, kept
  ];

  const out = validateTraces([good, ...unusable, ...repairable], ' [drop]');
  assert.equal(out.length, 1 + repairable.length, 'good + repairable survive');
  assert.doesNotThrow(() => simulatePlotly227CleanData(out));

  // mismatched x/y is repaired by truncation, not dropped:
  const truncated = validateTrace({ x: [1, 2, 3], y: [1, 2] }, 0, ' [trunc]');
  assert.equal(truncated.x.length, 2);
  assert.equal(truncated.y.length, 2);
});

test('validateTraces handles non-array input gracefully', () => {
  assert.deepEqual(validateTraces(null, ' [null]'), []);
  assert.deepEqual(validateTraces(undefined, ' [undef]'), []);
  assert.deepEqual(validateTraces('nope', ' [str]'), []);
});

// ============================================================================
// Dataset traces
// ============================================================================

test('buildDatasetTraces: normal datasets of various channel counts', () => {
  for (const nChannels of [1, 3, 8, 10]) {
    const data = makeDataset(50, nChannels);
    const traces = buildDatasetTraces(data);
    assert.equal(traces.length, nChannels, `${nChannels} channel(s) → ${nChannels} trace(s)`);
    assertPlotlySafe(traces, `dataset-${nChannels}`);
    traces.forEach((t, i) => {
      assert.equal(t.x.length, 50);
      assert.equal(t.y.length, 50);
      assert.equal(t.line.color, getChannelColor(i));
      assert.equal(t.legendgroup, `ch${i}`);
    });
  }
});

test('buildDatasetTraces: empty / malformed datasets → [] (placeholder path)', () => {
  assert.deepEqual(buildDatasetTraces(null), []);
  assert.deepEqual(buildDatasetTraces(undefined), []);
  assert.deepEqual(buildDatasetTraces([]), []);
  assert.deepEqual(buildDatasetTraces([[]]), []);
  assert.deepEqual(buildDatasetTraces('x'), []);
  assert.deepEqual(buildDatasetTraces([[1, 2], [1]]), []);   // ragged rows
  assert.deepEqual(buildDatasetTraces([[1, 2], 'row']), []); // bad row type
});

test('buildDatasetTraces: missing values render as gaps (null), not crashes', () => {
  const data = makeDataset(20, 2);
  data[5][0] = NaN;
  data[6][1] = Infinity;
  data[7][0] = null;

  const traces = buildDatasetTraces(data);
  assert.equal(traces.length, 2);
  assertPlotlySafe(traces, 'dataset-missing');
  assert.equal(traces[0].y[5], null);
  assert.equal(traces[1].y[6], null);
  assert.equal(traces[0].y[7], null);
  // untouched points stay numeric
  assert.equal(typeof traces[0].y[0], 'number');

  // Structurally corrupt rows (non-array/ragged) make the dataset unusable →
  // the chart renders a placeholder instead of guessing.
  const corrupt = makeDataset(20, 2);
  corrupt[8] = undefined;
  assert.deepEqual(buildDatasetTraces(corrupt), []);
  const ragged = makeDataset(20, 2);
  ragged[3] = [1];
  assert.deepEqual(buildDatasetTraces(ragged), []);
});

test('buildDatasetTraces: visible-channel subsets and invalid indices', () => {
  const data = makeDataset(30, 4);

  const subset = buildDatasetTraces(data, new Set([1, 3]));
  assert.deepEqual(subset.map(t => t.legendgroup), ['ch1', 'ch3']);
  assertPlotlySafe(subset, 'subset');

  // empty selection → all channels
  const all = buildDatasetTraces(data, new Set());
  assert.equal(all.length, 4);

  // invalid indices are dropped, valid ones kept
  const mixed = buildDatasetTraces(data, [0, 99, -1, 2, 'x']);
  assert.deepEqual(mixed.map(t => t.legendgroup), ['ch0', 'ch2']);

  // ALL invalid → falls back to all channels (never an empty broken chart)
  const fallback = buildDatasetTraces(data, [42, 43]);
  assert.equal(fallback.length, 4);
});

// ============================================================================
// Forecast traces
// ============================================================================

test('buildForecastTraces: full result across channel counts', () => {
  for (const nChannels of [1, 3, 10]) {
    const data = makeDataset(100, nChannels);
    const result = makeResult(nChannels);
    const traces = buildForecastTraces(data, result);

    // 4 traces per channel: historical, predicted, actual, forecast
    assert.equal(traces.length, 4 * nChannels, `${nChannels} channel(s)`);
    assertPlotlySafe(traces, `forecast-${nChannels}`);

    // predicted/actual must not own a marker key (the original crash)
    for (const t of traces) {
      if (/(Predicted|Actual)$/.test(t.name)) {
        assert.equal('marker' in t, false, `${t.name} must not own "marker"`);
      }
      if (/Forecast$/.test(t.name)) {
        assert.ok(t.marker, 'future forecast keeps its diamond marker');
      }
    }
  }
});

test('buildForecastTraces: original crash scenario end-to-end', () => {
  // This is the exact call shape that crashed at app.js plotForecast → newPlot:
  const data = makeDataset(400, 3);
  const result = makeResult(3, 20, 20, 10);
  const traces = buildForecastTraces(data, result, new Set([0, 1, 2]));

  assert.doesNotThrow(() => simulatePlotly227CleanData(traces));
  assertNoUndefinedValues(traces, 'crash-scenario');
  assertNoNullContainers(traces, 'crash-scenario');

  const predicted = traces.filter(t => /Predicted$/.test(t.name));
  assert.equal(predicted.length, 3);
  predicted.forEach(t => assert.equal('marker' in t, false));
});

test('buildForecastTraces: missing/empty result segments are skipped', () => {
  const data = makeDataset(50, 2);

  const variants = [
    {},                                                    // nothing at all
    { predictions: [], targets: [], future_forecast: [] }, // empty arrays
    { predictions: null, targets: null, future_forecast: null },
    { predictions: undefined, targets: undefined, future_forecast: undefined },
    { predictions: [[]], targets: [[]], future_forecast: [] },
  ];

  for (const [i, result] of variants.entries()) {
    const traces = buildForecastTraces(data, result);
    assert.equal(traces.length, 2, `variant ${i}: only historical traces`);
    assertPlotlySafe(traces, `variant-${i}`);
  }

  // partial results: predictions only
  const partial = buildForecastTraces(data, { predictions: makeResult(2).predictions });
  assert.equal(partial.length, 2 * 2); // historical + predicted per channel
  assertPlotlySafe(partial, 'partial');
});

test('buildForecastTraces: inconsistent channel data → gaps, not fabricated zeros', () => {
  const data = makeDataset(40, 3);
  const result = makeResult(3);

  // Corrupt: prediction rows only cover 2 channels (dataset has 3)
  result.predictions = [Array.from({ length: 10 }, () => [1, 2])];
  // Corrupt: a row is not an array
  result.targets = [[[1, 2, 3], 'garbage', [4, 5, 6]]];
  // Corrupt: future rows are short
  result.future_forecast = [[1], [2], [3]];

  const traces = buildForecastTraces(data, result);
  assertPlotlySafe(traces, 'inconsistent');

  const predictedCh2 = traces.find(t => t.name === 'Ch 3 Predicted');
  assert.ok(predictedCh2);
  assert.ok(
    predictedCh2.y.every(v => v === null),
    'missing channel column must render as gaps, not 0',
  );

  const actualCh1 = traces.find(t => t.name === 'Ch 2 Actual');
  assert.equal(actualCh1.y[1], null, 'malformed row → gap');
});

test('buildForecastTraces: flat (1-D) prediction shapes are interpreted safely', () => {
  const data = makeDataset(30, 1);

  // Single channel: predictions may arrive as [samples][horizon]
  const flat = buildForecastTraces(data, { predictions: [[1, 2, 3, 4]] });
  const pred = flat.find(t => /Predicted$/.test(t.name));
  assert.ok(pred);
  assert.equal(pred.y.length, 4);
  assertPlotlySafe(flat, 'flat-single-channel');

  // Multi-channel with a single flat sample of exactly nChannels values
  const data3 = makeDataset(30, 3);
  const flat3 = buildForecastTraces(data3, { predictions: [[7, 8, 9]] });
  const pred3 = flat3.find(t => /Predicted$/.test(t.name));
  assert.equal(pred3.y.length, 1);
  assert.equal(pred3.y[0], 7);
  assertPlotlySafe(flat3, 'flat-multi-channel');

  // Multi-channel with a flat sample of the WRONG length → segment skipped
  const bad = buildForecastTraces(data3, { predictions: [[1, 2]] });
  assert.equal(bad.filter(t => /Predicted$/.test(t.name)).length, 0);
  assertPlotlySafe(bad, 'flat-wrong-length');
});

test('buildForecastTraces: NaN/Infinity in dataset or results → gaps', () => {
  const data = makeDataset(30, 2);
  data[3][1] = NaN;
  const result = makeResult(2);
  result.future_forecast[2][1] = Infinity;
  // only the LAST sample is plotted — corrupt it
  result.predictions[result.predictions.length - 1][4][1] = NaN;

  const traces = buildForecastTraces(data, result);
  assertPlotlySafe(traces, 'nan');
  assert.equal(traces.find(t => t.name === 'Ch 2 Historical').y[3], null);
  assert.equal(traces.find(t => t.name === 'Ch 2 Forecast').y[2], null);
  assert.equal(traces.find(t => t.name === 'Ch 2 Predicted').y[4], null);
});

// ============================================================================
// Training curves
// ============================================================================

function makeMetrics(epochs = 5, overrides = {}) {
  const loss = Array.from({ length: epochs }, (_, i) => 1 / (i + 1));
  return {
    train_loss: loss,
    val_loss: loss.map(v => v * 1.1),
    train_mae: loss.map(v => v * 0.5),
    val_mae: loss.map(v => v * 0.55),
    train_rmse: loss.map(v => v * 0.7),
    val_rmse: loss.map(v => v * 0.77),
    learning_rates: Array.from({ length: epochs }, () => 0.001),
    epoch_times: Array.from({ length: epochs }, () => 1.0),
    best_epoch: 3,
    best_val_loss: loss[2] * 1.1,
    ...overrides,
  };
}

test('buildTrainingTraces: complete metrics produce aligned traces', () => {
  const traces = buildTrainingTraces(makeMetrics(5));
  // 6 metric series + best-epoch marker
  assert.equal(traces.length, 7);
  assertPlotlySafe(traces, 'training');
  for (const t of traces) {
    assert.equal(t.x.length, t.y.length, 'x/y aligned');
  }
});

test('buildTrainingTraces: missing or mismatched metric series are skipped', () => {
  // val_loss missing entirely
  const noVal = buildTrainingTraces(makeMetrics(4, { val_loss: undefined }));
  assert.equal(noVal.filter(t => t.name === 'Val Loss').length, 0);
  assert.ok(noVal.some(t => t.name === 'Train Loss'));
  assertPlotlySafe(noVal, 'no-val');

  // wrong length (the old code produced x-length-N / y-length-0 traces here)
  const mismatch = buildTrainingTraces(makeMetrics(4, { train_mae: [1, 2] }));
  assert.equal(mismatch.filter(t => t.name === 'Train MAE').length, 0);
  assert.ok(mismatch.some(t => t.name === 'Train Loss'));
  assertPlotlySafe(mismatch, 'mismatch');

  // non-array garbage
  const garbage = buildTrainingTraces(makeMetrics(4, { val_rmse: 'n/a' }));
  assert.equal(garbage.filter(t => t.name === 'Val RMSE').length, 0);
  assertPlotlySafe(garbage, 'garbage');
});

test('buildTrainingTraces: unusable metrics → [] (placeholder path)', () => {
  assert.deepEqual(buildTrainingTraces(null), []);
  assert.deepEqual(buildTrainingTraces(undefined), []);
  assert.deepEqual(buildTrainingTraces({}), []);
  assert.deepEqual(buildTrainingTraces({ train_loss: [] }), []);
  assert.deepEqual(buildTrainingTraces({ train_loss: 'x' }), []);
  assert.deepEqual(buildTrainingTraces('metrics'), []);
});

test('buildTrainingTraces: NaN values and odd best_epoch handled', () => {
  const m = makeMetrics(5, { train_loss: [1, NaN, 0.5, Infinity, 0.25] });
  const traces = buildTrainingTraces(m);
  assertPlotlySafe(traces, 'nan-metrics');
  const train = traces.find(t => t.name === 'Train Loss');
  assert.equal(train.y[1], null);
  assert.equal(train.y[3], null);

  // best_epoch out of range → no marker trace
  for (const best of [0, -1, 99, 2.5, NaN, 'three', undefined]) {
    const t = buildTrainingTraces(makeMetrics(5, { best_epoch: best }));
    assert.equal(
      t.filter(x => /^Best Epoch/.test(x.name)).length,
      0,
      `best_epoch=${best} must not produce a marker`,
    );
    assertPlotlySafe(t, `best-${best}`);
  }

  // flat validation curve → marker still has non-zero height
  const flat = buildTrainingTraces(makeMetrics(4, { val_loss: [0.5, 0.5, 0.5, 0.5] }));
  const marker = flat.find(x => /^Best Epoch/.test(x.name));
  assert.ok(marker, 'flat curve still gets a marker');
  assert.notEqual(marker.y[0], marker.y[1]);
  assertPlotlySafe(flat, 'flat-marker');
});

// ============================================================================
// Sanitization primitives
// ============================================================================

test('sanitizeObject strips undefined keys and null containers deeply', () => {
  const input = {
    a: 1,
    b: undefined,                    // dropped
    marker: undefined,               // dropped (crash trigger)
    line: null,                      // dropped (crash trigger)
    nested: { keep: true, drop: undefined, marker: null, line: { color: null, width: 2 } },
    arr: [1, undefined, NaN, Infinity, { x: 1, y: undefined }],
  };
  const out = sanitizeObject(input);

  assertNoUndefinedValues(out);
  assertNoNullContainers(out);
  assert.equal('b' in out, false);
  assert.equal('marker' in out, false);
  assert.equal('line' in out, false);
  assert.equal('drop' in out.nested, false);
  assert.equal('marker' in out.nested, false);
  assert.deepEqual(out.nested.line, { width: 2 }); // color: null dropped as unset
  assert.deepEqual(out.arr, [1, null, null, null, { x: 1 }]);
  // input untouched
  assert.equal('marker' in input, true);
  assert.equal(input.marker, undefined);
});

test('sanitizeArray converts non-finite values to null (Plotly gaps)', () => {
  assert.deepEqual(sanitizeArray([1, NaN, Infinity, -Infinity, 4]), [1, null, null, null, 4]);
  assert.deepEqual(sanitizeArray(null), []);
  assert.deepEqual(sanitizeArray('x'), []);
  assert.deepEqual(sanitizeArray(new Float64Array([1.5, NaN])), [1.5, null]);
});

test('validateTrace repairs mismatched x/y and rejects all-null data', () => {
  const truncated = validateTrace({ x: [1, 2, 3], y: [4, 5] });
  assert.deepEqual(truncated.x, [1, 2]);
  assert.deepEqual(truncated.y, [4, 5]);

  assert.equal(validateTrace({ x: [null, null], y: [null, null] }), null);
  assert.equal(validateTrace({ x: [], y: [] }), null);
  assert.equal(validateTrace({ x: [1], y: [1, 2] }).y.length, 1);
});

// ============================================================================
// Helpers
// ============================================================================

test('normalizeWindow handles all API response shapes', () => {
  // [samples][horizon][channels] → last sample
  const cube = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]];
  assert.deepEqual(normalizeWindow(cube, 2), [[5, 6], [7, 8]]);

  // [steps][channels] stays as-is (future_forecast)
  assert.deepEqual(normalizeWindow([[1, 2], [3, 4]], 2), [[1, 2], [3, 4]]);

  // flat sample for single channel
  assert.deepEqual(normalizeWindow([1, 2, 3], 1), [[1], [2], [3]]);

  // flat sample with exactly nChannels values → one row
  assert.deepEqual(normalizeWindow([7, 8, 9], 3), [[7, 8, 9]]);

  // unusable inputs
  assert.equal(normalizeWindow([], 2), null);
  assert.equal(normalizeWindow(null, 2), null);
  assert.equal(normalizeWindow(undefined, 2), null);
  assert.equal(normalizeWindow([1, 2], 3), null); // wrong flat length
});

test('extractChannel produces gaps for missing values', () => {
  assert.deepEqual(extractChannel([[1, 2], [3, 4]], 0), [1, 3]);
  assert.deepEqual(extractChannel([[1], 'bad', [7, 8]], 1), [null, null, 8]);
  assert.equal(extractChannel(null, 0), null);
});

test('isValidDataset / normalizeChannels basics', () => {
  assert.ok(isValidDataset([[1, 2], [3, 4]]));
  assert.ok(!isValidDataset([]));
  assert.ok(!isValidDataset([[1, 2], [3]]));
  assert.ok(!isValidDataset([1, 2]));
  assert.ok(!isValidDataset([[1, 2], null]));

  assert.deepEqual(normalizeChannels(new Set([2, 0]), 3), [0, 2]);
  assert.deepEqual(normalizeChannels([], 3), [0, 1, 2]);
  assert.deepEqual(normalizeChannels(null, 2), [0, 1]);
  assert.deepEqual(normalizeChannels(1, 3), [1]);
});

test('layouts are valid and include an empty-state annotation', () => {
  const layout = createLayout('Dataset', 400);
  assert.equal(layout.height, 400);
  assert.equal(layout.title.text, 'Dataset');

  const training = createTrainingLayout(450);
  assert.equal(training.yaxis.type, 'log');
  assert.equal(training.yaxis.title.text, 'Value (log scale)');

  const empty = createEmptyLayout('Forecast Results', 'No data available', 500);
  assert.equal(empty.height, 500);
  assert.ok(Array.isArray(empty.annotations));
  assert.equal(empty.annotations[0].text, 'No data available');
});

test('channel colors cycle safely for any index', () => {
  assert.equal(CHANNEL_COLORS.length, 8);
  assert.equal(getChannelColor(0), CHANNEL_COLORS[0]);
  assert.equal(getChannelColor(7), CHANNEL_COLORS[7]);
  assert.equal(getChannelColor(8), CHANNEL_COLORS[0]);
  assert.equal(getChannelColor(-3), CHANNEL_COLORS[0]); // clamps, never throws
  assert.equal(getChannelColor('x'), CHANNEL_COLORS[0]);
});

test('toPoint / xRange utilities', () => {
  assert.equal(toPoint(1.5), 1.5);
  assert.equal(toPoint(NaN), null);
  assert.equal(toPoint(Infinity), null);
  assert.equal(toPoint('2'), null);
  assert.equal(toPoint(undefined), null);
  assert.deepEqual(xRange(5, 3), [5, 6, 7]);
  assert.deepEqual(xRange(0, 0), []);
});

// ============================================================================
// Cross-product smoke: every builder output must be Plotly-2.27-safe
// ============================================================================

test('all builders × dataset sizes × channel counts are Plotly-safe', () => {
  const scenarios = [];
  for (const nChannels of [1, 2, 3, 8, 10]) {
    for (const nTimesteps of [1, 10, 400]) {
      scenarios.push({ nChannels, nTimesteps });
    }
  }

  for (const { nChannels, nTimesteps } of scenarios) {
    const data = makeDataset(nTimesteps, nChannels);
    const label = `${nTimesteps}x${nChannels}`;

    assertPlotlySafe(buildDatasetTraces(data), `dataset ${label}`);

    const result = makeResult(nChannels, 5, 7, 2);
    assertPlotlySafe(buildForecastTraces(data, result), `forecast ${label}`);
    assertPlotlySafe(buildForecastTraces(data, {}), `forecast-empty ${label}`);

    const metrics = makeMetrics(Math.max(1, Math.min(5, nTimesteps)));
    assertPlotlySafe(buildTrainingTraces(metrics), `training ${label}`);
    assertPlotlySafe(buildTrainingTraces({}), `training-empty ${label}`);
  }
});

test('repeated construction is deterministic (no state bleed between renders)', () => {
  const data = makeDataset(40, 3);
  const result = makeResult(3);

  const first = JSON.stringify(buildForecastTraces(data, result, new Set([0, 1, 2])));
  // Toggle channels off/on between renders — output must be identical
  buildForecastTraces(data, result, new Set([1]));
  const second = JSON.stringify(buildForecastTraces(data, result, new Set([0, 1, 2])));

  assert.equal(first, second, 'builders must not mutate shared state');
});
