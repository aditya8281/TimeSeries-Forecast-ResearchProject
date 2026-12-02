/**
 * Regression tests for src/static/api.js (parseCSV / validateData / formatNumber).
 *
 * Discovered failure case: parseCSV silently DROPPED any row containing a
 * missing/non-numeric cell. For a time series that both loses data and shifts
 * the timeline (row N+1 slides onto row N's time index) while telling the user
 * nothing. Incomplete rows must be kept so validateData() can reject the file
 * with a precise, actionable error instead.
 *
 * Run: node --test tests/api.test.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import { parseCSV, validateData, formatNumber } from '../src/static/api.js';
import { buildDatasetTraces } from '../src/static/charts.js';

// ============================================================================
// parseCSV
// ============================================================================

test('parseCSV parses a header CSV into numbers', () => {
  const text = 'a,b,c\n1,2,3\n4.5,-6,7e2\n';
  const data = parseCSV(text, true);
  assert.deepEqual(data, [[1, 2, 3], [4.5, -6, 700]]);
});

test('parseCSV without header keeps the first row', () => {
  const data = parseCSV('1,2\n3,4', false);
  assert.deepEqual(data, [[1, 2], [3, 4]]);
});

test('parseCSV skips blank lines and trims whitespace', () => {
  const data = parseCSV('h1,h2\n\n  1 ,  2  \n\n3,4\n', true);
  assert.deepEqual(data, [[1, 2], [3, 4]]);
});

test('REGRESSION: parseCSV keeps rows with missing values (no silent drop)', () => {
  const text = 'a,b,c\n1,2,3\n,,\n7,8,9\n';
  const data = parseCSV(text, true);

  // The old implementation returned 2 rows here (`,,` silently discarded),
  // losing a time step without any warning.
  assert.equal(data.length, 3, 'incomplete row must be preserved');
  assert.deepEqual(data[1], [null, null, null]);
  assert.deepEqual(data[2], [7, 8, 9]);
});

test('parseCSV marks non-numeric cells as null (keeps row)', () => {
  const data = parseCSV('a,b\n1,x\nNaN,3\n', true);
  assert.equal(data.length, 2);
  assert.deepEqual(data[0], [1, null]);
  assert.deepEqual(data[1], [null, 3]);
});

// ============================================================================
// validateData — must reject incomplete data with an actionable message
// ============================================================================

test('validateData accepts a rectangular numeric dataset', () => {
  const v = validateData([[1, 2], [3, 4], [5, 6]]);
  assert.deepEqual(v, { valid: true, nChannels: 2, nTimesteps: 3 });
});

test('validateData rejects missing values with row/channel location', () => {
  const data = parseCSV('a,b,c\n1,2,3\n,,\n7,8,9', true);
  const v = validateData(data);
  assert.equal(v.valid, false);
  assert.match(v.error, /Invalid value at row 1, channel 0/);
});

test('validateData rejects ragged rows', () => {
  const v = validateData([[1, 2, 3], [4, 5]]);
  assert.equal(v.valid, false);
  assert.match(v.error, /Row 1 has inconsistent/);
});

test('validateData rejects empty / non-array input', () => {
  for (const bad of [null, undefined, [], 'x', 42, [null]]) {
    const v = validateData(bad);
    assert.equal(v.valid, false, `${JSON.stringify(bad)} must be rejected`);
    assert.ok(typeof v.error === 'string' && v.error.length > 0, 'error message required');
  }
});

test('end-to-end: rejected CSV data never reaches a chart; accepted Infinity becomes gaps', () => {
  // missing value → validateData blocks it (the chart never renders it)
  const withMissing = parseCSV('a,b\n1,2\n,\n3,4', true);
  assert.equal(validateData(withMissing).valid, false);

  // Infinity passes validateData (it IS a number) but must not reach Plotly:
  // the trace builder converts it to null (a gap) instead of Infinity.
  const withInfinity = [[1, Infinity], [2, 3]];
  assert.equal(validateData(withInfinity).valid, true);
  const traces = buildDatasetTraces(withInfinity);
  assert.equal(traces.length, 2);
  // channel 0: [1, 2] untouched; channel 1: [Infinity, 3] → gap at index 0
  assert.equal(traces[0].y[0], 1);
  assert.equal(traces[0].y[1], 2);
  assert.equal(traces[1].y[0], null, 'Infinity → gap');
  assert.equal(traces[1].y[1], 3);
});

// ============================================================================
// formatNumber — NaN must never leak into the DOM
// ============================================================================

test('formatNumber renders placeholders for missing/invalid values', () => {
  assert.equal(formatNumber(NaN), '—');
  assert.equal(formatNumber(null), '—');
  assert.equal(formatNumber(undefined), '—');
  assert.equal(formatNumber(0.123456), '0.1235');
  assert.equal(formatNumber(0), '0.0000');
});
