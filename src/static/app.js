/**
 * Time-Series Forecasting - Main Application
 * Professional ML Experimentation Interface
 */

import { api, parseCSV, validateData, formatNumber, formatTime } from './api.js';
import {
  getChannelColor,
  createLayout,
  createTrainingLayout,
  createEmptyLayout,
  validateTraces,
  buildDatasetTraces,
  buildForecastTraces,
  buildTrainingTraces,
  isValidDataset,
} from './charts.js';

// ============================================================================
// State Management
// ============================================================================

const state = {
  // Data
  dataset: null,
  datasetShape: null,
  datasetSource: null, // 'generated' | 'uploaded'
  
  // Channels
  visibleChannels: new Set(),
  nChannels: 0,
  
  // Training
  isTraining: false,
  trainingAborted: false,
  trainingConfig: null,
  trainingMetrics: null,
  trainingHistory: [],
  
  // Results
  forecastResult: null,
  forecastPlotData: null,
  trainingPlotData: null,
  
  // UI
  activeSidebarTab: 'dataset',
  activeMainTab: 'overview',
  sidebarOpen: false,
  
  // Device
  deviceInfo: null,
};

// ============================================================================
// DOM Elements Cache
// ============================================================================

const els = {};

// ============================================================================
// Utility Functions
// ============================================================================

function $(selector, context = document) {
  return context.querySelector(selector);
}

function $$(selector, context = document) {
  return Array.from(context.querySelectorAll(selector));
}

function createElement(html) {
  const template = document.createElement('template');
  template.innerHTML = html.trim();
  return template.content.firstElementChild;
}

function show(el) {
  if (!el) {
    console.warn('show() called with null element');
    return;
  }
  el.style.display = '';
  el.hidden = false;
}

function hide(el) {
  if (!el) {
    console.warn('hide() called with null element');
    return;
  }
  el.style.display = 'none';
  el.hidden = true;
}

function toggle(el, force) {
  if (!el) {
    console.warn('toggle() called with null element');
    return;
  }
  if (force === undefined) force = !el.hidden;
  force ? show(el) : hide(el);
}

function setText(el, text) {
  if (!el) {
    console.warn('setText() called with null element');
    return;
  }
  el.textContent = text;
}

function setHTML(el, html) {
  if (!el) {
    console.warn('setHTML() called with null element');
    return;
  }
  el.innerHTML = html;
}

/** Last finite value of an array-like metric series, or undefined. */
function lastValue(arr) {
  if (!Array.isArray(arr) || arr.length === 0) return undefined;
  return arr[arr.length - 1];
}

/** Sum of a numeric array (0 for missing/invalid input). */
function sum(values) {
  if (!Array.isArray(values)) return 0;
  return values.reduce((a, b) => a + (typeof b === 'number' && Number.isFinite(b) ? b : 0), 0);
}

// Toast notifications
const toastContainer = createElement('<div class="toast-container" id="toast-container"></div>');
document.body.appendChild(toastContainer);

function showToast(type, title, message) {
  const toast = createElement(`
    <div class="toast ${type}">
      <svg class="toast-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        ${type === 'success' ? '<polyline points="20 6 9 17 4 12"></polyline>' : ''}
        ${type === 'warning' ? '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line>' : ''}
        ${type === 'danger' ? '<circle cx="12" cy="12" r="10"></circle><line x1="15" y1="9" x2="9" y2="15"></line><line x1="9" y1="9" x2="15" y2="15"></line>' : ''}
        ${type === 'info' ? '<circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></line>' : ''}
      </svg>
      <div class="toast-content">
        <div class="toast-title">${title}</div>
        <div class="toast-message">${message}</div>
      </div>
      <button class="toast-close" aria-label="Close">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
      </button>
    </div>
  `);
  
  toast.querySelector('.toast-close').addEventListener('click', () => toast.remove());
  toastContainer.appendChild(toast);
  
  setTimeout(() => toast.remove(), 5000);
}

// Loading overlay
function showLoading(el, text = 'Processing...') {
  if (!el) return;
  el.style.position = 'relative';
  const overlay = createElement(`
    <div class="loading-overlay">
      <div class="spinner"></div>
    </div>
  `);
  el.appendChild(overlay);
  return overlay;
}

function hideLoading(el) {
  if (!el) return;
  const overlay = el.querySelector('.loading-overlay');
  if (overlay) overlay.remove();
}

// ============================================================================
// Safe Plotly wrappers (centralized validation + error handling)
// ============================================================================

/**
 * Resolves when a Plotly draw call settles; surfaces async failures that a
 * synchronous try/catch around Plotly.newPlot would miss.
 */
function guardPlotPromise(containerId, plotPromise) {
  if (plotPromise && typeof plotPromise.then === 'function') {
    plotPromise
      .then(() => {
        // Container may have been hidden (zero-size) while plotting — fix now.
        safeResize(containerId);
      })
      .catch((e) => {
        console.error(`Plotly draw failed asynchronously for "${containerId}":`, e);
        showToast('danger', 'Plot Error', `Failed to render plot: ${e.message}`);
      });
  }
  return plotPromise;
}

/** True when a container already holds a rendered Plotly chart. */
function isPlotRendered(containerId) {
  const el = document.getElementById(containerId);
  return !!(el && ((Array.isArray(el.data) && el.data.length > 0) ||
    (Array.isArray(el._fullData) && el._fullData.length > 0)));
}

/**
 * Renders (or updates) a Plotly chart with centralized validation.
 *
 * - Traces are sanitized/validated via charts.js — traces with `undefined`
 *   or `null` attribute containers (the Plotly 2.27 cleanData crash), NaN
 *   values, mismatched x/y lengths, or invalid modes are repaired or dropped.
 * - When no valid trace remains, the chart is replaced by a meaningful
 *   placeholder instead of failing or keeping stale content.
 * - Both synchronous throws and asynchronous promise rejections are caught.
 */
function safeNewPlot(containerId, traces, layout, config = {}) {
  const container = document.getElementById(containerId);
  if (!container) {
    console.error(`safeNewPlot: container "${containerId}" not found`);
    showToast('danger', 'Plot Error', `Plot container "${containerId}" not found`);
    return false;
  }

  if (!layout || typeof layout !== 'object') {
    console.error(`safeNewPlot: invalid layout for container "${containerId}"`);
    showToast('danger', 'Plot Error', 'Invalid chart layout');
    return false;
  }

  const validTraces = validateTraces(traces, ` [${containerId}]`);
  const cfg = {
    responsive: true,
    displayModeBar: true,
    displaylogo: false,
    modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
    ...config,
  };

  // Nothing valid to draw → render a meaningful placeholder, never crash and
  // never leave stale content behind.
  const isEmpty = validTraces.length === 0;
  const finalTraces = isEmpty ? [] : validTraces;
  const finalLayout = isEmpty
    ? createEmptyLayout(
        (layout.title && layout.title.text) || 'Chart',
        'No data available to display',
        layout.height || 450,
      )
    : layout;

  const alreadyPlotted = isPlotRendered(containerId);

  try {
    const draw = alreadyPlotted
      ? Plotly.react(containerId, finalTraces, finalLayout, cfg)
      : Plotly.newPlot(containerId, finalTraces, finalLayout, cfg);

    if (isEmpty) {
      console.warn(`safeNewPlot: no valid traces for container "${containerId}" — rendering placeholder`);
    }

    guardPlotPromise(containerId, draw);
    return true;
  } catch (e) {
    console.error(`safeNewPlot: Plotly draw failed for "${containerId}":`, e);
    console.error('Trace debug:', finalTraces.map(t => ({
      xLen: t.x?.length,
      yLen: t.y?.length,
      hasLine: !!t.line,
      hasMarker: 'marker' in t,
      lineColor: t.line?.color,
      lineWidth: t.line?.width,
      mode: t.mode,
      type: t.type,
    })));
    showToast('danger', 'Plot Error', `Failed to render plot: ${e.message}`);
    return false;
  }
}

/**
 * Safe wrapper for Plotly.react (diff-based update of an existing chart).
 */
function safeReact(containerId, traces, layout, config = {}) {
  const container = document.getElementById(containerId);
  if (!container) {
    console.warn(`safeReact: container "${containerId}" not found`);
    return false;
  }
  if (!isPlotRendered(containerId)) {
    return safeNewPlot(containerId, traces, layout, config);
  }

  const validTraces = validateTraces(traces, ` [${containerId}]`);
  try {
    guardPlotPromise(containerId, Plotly.react(containerId, validTraces, layout, {
      responsive: true,
      displayModeBar: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
      ...config,
    }));
    return true;
  } catch (e) {
    console.error(`safeReact failed for "${containerId}":`, e);
    showToast('danger', 'Plot Error', `Failed to update plot: ${e.message}`);
    return false;
  }
}

/**
 * Safe wrapper for Plotly.restyle with validation.
 */
function safeRestyle(containerId, update, traceIndices) {
  const container = document.getElementById(containerId);
  if (!container || !Array.isArray(container.data)) {
    console.warn(`safeRestyle: container "${containerId}" not found or not initialized`);
    return false;
  }
  if (!update || typeof update !== 'object') {
    console.warn('safeRestyle: update must be an object');
    return false;
  }

  try {
    guardPlotPromise(containerId, Plotly.restyle(containerId, update, traceIndices));
    return true;
  } catch (e) {
    console.warn(`safeRestyle failed for "${containerId}":`, e);
    return false;
  }
}

/**
 * Safe wrapper for Plotly.Plots.resize with validation.
 */
function safeResize(containerId) {
  const container = document.getElementById(containerId);
  if (!container || !Array.isArray(container.data)) {
    return false;
  }

  try {
    Plotly.Plots.resize(container);
    return true;
  } catch (e) {
    console.warn(`safeResize failed for "${containerId}":`, e);
    return false;
  }
}

/** Renders a placeholder chart into an empty/failed container. */
function renderPlaceholder(containerId, title, message, height) {
  return safeNewPlot(containerId, [], createEmptyLayout(title, message, height));
}

// ============================================================================
// Chart rendering (builders live in charts.js — DOM-free & unit-tested)
// ============================================================================

function plotDataset(data, containerId) {
  if (!data) {
    renderPlaceholder(containerId, 'Dataset', 'No data loaded', 400);
    return false;
  }

  if (!isValidDataset(data)) {
    console.error('plotDataset: invalid dataset structure', data);
    showToast('danger', 'Plot Error', 'Invalid dataset structure');
    renderPlaceholder(containerId, 'Dataset', 'Invalid dataset structure', 400);
    return false;
  }

  const traces = buildDatasetTraces(data, state.visibleChannels);
  return safeNewPlot(containerId, traces, createLayout('Dataset', 400));
}

function plotForecast(result, containerId) {
  if (!result || !state.dataset) {
    console.warn('plotForecast: missing result or dataset');
    renderPlaceholder(containerId, 'Forecast Results', 'No forecast data available', 500);
    return false;
  }

  const data = state.dataset;

  if (!isValidDataset(data)) {
    console.error('plotForecast: invalid dataset structure', data);
    showToast('danger', 'Plot Error', 'Invalid dataset structure for forecasting');
    renderPlaceholder(containerId, 'Forecast Results', 'Invalid dataset structure', 500);
    return false;
  }

  let traces = [];
  try {
    traces = buildForecastTraces(data, result, state.visibleChannels);
  } catch (e) {
    console.error('plotForecast: failed to build traces:', e);
    showToast('danger', 'Plot Error', `Failed to build forecast traces: ${e.message}`);
    traces = [];
  }

  const title = `Forecast Results (${result.model_info?.model_type?.toUpperCase() || 'Model'})`;
  return safeNewPlot(containerId, traces, createLayout(title, 500));
}

function plotTrainingCurves(metrics, containerId) {
  if (!metrics) {
    renderPlaceholder(containerId, 'Training Curves', 'No training metrics available', 450);
    return false;
  }

  let traces = [];
  try {
    traces = buildTrainingTraces(metrics);
  } catch (e) {
    console.error('plotTrainingCurves: failed to build traces:', e);
    showToast('danger', 'Plot Error', `Failed to build training curves: ${e.message}`);
    traces = [];
  }

  return safeNewPlot(containerId, traces, createTrainingLayout(450));
}

function updateChannelVisibility() {
  // Update dataset plot (single restyle call for all traces — no duplication)
  const dataPlot = document.getElementById('data-plot');
  if (state.dataset && isValidDataset(state.dataset) && Array.isArray(dataPlot?.data) && dataPlot.data.length > 0) {
    const nChannels = state.dataset[0]?.length || 0;

    if (nChannels > 0) {
      // Traces carry their channel in `legendgroup` (ch<N>) — map by that
      // instead of assuming trace index === channel index.
      const visibleFlags = dataPlot.data.map((trace, i) => {
        const match = /^ch(\d+)$/.exec(trace?.legendgroup || '');
        const ch = match ? parseInt(match[1], 10) : i;
        return state.visibleChannels.size === 0 || state.visibleChannels.has(ch);
      });
      safeRestyle('data-plot', { visible: visibleFlags });
    }
  }

  // Update forecast plot (rebuilt from scratch for correct channel subsets)
  if (state.forecastResult && isPlotRendered('forecast-plot')) {
    plotForecast(state.forecastResult, 'forecast-plot');
  }
}

// ============================================================================
// Channel Toggle UI
// ============================================================================

function renderChannelToggles(containerId, onChange) {
  const container = $(`#${containerId}`);
  if (!container || state.nChannels === 0) return;
  
  container.innerHTML = '';
  
  for (let ch = 0; ch < state.nChannels; ch++) {
    const isVisible = state.visibleChannels.size === 0 || state.visibleChannels.has(ch);
    const color = getChannelColor(ch);
    
    const item = createElement(`
      <label class="channel-toggle-item ${isVisible ? 'active' : ''}" data-channel="${ch}" style="--channel-color: ${color};">
        <span class="channel-toggle-color" style="background: ${color}"></span>
        <span>Channel ${ch + 1}</span>
        <input type="checkbox" ${isVisible ? 'checked' : ''} aria-label="Show Channel ${ch + 1}">
      </label>
    `);
    
    // NOTE: no manual `checked` flip here. The input is display:none, but
    // Chrome still forwards label clicks to it natively — toggling it manually
    // *and* letting the browser forward the click double-toggles (net no-op).
    // The native `change` event below is the single source of truth.
    item.querySelector('input').addEventListener('change', (e) => {
      onChange(ch, e.target.checked);
      item.classList.toggle('active', e.target.checked);
    });
    
    container.appendChild(item);
  }
}

function onChannelToggle(channel, visible) {
  if (visible) {
    state.visibleChannels.add(channel);
  } else {
    state.visibleChannels.delete(channel);
  }
  updateChannelVisibility();
}

// ============================================================================
// Sidebar Tabs
// ============================================================================

function switchSidebarTab(tabName) {
  state.activeSidebarTab = tabName;
  
  $$('.sidebar-tab-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.tab === tabName);
  });
  
  $$('.sidebar-tab-content').forEach(content => {
    content.classList.toggle('active', content.id === `sidebar-${tabName}`);
  });
  
  // Update sidebar title
  const titles = {
    dataset: 'Dataset',
    model: 'Model Config',
    training: 'Training',
    results: 'Results',
  };
  setText(els.sidebarTitle, titles[tabName] || 'Settings');
}

function switchMainTab(tabName) {
  state.activeMainTab = tabName;
  
  $$('.main-tab-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.tab === tabName);
  });
  
  $$('.main-tab-content').forEach(content => {
    content.classList.toggle('active', content.id === `main-${tabName}`);
  });
  
  // Handle plot rendering/resizing when tab becomes visible
  setTimeout(() => {
    if (tabName === 'forecast') {
      if (state.forecastResult) {
        // Render forecast plot if not already rendered
        if (!isPlotRendered('forecast-plot')) {
          plotForecast(state.forecastResult, 'forecast-plot');
        } else {
          safeResize('forecast-plot');
        }
        show(els.forecastCard);
        hide(els.forecastEmpty);
      } else {
        hide(els.forecastCard);
        show(els.forecastEmpty);
      }
    } else if (tabName === 'training') {
      if (state.trainingMetrics) {
        // Render training curves if not already rendered
        if (!isPlotRendered('training-plot')) {
          plotTrainingCurves(state.trainingMetrics, 'training-plot');
        } else {
          safeResize('training-plot');
        }
        show(els.trainingPlotCard);
        hide(els.trainingEmpty);
      } else {
        hide(els.trainingPlotCard);
        show(els.trainingEmpty);
      }
    } else if (tabName === 'overview') {
      if (state.dataset) {
        if (!isPlotRendered('data-plot')) {
          plotDataset(state.dataset, 'data-plot');
        } else {
          safeResize('data-plot');
        }
      }
    }
  }, 50);
}

// ============================================================================
// Model Type Dependent UI
// ============================================================================

function updateModelTypeUI() {
  const modelType = els.modelType.value;
  
  // Show/hide transformer specific section
  const isTransformer = modelType === 'transformer';
  toggle(els.transformerSection, isTransformer);
  
  // Show/hide attention section for attention variants
  const isAttention = modelType === 'lstm_attn' || modelType === 'gru_attn';
  toggle(els.attentionSection, isAttention);
  
  // Show/hide bidirectional for RNNs
  const isRNN = modelType === 'lstm' || modelType === 'gru' || modelType === 'lstm_attn' || modelType === 'gru_attn';
  // bidirectional is always shown but only used for RNNs
  
  // Update output head section visibility
  // Always show output head section
}

// ============================================================================
// Dataset Handling
// ============================================================================

async function loadDataset(data, source) {
  const validation = validateData(data);
  if (!validation.valid) {
    showToast('danger', 'Invalid Data', validation.error);
    return false;
  }
  
  state.dataset = data;
  state.datasetShape = [validation.nTimesteps, validation.nChannels];
  state.datasetSource = source;
  state.nChannels = validation.nChannels;
  state.visibleChannels = new Set(Array.from({ length: validation.nChannels }, (_, i) => i));
  
  // Update UI
  renderDatasetInfo();
  renderChannelToggles('data-channel-toggles', onChannelToggle);
  renderChannelToggles('forecast-channel-toggles', onChannelToggle);
  plotDataset(data, 'data-plot');
  
  // Enable training tab
  els.trainBtn.disabled = false;
  els.trainBtn.textContent = 'Start Training';
  
  // Switch to overview
  switchMainTab('overview');
  
  showToast('success', 'Data Loaded', `${validation.nTimesteps} timesteps × ${validation.nChannels} channels`);
  return true;
}

function renderDatasetInfo() {
  if (!state.dataset) return;
  
  const [nTimesteps, nChannels] = state.datasetShape;
  const sourceLabel = state.datasetSource === 'generated' ? 'Generated' : 'Uploaded';
  
  setHTML(els.datasetStats, `
    <div class="stat-item">
      <div class="stat-value">${nTimesteps.toLocaleString()}</div>
      <div class="stat-label">Timesteps</div>
    </div>
    <div class="stat-item">
      <div class="stat-value">${nChannels}</div>
      <div class="stat-label">Channels</div>
    </div>
    <div class="stat-item">
      <div class="stat-value">${(nTimesteps * nChannels).toLocaleString()}</div>
      <div class="stat-label">Total Points</div>
    </div>
    <div class="stat-item">
      <div class="stat-value">${sourceLabel}</div>
      <div class="stat-label">Source</div>
    </div>
  `);
  
  // Show dataset stats section
  show(els.datasetInfoSection);
  
  // Update split preview
  updateSplitPreview();
}

function updateSplitPreview() {
  if (!state.dataset) return;
  
  const seqLen = parseInt(els.seqLength.value) || 50;
  const horizon = parseInt(els.forecastHorizon.value) || 20;
  const trainSplit = parseFloat(els.trainSplit.value) || 0.8;
  const valSplit = parseFloat(els.valSplit.value) || 0.1;
  const stride = parseInt(els.stride.value) || 1;
  
  const nSamples = Math.max(0, Math.floor((state.dataset.length - seqLen - horizon) / stride) + 1);
  const nTrain = Math.floor(nSamples * trainSplit);
  const nVal = Math.floor(nSamples * valSplit);
  const nTest = nSamples - nTrain - nVal;
  
  setHTML(els.splitPreview, `
    <div class="split-item">
      <span class="split-label">Total Samples</span>
      <span class="split-value">${nSamples > 0 ? nSamples : '—'}</span>
    </div>
    <div class="split-item">
      <span class="split-label">Train</span>
      <span class="split-value">${nTrain > 0 ? nTrain : '—'}</span>
    </div>
    <div class="split-item">
      <span class="split-label">Validation</span>
      <span class="split-value">${nVal > 0 ? nVal : '—'}</span>
    </div>
    <div class="split-item">
      <span class="split-label">Test</span>
      <span class="split-value">${nTest > 0 ? nTest : '—'}</span>
    </div>
  `);
}

// ============================================================================
// Data Generation
// ============================================================================

async function generateData() {
  const config = {
    num_channels: parseInt(els.genChannels.value) || 3,
    num_timesteps: parseInt(els.genTimesteps.value) || 400,
    noise_level: parseFloat(els.genNoise.value) || 0.1,
    trend_strength: parseFloat(els.genTrend.value) || 0.01,
    seasonality_period: parseInt(els.genSeasonPeriod.value) || 50,
    seasonality_strength: parseFloat(els.genSeasonStrength.value) || 0.5,
    pattern: els.genPattern.value || 'mixed',
    seed: els.genSeed.value ? parseInt(els.genSeed.value) : null,
  };
  
  const btn = els.generateBtn;
  const originalText = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner" style="width:16px;height:16px;border-width:2px;margin-right:8px"></span> Generating...';
  
  try {
    const result = await api.generateData(config);
    await loadDataset(result.data, 'generated');
  } catch (error) {
    showToast('danger', 'Generation Failed', error.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = originalText;
  }
}

// ============================================================================
// File Upload
// ============================================================================

function handleFileUpload(file) {
  if (!file) return;
  
  if (!file.name.endsWith('.csv')) {
    showToast('warning', 'Invalid File', 'Please select a CSV file');
    return;
  }
  
  const reader = new FileReader();
  reader.onload = async (e) => {
    try {
      const text = e.target.result;
      const hasHeader = confirm('Does the CSV file have a header row?');
      const data = parseCSV(text, hasHeader);
      await loadDataset(data, 'uploaded');
    } catch (error) {
      showToast('danger', 'Parse Error', 'Failed to parse CSV file');
    }
  };
  reader.readAsText(file);
}

// ============================================================================
// Training Configuration
// ============================================================================

function getTrainingConfig() {
  const modelType = els.modelType.value;
  
  return {
    data: state.dataset,
    preprocessing: {
      scaler_type: els.scalerType.value,
      sequence_length: parseInt(els.seqLength.value) || 50,
      forecast_horizon: parseInt(els.forecastHorizon.value) || 20,
      train_split: parseFloat(els.trainSplit.value) || 0.8,
      val_split: parseFloat(els.valSplit.value) || 0.1,
      stride: parseInt(els.stride.value) || 1,
      augment_train: els.augmentTrain.checked,
      noise_std: parseFloat(els.noiseStd.value) || 0.01,
    },
    model: {
      model_type: modelType,
      hidden_size: parseInt(els.hiddenSize.value) || 128,
      num_layers: parseInt(els.numLayers.value) || 3,
      dropout: parseFloat(els.dropout.value) || 0.2,
      learning_rate: parseFloat(els.learningRate.value) || 0.001,
      batch_size: parseInt(els.batchSize.value) || 32,
      epochs: parseInt(els.epochs.value) || 100,
      weight_decay: parseFloat(els.weightDecay.value) || 0.0001,
      scheduler: els.scheduler.value,
      gradient_clip: parseFloat(els.gradientClip.value) || 1.0,
      patience: parseInt(els.patience.value) || 15,
      min_delta: parseFloat(els.minDelta.value) || 0.00001,
      // Common improvements
      use_layer_norm: els.useLayerNorm.checked,
      use_residual: els.useResidual.checked,
      bidirectional: els.bidirectional.value === 'true',
      activation: els.activation.value,
      attention_type: els.attentionType.value,
      output_head_type: els.outputHeadType.value,
      output_head_layers: parseInt(els.outputHeadLayers.value) || 2,
      output_head_hidden: parseInt(els.outputHeadHidden.value) || 256,
      // Transformer specific
      nhead: parseInt(els.nhead.value) || 8,
      dim_feedforward: parseInt(els.dimFeedforward.value) || 512,
      transformer_layers: parseInt(els.transformerLayers.value) || 4,
      transformer_dropout: parseFloat(els.transformerDropout.value) || 0.1,
      use_transformer_decoder: els.useTransformerDecoder.checked,
      learnable_pos_enc: els.learnablePosEnc.checked,
    },
    forecast_steps: parseInt(els.forecastSteps.value) || 20,
  };
}

function validateTrainingConfig() {
  if (!state.dataset) {
    showToast('warning', 'No Data', 'Please generate or upload data first');
    return false;
  }
  
  const seqLen = parseInt(els.seqLength.value) || 50;
  const horizon = parseInt(els.forecastHorizon.value) || 20;
  
  if (state.dataset.length < seqLen + horizon + 10) {
    showToast('warning', 'Insufficient Data', `Need at least ${seqLen + horizon + 10} timesteps for current settings`);
    return false;
  }
  
  return true;
}

// ============================================================================
// Training
// ============================================================================

async function startTraining() {
  if (!validateTrainingConfig()) return;
  
  state.isTraining = true;
  state.trainingAborted = false;
  state.trainingConfig = getTrainingConfig();
  state.trainingMetrics = null;
  state.trainingHistory = [];
  
  // UI updates - with defensive null checks
  const requiredElements = [
    'trainBtn', 'stopTrainBtn', 'trainingStatusSection', 'trainingProgressSection', 
    'liveMetricsSection', 'progressBar', 'progressText',
    'liveEpoch', 'liveTrainLoss', 'liveValLoss', 'liveTrainMAE', 'liveValMAE', 'liveLR', 'liveTime'
  ];
  
  for (const key of requiredElements) {
    if (!els[key]) {
      console.error(`Missing element: ${key}`);
      showToast('danger', 'UI Error', `Missing required element: ${key}`);
      return;
    }
  }
  
  els.trainBtn.disabled = true;
  els.trainBtn.innerHTML = '<span class="spinner" style="width:16px;height:16px;border-width:2px;margin-right:8px"></span> Training...';
  els.stopTrainBtn.disabled = false;
  show(els.trainingStatusSection);
  show(els.trainingProgressSection);
  show(els.liveMetricsSection);
  
  // Reset progress
  updateTrainingStatus('running', 'Initializing...', 'Preparing data and model');
  els.progressBar.style.width = '0%';
  setText(els.progressText, '0%');
  
  // Reset live metrics
  setText(els.liveEpoch, '—');
  setText(els.liveTrainLoss, '—');
  setText(els.liveValLoss, '—');
  setText(els.liveTrainMAE, '—');
  setText(els.liveValMAE, '—');
  setText(els.liveLR, '—');
  setText(els.liveTime, '—');
  
  switchSidebarTab('training');
  
  try {
    // For now, we use the simple forecast endpoint
    // In a real app, you'd use WebSockets or polling for live updates
    const result = await api.forecast(state.trainingConfig);
    
    if (state.trainingAborted) return;
    
    // Store results
    state.trainingMetrics = result.metrics;
    state.forecastResult = result;
    
    // Update UI with results
    renderTrainingResults(result);
    renderForecastResults(result);
    
    // Enable results tab
    show(els.resultsTab);
    
    // Plot training curves
    plotTrainingCurves(result.metrics, 'training-plot');
    
    // Plot forecast
    plotForecast(result, 'forecast-plot');
    
    updateTrainingStatus('completed', 'Training Completed', `Best epoch: ${result.metrics?.best_epoch ?? '—'}, Val loss: ${formatNumber(result.metrics?.best_val_loss)}`);
    els.progressBar.style.width = '100%';
    setText(els.progressText, '100%');
    
    const totalTrainSeconds = sum(result.metrics?.epoch_times);
    showToast('success', 'Training Complete', totalTrainSeconds > 0
      ? `Model trained in ${totalTrainSeconds.toFixed(1)}s`
      : 'Model trained successfully');
    
  } catch (error) {
    if (state.trainingAborted) return;
    
    updateTrainingStatus('error', 'Training Failed', error.message);
    showToast('danger', 'Training Failed', error.message);
  } finally {
    state.isTraining = false;
    els.trainBtn.disabled = false;
    els.trainBtn.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg> Start Training';
    els.stopTrainBtn.disabled = true;
  }
}

function stopTraining() {
  state.trainingAborted = true;
  showToast('warning', 'Training Stopped', 'Training was cancelled by user');
}

function updateTrainingStatus(status, label, detail) {
  if (!els.statusIndicator || !els.statusLabel || !els.statusDetail) {
    console.warn('updateTrainingStatus: missing status elements');
    return;
  }
  els.statusIndicator.className = `status-indicator ${status}`;
  setText(els.statusLabel, label);
  setText(els.statusDetail, detail);
}

function renderTrainingResults(result) {
  if (!els.finalMetrics || !els.trainingResultsSection) {
    console.warn('renderTrainingResults: missing elements');
    return;
  }
  
  const metrics = result.metrics || {};
  
  // Final metrics
  setHTML(els.finalMetrics, `
    <div class="metric-card">
      <div class="metric-value">${formatNumber(metrics.best_val_loss)}</div>
      <div class="metric-label">Best Val Loss</div>
    </div>
    <div class="metric-card">
      <div class="metric-value">${metrics.best_epoch ?? '—'}</div>
      <div class="metric-label">Best Epoch</div>
    </div>
    <div class="metric-card">
      <div class="metric-value">${formatNumber(lastValue(metrics.train_loss))}</div>
      <div class="metric-label">Final Train Loss</div>
    </div>
    <div class="metric-card">
      <div class="metric-value">${formatNumber(lastValue(metrics.val_loss))}</div>
      <div class="metric-label">Final Val Loss</div>
    </div>
    <div class="metric-card">
      <div class="metric-value">${formatNumber(lastValue(metrics.train_mae))}</div>
      <div class="metric-label">Train MAE</div>
    </div>
    <div class="metric-card">
      <div class="metric-value">${formatNumber(lastValue(metrics.val_mae))}</div>
      <div class="metric-label">Val MAE</div>
    </div>
    <div class="metric-card">
      <div class="metric-value">${formatTime(sum(metrics.epoch_times) * 1000)}</div>
      <div class="metric-label">Total Time</div>
    </div>
    <div class="metric-card">
      <div class="metric-value">${result.model_info?.parameters?.toLocaleString() || '—'}</div>
      <div class="metric-label">Parameters</div>
    </div>
  `);
  
  // Show training results
  show(els.trainingResultsSection);
}

function updateLiveMetrics(metrics) {
  // This would be called during training if we had WebSocket/polling
  // For now, just a placeholder
}

// ============================================================================
// Forecast Results
// ============================================================================

function renderForecastResults(result) {
  if (!result) return;
  if (!els.resultsSummary || !els.deviceInfo || !els.resultsSection || !els.deviceInfoSection || !els.downloadForecastBtn) {
    console.warn('renderForecastResults: missing elements');
    return;
  }
  
  const metrics = result.metrics || {};
  const modelInfo = result.model_info || {};
  const epochCount = Array.isArray(metrics.epoch_times) ? metrics.epoch_times.length
    : (Array.isArray(metrics.train_loss) ? metrics.train_loss.length : 0);
  
  // Summary cards
  setHTML(els.resultsSummary, `
    <div class="result-card">
      <div class="result-card-title">Best Validation Loss</div>
      <div class="result-card-value">${formatNumber(metrics.best_val_loss)}</div>
      <div class="result-card-sub">Epoch ${metrics.best_epoch ?? '—'} of ${epochCount}</div>
    </div>
    <div class="result-card">
      <div class="result-card-title">Model</div>
      <div class="result-card-value">${modelInfo.model_type?.toUpperCase() || 'LSTM'}</div>
      <div class="result-card-sub">${modelInfo.parameters?.toLocaleString() || '—'} parameters</div>
    </div>
    <div class="result-card">
      <div class="result-card-title">Training Time</div>
      <div class="result-card-value">${formatTime(sum(metrics.epoch_times) * 1000)}</div>
      <div class="result-card-sub">${epochCount} epochs</div>
    </div>
    <div class="result-card">
      <div class="result-card-title">Forecast Horizon</div>
      <div class="result-card-value">${result.future_forecast?.length || 0} steps</div>
      <div class="result-card-sub">${state.nChannels} channels</div>
    </div>
  `);
  
  // Device info
  setHTML(els.deviceInfo, `
    <div class="info-row"><span>Device</span><span><span class="badge ${state.deviceInfo?.cuda_available ? 'badge-success' : 'badge-warning'}">${state.deviceInfo?.device_type?.toUpperCase() || 'CPU'}</span></span></div>
    ${state.deviceInfo?.device_name ? `<div class="info-row"><span>GPU</span><span>${state.deviceInfo.device_name}</span></div>` : ''}
    <div class="info-row"><span>PyTorch</span><span>${state.deviceInfo?.pytorch_version || '—'}</span></div>
  `);
  
  // Show results
  show(els.resultsSection);
  show(els.deviceInfoSection);
  show(els.downloadForecastBtn);
}

// ============================================================================
// Device Detection
// ============================================================================

async function detectDevice() {
  try {
    const info = await api.device();
    state.deviceInfo = info;
    
    const badge = els.deviceBadge;
    const icon = els.deviceIcon;
    const text = els.deviceText;
    
    if (info.cuda_available) {
      badge.className = 'device-badge gpu';
      icon.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg>';
      text.textContent = `GPU: ${info.device_name} (CUDA)`;
    } else {
      badge.className = 'device-badge cpu';
      icon.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="2" y="3" width="20" height="14" rx="2"></rect><line x1="8" y1="21" x2="16" y2="21"></line><line x1="12" y1="17" x2="12" y2="21"></line></svg>';
      text.textContent = 'CPU Mode';
    }
    
    // Enable docs button if we have device info
    if (els.docsBtn) {
      els.docsBtn.disabled = false;
    }
  } catch (error) {
    console.warn('Device detection failed:', error);
  }
}

// ============================================================================
// Download Functions
// ============================================================================

function downloadPlot() {
  let plotId = 'data-plot';
  if (state.activeMainTab === 'forecast') plotId = 'forecast-plot';
  else if (state.activeMainTab === 'training') plotId = 'training-plot';
  
  const plotEl = document.getElementById(plotId);
  if (!plotEl || !isPlotRendered(plotId)) {
    showToast('warning', 'Download Failed', 'Plot not available');
    return;
  }
  
  try {
    Plotly.downloadImage(plotEl, {
      format: 'png',
      width: 1600,
      height: 1000,
      filename: `timeseries-${state.activeMainTab}-${Date.now()}`,
    });
  } catch (e) {
    console.error('downloadPlot failed:', e);
    showToast('danger', 'Download Failed', e.message);
  }
}

function downloadData() {
  if (!state.dataset) return;
  
  const csv = state.dataset.filter(Array.isArray).map(row => row.join(',')).join('\n');
  const blob = new Blob([csv], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `timeseries-data-${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

function downloadForecast() {
  if (!Array.isArray(state.forecastResult?.future_forecast) || state.forecastResult.future_forecast.length === 0) {
    showToast('warning', 'Download Failed', 'No forecast available');
    return;
  }
  
  const data = state.forecastResult.future_forecast.filter(Array.isArray);
  const header = Array.from({ length: state.nChannels }, (_, i) => `channel_${i + 1}`).join(',');
  const csv = [header, ...data.map(row => row.join(','))].join('\n');
  
  const blob = new Blob([csv], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `timeseries-forecast-${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

// ============================================================================
// Event Handlers
// ============================================================================

function bindEvents() {
  // Sidebar tabs
  $$('.sidebar-tab-btn').forEach(btn => {
    btn.addEventListener('click', () => switchSidebarTab(btn.dataset.tab));
  });
  
  // Main tabs
  $$('.main-tab-btn').forEach(btn => {
    btn.addEventListener('click', () => switchMainTab(btn.dataset.tab));
  });
  
  // Sidebar toggle (works on both mobile and desktop)
  els.sidebarToggle.addEventListener('click', () => {
    const isMobile = window.innerWidth <= 1024;
    if (isMobile) {
      state.sidebarOpen = !state.sidebarOpen;
      els.appSidebar.classList.toggle('open', state.sidebarOpen);
      els.sidebarToggle.setAttribute('aria-expanded', state.sidebarOpen);
    } else {
      // Desktop: toggle collapsed state
      const isCollapsed = els.appSidebar.classList.toggle('collapsed');
      document.querySelector('.app').classList.toggle('sidebar-collapsed', isCollapsed);
      els.sidebarToggle.setAttribute('aria-expanded', !isCollapsed);
      els.sidebarToggle.setAttribute('aria-label', isCollapsed ? 'Expand sidebar' : 'Collapse sidebar');
    }
  });
  
  els.sidebarClose.addEventListener('click', () => {
    const isMobile = window.innerWidth <= 1024;
    if (isMobile) {
      state.sidebarOpen = false;
      els.appSidebar.classList.remove('open');
      els.sidebarToggle.setAttribute('aria-expanded', 'false');
    } else {
      // Desktop: expand sidebar
      els.appSidebar.classList.remove('collapsed');
      document.querySelector('.app').classList.remove('sidebar-collapsed');
      els.sidebarToggle.setAttribute('aria-expanded', 'true');
      els.sidebarToggle.setAttribute('aria-label', 'Collapse sidebar');
    }
  });
  
  // Docs button - navigate to /docs
  if (els.docsBtn) {
    els.docsBtn.addEventListener('click', () => {
      window.location.href = '/docs';
    });
  }
  
  // Generate data
  els.generateBtn.addEventListener('click', generateData);
  
  // File upload
  els.uploadInput.addEventListener('change', (e) => handleFileUpload(e.target.files[0]));
  els.uploadArea.addEventListener('dragover', (e) => { e.preventDefault(); els.uploadArea.classList.add('drag-over'); });
  els.uploadArea.addEventListener('dragleave', () => els.uploadArea.classList.remove('drag-over'));
  els.uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    els.uploadArea.classList.remove('drag-over');
    if (e.dataTransfer.files[0]) handleFileUpload(e.dataTransfer.files[0]);
  });
  els.uploadArea.addEventListener('click', () => els.uploadInput.click());
  
  // Model type change
  if (els.modelType) {
    els.modelType.addEventListener('change', updateModelTypeUI);
  }
  
  // Show/hide noise std based on augment checkbox
  if (els.augmentTrain) {
    els.augmentTrain.addEventListener('change', (e) => {
      toggle(els.noiseStdGroup, e.target.checked);
    });
  }
  
  // Training
  els.trainBtn.addEventListener('click', startTraining);
  els.stopTrainBtn.addEventListener('click', stopTraining);
  
  // Split preview updates
  [els.seqLength, els.forecastHorizon, els.trainSplit, els.valSplit, els.stride].forEach(el => {
    if (el) el.addEventListener('input', updateSplitPreview);
  });
  
  // Download buttons
  if (els.downloadPlotBtn) els.downloadPlotBtn.addEventListener('click', downloadPlot);
  if (els.downloadDataBtn) els.downloadDataBtn.addEventListener('click', downloadData);
  if (els.downloadForecastBtn) els.downloadForecastBtn.addEventListener('click', downloadForecast);
  
  // Window resize for plots
  window.addEventListener('resize', () => {
    ['data-plot', 'forecast-plot', 'training-plot'].forEach(id => {
      safeResize(id);
    });
  });
  
  // Keyboard shortcuts
  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey) {
      if (e.key === 'Enter' && !state.isTraining && els.trainBtn && !els.trainBtn.disabled) {
        e.preventDefault();
        startTraining();
      }
      if (e.key === 's') {
        e.preventDefault();
        downloadData();
      }
    }
  });
}

// ============================================================================
// Initialization
// ============================================================================

function cacheElements() {
  // Layout
  els.appSidebar = $('#app-sidebar');
  els.sidebarToggle = $('#sidebar-toggle');
  els.sidebarClose = $('#sidebar-close');
  els.sidebarTitle = $('#sidebar-title');
  
  // Header
  els.deviceBadge = $('#device-badge');
  els.deviceIcon = $('#device-icon');
  els.deviceText = $('#device-text');
  
  // Dataset
  els.genChannels = $('#gen-channels');
  els.genTimesteps = $('#gen-timesteps');
  els.genNoise = $('#gen-noise');
  els.genTrend = $('#gen-trend');
  els.genSeasonPeriod = $('#gen-season-period');
  els.genSeasonStrength = $('#gen-season-strength');
  els.genPattern = $('#gen-pattern');
  els.genSeed = $('#gen-seed');
  els.generateBtn = $('#generate-btn');
  
  els.uploadArea = $('#upload-area');
  els.uploadInput = $('#upload-input');
  
  // Preprocessing
  els.scalerType = $('#scaler-type');
  els.seqLength = $('#seq-length');
  els.forecastHorizon = $('#forecast-horizon');
  els.trainSplit = $('#train-split');
  els.valSplit = $('#val-split');
  els.stride = $('#stride');
  els.augmentTrain = $('#augment-train');
  els.noiseStd = $('#noise-std');
  els.noiseStdGroup = $('#noise-std-group');
  els.splitPreview = $('#split-preview');
  
  // Model
  els.modelType = $('#model-type');
  els.hiddenSize = $('#hidden-size');
  els.numLayers = $('#num-layers');
  els.dropout = $('#dropout');
  els.learningRate = $('#learning-rate');
  els.batchSize = $('#batch-size');
  els.epochs = $('#epochs');
  els.forecastSteps = $('#forecast-steps');
  
  // Model improvements
  els.useLayerNorm = $('#use-layer-norm');
  els.useResidual = $('#use-residual');
  els.bidirectional = $('#bidirectional');
  els.activation = $('#activation');
  els.attentionType = $('#attention-type');
  els.outputHeadType = $('#output-head-type');
  els.outputHeadLayers = $('#output-head-layers');
  els.outputHeadHidden = $('#output-head-hidden');
  
  // Transformer specific
  els.nhead = $('#nhead');
  els.dimFeedforward = $('#dim-feedforward');
  els.transformerLayers = $('#transformer-layers');
  els.transformerDropout = $('#transformer-dropout');
  els.useTransformerDecoder = $('#use-transformer-decoder');
  els.learnablePosEnc = $('#learnable-pos-enc');
  
  // Sections
  els.transformerSection = $('#transformer-section');
  els.attentionSection = $('#attention-section');
  els.outputSection = $('#output-section');
  
  // Training
  els.weightDecay = $('#weight-decay');
  els.gradientClip = $('#gradient-clip');
  els.scheduler = $('#scheduler');
  els.patience = $('#patience');
  els.minDelta = $('#min-delta');
  
  els.trainBtn = $('#train-btn');
  els.stopTrainBtn = $('#stop-train-btn');
  els.trainingStatusSection = $('#training-status-section');
  els.trainingProgressSection = $('#training-progress-section');
  els.liveMetricsSection = $('#live-metrics-section');
  els.trainingResultsSection = $('#training-results-section');
  
  els.statusIndicator = $('#status-indicator');
  els.statusLabel = $('#status-label');
  els.statusDetail = $('#status-detail');
  els.progressBar = $('#progress-bar');
  els.progressText = $('#progress-text');
  
  els.liveEpoch = $('#live-epoch');
  els.liveTrainLoss = $('#live-train-loss');
  els.liveValLoss = $('#live-val-loss');
  els.liveTrainMAE = $('#live-train-mae');
  els.liveValMAE = $('#live-val-mae');
  els.liveLR = $('#live-lr');
  els.liveTime = $('#live-time');
  
  els.finalMetrics = $('#final-metrics');
  
  // Dataset info
  els.datasetInfoSection = $('#dataset-info-section');
  els.datasetStats = $('#dataset-stats');
  
  // Main content cards
  els.forecastCard = $('#forecast-card');
  els.trainingPlotCard = $('#training-plot-card');
  els.emptyState = $('#empty-state');
  els.forecastEmpty = $('#forecast-empty');
  els.trainingEmpty = $('#training-empty');
  
  // Results
  els.resultsTab = $('#results-tab');
  els.resultsSection = $('#results-section');
  els.resultsSummary = $('#results-summary');
  els.deviceInfo = $('#device-info');
  els.deviceInfoSection = $('#device-info-section');
  
  // Downloads
  els.downloadPlotBtn = $('#download-plot-btn');
  els.downloadDataBtn = $('#download-data-btn');
  els.downloadForecastBtn = $('#download-forecast-btn');
  
  // Navigation
  els.docsBtn = $('[data-page="docs"]');
}

async function init() {
  cacheElements();
  bindEvents();
  await detectDevice();
  
  // Initialize model type UI
  updateModelTypeUI();
  
  // Set initial active tabs
  switchSidebarTab('dataset');
  switchMainTab('overview');
  
  // Update split preview with defaults
  updateSplitPreview();
  
  // Initialize noise std group visibility
  toggle(els.noiseStdGroup, els.augmentTrain?.checked);
  
  console.log('Time-Series Forecasting App initialized');
}

// Start app when DOM is ready
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}

// Export for debugging
window.appState = state;
window.appEls = els;