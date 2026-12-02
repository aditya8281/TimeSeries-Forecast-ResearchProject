/**
 * API Client Module
 * Handles all communication with the backend API
 */

const API_BASE = '';

class ApiError extends Error {
  constructor(message, status, data) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.data = data;
  }
}

async function request(endpoint, options = {}) {
  const url = `${API_BASE}${endpoint}`;
  const config = {
    headers: {
      'Content-Type': 'application/json',
      ...options.headers,
    },
    ...options,
  };

  if (config.body && typeof config.body === 'object') {
    config.body = JSON.stringify(config.body);
  }

  try {
    const response = await fetch(url, config);
    const data = await response.json().catch(() => ({}));
    
    if (!response.ok) {
      throw new ApiError(
        data.detail || data.message || `HTTP ${response.status}`,
        response.status,
        data
      );
    }
    
    return data;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    throw new ApiError(error.message || 'Network error', 0, null);
  }
}

// API Methods
export const api = {
  // Health & Device
  health() {
    return request('/health');
  },
  
  device() {
    return request('/api/device');
  },

  // Data Generation
  generateData(config) {
    return request('/api/generate', {
      method: 'POST',
      body: config,
    });
  },

  // Forecasting
  forecast(config) {
    return request('/api/forecast', {
      method: 'POST',
      body: config,
    });
  },

  // Plot Endpoints
  forecastPlot(config) {
    return request('/api/plot/forecast', {
      method: 'POST',
      body: config,
    });
  },

  trainingPlot(config) {
    return request('/api/plot/training', {
      method: 'POST',
      body: config,
    });
  },
};

// Utility: CSV Parser
export function parseCSV(text, hasHeader = true) {
  const lines = text.trim().split('\n');
  const startLine = hasHeader ? 1 : 0;
  
  const data = [];
  for (let i = startLine; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    
    const row = line.split(',').map(v => {
      const trimmed = v.trim();
      const num = parseFloat(trimmed);
      return isNaN(num) ? null : num;
    });

    // Keep incomplete rows (null cells) instead of silently dropping them:
    // dropping rows from a time series shifts the timeline (data corruption),
    // and silent loss gives the user no chance to fix their file.
    // validateData() rejects the dataset with "Invalid value at row i, channel j".
    data.push(row);
  }
  
  return data;
}

// Utility: Data validation
export function validateData(data) {
  if (!data || !Array.isArray(data) || data.length === 0) {
    return { valid: false, error: 'No data provided' };
  }
  
  const nChannels = data[0]?.length;
  if (!nChannels || nChannels === 0) {
    return { valid: false, error: 'Invalid data format' };
  }
  
  for (let i = 0; i < data.length; i++) {
    if (!Array.isArray(data[i]) || data[i].length !== nChannels) {
      return { valid: false, error: `Row ${i} has inconsistent number of channels` };
    }
    for (let j = 0; j < nChannels; j++) {
      if (typeof data[i][j] !== 'number' || isNaN(data[i][j])) {
        return { valid: false, error: `Invalid value at row ${i}, channel ${j}` };
      }
    }
  }
  
  return { valid: true, nChannels, nTimesteps: data.length };
}

// Utility: Format numbers
export function formatNumber(num, precision = 4) {
  if (num === null || num === undefined || isNaN(num)) return '—';
  if (Math.abs(num) < 0.0001 && num !== 0) return num.toExponential(2);
  return num.toFixed(precision);
}

export function formatTime(ms) {
  if (ms < 1000) return `${ms.toFixed(0)}ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)}s`;
  return `${(ms / 60000).toFixed(1)}m`;
}