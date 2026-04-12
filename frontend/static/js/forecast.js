// Shared JS for unified forecasts dashboard (weather + electricity)

function getCSRFToken() {
    const el = document.querySelector('meta[name=csrf-token]');
    return el ? el.getAttribute('content') : '';
}

function setLoading(containerId, buttonId, isLoading) {
    const container = document.getElementById(containerId);
    const button = document.getElementById(buttonId);
    if (!container || !button) return;

    container.style.display = isLoading ? 'block' : 'none';
    button.disabled = isLoading;
}

async function callForecastApi(endpoint, payload) {
    const headers = {
        'Content-Type': 'application/json',
    };
    const csrf = getCSRFToken();
    if (csrf) headers['X-CSRFToken'] = csrf;

    const response = await fetch(endpoint, {
        method: 'POST',
        headers,
        body: JSON.stringify(payload),
    });

    if (!response.ok) {
        const text = await response.text();
        throw new Error(`HTTP ${response.status}: ${text}`);
    }
    return response.json();
}

async function callForecastHealthApi(region) {
    const safeRegion = encodeURIComponent(region || 'all');
    const endpoint = `/api/forecast/health?region=${safeRegion}&snapshot_limit=12`;
    const response = await fetch(endpoint, {
        method: 'GET',
        credentials: 'same-origin',
    });

    if (!response.ok) {
        const text = await response.text();
        throw new Error(`HTTP ${response.status}: ${text}`);
    }

    return response.json();
}

function renderPlaceholderError(targetId, message) {
    const el = document.getElementById(targetId);
    if (!el) return;
    el.innerHTML = `
        <div class="alert alert-danger" role="alert">
            <i class="fas fa-exclamation-triangle me-1"></i>${message}
        </div>
    `;
}

function renderJsonPretty(targetId, title, data) {
    const el = document.getElementById(targetId);
    if (!el) return;
    el.innerHTML = `
        <div class="text-start">
            <h6 class="fw-bold mb-2">${title}</h6>
            <pre class="bg-light p-2 rounded small" style="max-height: 320px; overflow:auto;">
${JSON.stringify(data, null, 2)}
            </pre>
        </div>
    `;
}

function healthStatusClass(status) {
    const key = (status || 'insufficient_data').toLowerCase();
    if (key === 'critical') return 'health-status-critical';
    if (key === 'warning') return 'health-status-warning';
    if (key === 'ok') return 'health-status-ok';
    return 'health-status-insufficient_data';
}

function buildSparklineSvg(values, color) {
    const valid = (Array.isArray(values) ? values : [])
        .map(v => Number(v))
        .filter(v => Number.isFinite(v));

    if (valid.length < 2) {
        return '<span class="text-muted" title="Need at least 2 health snapshots for trend">-</span>';
    }

    const width = 130;
    const height = 30;
    const min = Math.min(...valid);
    const max = Math.max(...valid);
    const range = Math.max(max - min, 1e-6);

    const pts = valid.map((value, idx) => {
        const x = (idx / (valid.length - 1)) * width;
        const y = height - ((value - min) / range) * height;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');

    return `
        <svg width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="health trend">
            <polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}"></polyline>
        </svg>
    `;
}

function renderForecastHealthCard(payload, region) {
    const host = document.getElementById('forecastHealthContent');
    if (!host) return;

    if (!payload || payload.success === false) {
        const msg = payload && payload.error ? payload.error : 'Could not load health metrics';
        host.innerHTML = `<div class="alert alert-danger py-2 mb-0">${msg}</div>`;
        return;
    }

    const metrics = payload.forecast_health || {};
    const status = payload.status_flags || metrics.status_flags || {};
    const flags = status.flags || {};
    const snapshots = Array.isArray(payload.snapshots) ? payload.snapshots : [];

    if (!metrics.available) {
        host.innerHTML = `
            <div class="d-flex align-items-center mb-2">
                <span class="health-status-dot ${healthStatusClass(status.overall_status)}"></span>
                <strong class="small text-uppercase">${(status.overall_status || 'insufficient_data').replace('_', ' ')}</strong>
            </div>
            <div class="health-mini-note">Not enough matched predicted vs actual records for ${region || 'selected region'} yet.</div>
        `;
        return;
    }

    const missTrend = buildSparklineSvg(
        snapshots.slice().reverse().map(item => item.high_load_miss_rate_pct),
        '#f08c00',
    );
    const mapeTrend = buildSparklineSvg(
        snapshots.slice().reverse().map(item => item.mape_pct),
        '#0ca678',
    );

    const activeFlagLabels = Object.entries(flags)
        .filter(([_, value]) => value)
        .map(([name]) => name.replace(/_alert$/, '').replaceAll('_', ' '));

    const alertsBlock = activeFlagLabels.length
        ? `<div class="alert alert-warning py-2 px-2 mt-2 mb-0"><strong>Alerts:</strong> ${activeFlagLabels.join(', ')}</div>`
        : '<div class="health-mini-note mt-2">No active alert thresholds breached.</div>';

    host.innerHTML = `
        <div class="d-flex align-items-center justify-content-between mb-2">
            <div>
                <span class="health-status-dot ${healthStatusClass(status.overall_status)}"></span>
                <strong class="small text-uppercase">${(status.overall_status || 'unknown').replace('_', ' ')}</strong>
            </div>
            <span class="badge bg-light text-dark">n=${metrics.sample_count || 0}</span>
        </div>

        <div class="health-kpi-grid">
            <div class="health-kpi-item">
                <div class="health-kpi-label">High-load miss${metrics.high_load_insufficient_sample ? ' *' : ''}</div>
                <div class="health-kpi-value" ${metrics.high_load_insufficient_sample ? 'title="Insufficient high-load samples for reliable miss rate"' : ''}>${(metrics.high_load_miss_rate_pct ?? 0).toFixed(1)}%</div>
            </div>
            <div class="health-kpi-item">
                <div class="health-kpi-label">Peak error</div>
                <div class="health-kpi-value">${(metrics.peak_error_pct ?? 0).toFixed(1)}%</div>
            </div>
            <div class="health-kpi-item">
                <div class="health-kpi-label">Bias</div>
                <div class="health-kpi-value">${(metrics.bias_pct ?? 0).toFixed(1)}%</div>
            </div>
            <div class="health-kpi-item">
                <div class="health-kpi-label">MAPE</div>
                <div class="health-kpi-value">${(metrics.mape_pct ?? 0).toFixed(1)}%</div>
            </div>
        </div>

        <div class="mt-2">
            <div class="health-kpi-label">Miss Rate Trend</div>
            ${missTrend}
        </div>
        <div class="mt-1">
            <div class="health-kpi-label">MAPE Trend</div>
            ${mapeTrend}
        </div>
        ${alertsBlock}
    `;
}

async function refreshForecastHealth(region) {
    const host = document.getElementById('forecastHealthContent');
    if (!host) return;

    try {
        host.innerHTML = '<div class="health-mini-note">Refreshing health metrics...</div>';
        const payload = await callForecastHealthApi(region);
        renderForecastHealthCard(payload, region);
    } catch (err) {
        host.innerHTML = `<div class="alert alert-danger py-2 mb-0">Health fetch failed: ${err.message}</div>`;
    }
}

// -------- Weather rendering --------

function formatWeatherForecastDays(data) {
    let days = (data && Array.isArray(data.forecast_days) && data.forecast_days.length > 0)
        ? data.forecast_days
        : null;
    let analysis = (data && data.forecast_analysis) ? data.forecast_analysis : null;

    if (!days) {
        const predictionStr = (data && data.prediction)
            ? data.prediction
            : (typeof data === 'string' ? data : '');
        let cleaned = predictionStr.trim();
        cleaned = cleaned.replace(/^```json\s*/i, '')
            .replace(/^```\s*/i, '')
            .replace(/```\s*$/i, '')
            .trim();
        let forecast = null;
        try {
            forecast = JSON.parse(cleaned);
        } catch (e) {
            forecast = null;
        }
        if (forecast && Array.isArray(forecast.predictions) && forecast.predictions.length > 0) {
            days = forecast.predictions;
            analysis = forecast.analysis || null;
        }
    }

    return { days, analysis };
}

function renderWeatherForecast(targetId, data, method) {
    const el = document.getElementById(targetId);
    if (!el) return;

    if (!data || data.success === false) {
        const msg = data && data.error ? data.error : 'Prediction failed';
        el.innerHTML = `
            <div class="alert alert-danger">
                <i class="fas fa-exclamation-triangle me-2"></i>${msg}
            </div>
        `;
        return;
    }

    const { days, analysis } = formatWeatherForecastDays(data);
    const location = data.location || 'Tokyo';
    const numDays = data.prediction_days || data.timeframe || (Array.isArray(days) ? days.length : null) || '';
    const confidence = (data.confidence_level || '').toUpperCase();
    const methodLabel = (method === 'hybrid')
        ? 'Hybrid Smart Fallback'
        : (data.method || 'Ensemble');
    const badgeClass = (method === 'hybrid')
        ? 'bg-info'
        : 'bg-success';

    const confidenceBadge = (c) => {
        const map = { high: 'success', medium: 'warning', low: 'danger' };
        return `<span class="badge bg-${map[(c || '').toLowerCase()] || 'secondary'}">${(c || '').toUpperCase()}</span>`;
    };

    let dayCards = '';
    if (Array.isArray(days) && days.length > 0) {
        dayCards = days.map(d => {
            const dateLabel = d.date
                ? new Date(d.date + 'T12:00:00').toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric' })
                : `Day ${d.day}`;
            const precip = d.precipitation_chance != null ? d.precipitation_chance : 0;
            const precipBar = `<div class="progress" style="height:6px;" title="${precip}% precipitation">
                <div class="progress-bar bg-info" style="width:${precip}%"></div></div>`;
            const conditionText = d.conditions || '';
            const conditionIcon = (() => {
                const t = conditionText.toLowerCase();
                if (t.includes('snow')) return '🌨️';
                if (t.includes('rain') || t.includes('shower')) return '🌧️';
                if (t.includes('thunder') || t.includes('storm')) return '⛈️';
                if (t.includes('fog') || t.includes('mist')) return '🌫️';
                if (t.includes('overcast')) return '☁️';
                if (t.includes('partly cloudy') || t.includes('partly')) return '⛅';
                if (t.includes('cloudy')) return '🌥️';
                if (t.includes('clear') || t.includes('sunny')) return '☀️';
                return '🌤️';
            })();
            return `
                <div class="card border-0 shadow-sm mb-3">
                    <div class="card-body py-3">
                        <div class="row align-items-center">
                            <div class="col-2 text-center">
                                <div style="font-size:2rem;">${conditionIcon}</div>
                                <small class="text-muted fw-bold">${dateLabel}</small>
                            </div>
                            <div class="col-5">
                                <div class="fw-semibold mb-1">${conditionText}</div>
                                <small class="text-muted">🌧️ Rain chance: ${precip}%</small>
                                <div class="mt-1">${precipBar}</div>
                            </div>
                            <div class="col-3">
                                <div><span style="font-size:1.2rem;font-weight:600;">🌡️ ${d.temperature_c != null ? d.temperature_c + '°C' : '—'}</span></div>
                                <small class="text-muted">💧 Humidity: ${d.humidity_percent != null ? d.humidity_percent + '%' : '—'}</small><br>
                                <small class="text-muted">🌬️ Wind: ${d.wind_speed_kmh != null ? d.wind_speed_kmh + ' km/h' : '—'}</small>
                            </div>
                            <div class="col-2 text-center">
                                ${confidenceBadge(d.confidence)}
                                <div><small class="text-muted">confidence</small></div>
                            </div>
                        </div>
                    </div>
                </div>`;
        }).join('');
    } else {
        // Fallback: render prediction text with basic markdown formatting
        const raw = (data && data.prediction) ? data.prediction : JSON.stringify(data, null, 2);
        const formatted = raw
            .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
            .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
            .replace(/^• (.+)$/gm, '<li>$1</li>')
            .replace(/(<li>.*<\/li>\n?)+/g, '<ul class="mb-2">$&</ul>')
            .replace(/\n{2,}/g, '</p><p>')
            .replace(/\n/g, '<br>');
        dayCards = `
            <div class="card border-0 shadow-sm mb-3">
                <div class="card-body text-start"><p>${formatted}</p></div>
            </div>`;
    }

    const analysisBlock = analysis
        ? `<div class="alert alert-light border mt-3"><i class="fas fa-microscope me-2 text-info"></i><strong>Analysis:</strong> ${analysis}</div>`
        : '';

    el.innerHTML = `
        <div class="alert alert-success">
            <div class="d-flex justify-content-between align-items-center">
                <div>
                    <i class="fas fa-check-circle me-2"></i>
                    <strong>Weather Forecast Generated</strong>
                </div>
                <div class="text-end">
                    <span class="badge ${badgeClass}"><i class="fas fa-magic me-1"></i>${methodLabel}</span><br>
                    <span class="badge bg-secondary mt-1"><i class="fas fa-map-marker-alt me-1"></i>${location}</span>
                    <span class="badge bg-info mt-1"><i class="fas fa-calendar me-1"></i>${numDays} days</span>
                    ${confidence ? `<span class="badge bg-secondary mt-1"><i class="fas fa-shield-alt me-1"></i>${confidence}</span>` : ''}
                </div>
            </div>
        </div>
        <div class="prediction-content">${dayCards}${analysisBlock}</div>
    `;
}

// ---------------- Electricity rendering (summary cards) -----------------

function renderElectricityForecast(targetId, data) {
    const el = document.getElementById(targetId);
    if (!el) return;

    if (!data || data.success === false) {
        const msg = data && data.error ? data.error : 'Prediction failed';
        el.innerHTML = `
            <div class="alert alert-danger">
                <i class="fas fa-exclamation-triangle me-2"></i>${msg}
            </div>
        `;
        return;
    }

    const location = data.location || 'Tokyo';
    const days = data.prediction_days || '';
    const avg = data.predicted_avg_mw;
    const peak = data.predicted_peak_mw;
    const low = data.predicted_low_mw;
    const conf = data.confidence_level || '';
    const method = data.method || 'electricity_model_pkl';
    const modelInfo = data.model_info || {};
    const degradedMode = Boolean(data.degraded_mode);
    const degradedReasons = Array.isArray(data.degraded_reasons) ? data.degraded_reasons : [];

    const modelType = (modelInfo.model_type || '').toLowerCase();
    const isRandomForest = modelType === 'randomforest' || method.includes('rf');
    const isGradientBoosting = modelType === 'gradientboosting' || method.includes('gb');

    let methodLabel = 'Electricity Load Model';
    let methodBadgeClass = 'bg-warning text-dark';
    if (isRandomForest) {
        methodLabel = 'Current RandomForest Model';
        methodBadgeClass = 'badge-experimental';
    } else if (isGradientBoosting) {
        methodLabel = 'Legacy GradientBoosting (Backup)';
    }
    const confidenceBadge = conf
        ? `<span class="badge bg-${(conf || '').toLowerCase() === 'high' ? 'success' : (conf || '').toLowerCase() === 'medium' ? 'warning' : 'secondary'}">${conf.toUpperCase()}</span>`
        : '';

    const hasNumericMetric = (value) => typeof value === 'number' && Number.isFinite(value);
    const hasPlaceholderZeroMetrics =
        hasNumericMetric(modelInfo.r2_score) && modelInfo.r2_score === 0 &&
        hasNumericMetric(modelInfo.mape_pct) && modelInfo.mape_pct === 0 &&
        hasNumericMetric(modelInfo.mae_mw) && modelInfo.mae_mw === 0;
    const metricsExplicitlyUnavailable = modelInfo.model_metrics_available === false || modelInfo.metrics_status === 'unavailable';
    const suppressMetrics = degradedMode || metricsExplicitlyUnavailable || hasPlaceholderZeroMetrics;

    const metrics = [];
    if (!suppressMetrics && modelInfo.r2_score != null) metrics.push(`R² ${(modelInfo.r2_score).toFixed ? modelInfo.r2_score.toFixed(3) : modelInfo.r2_score}`);
    if (!suppressMetrics && modelInfo.mape_pct != null) metrics.push(`MAPE ${modelInfo.mape_pct.toFixed ? modelInfo.mape_pct.toFixed(2) : modelInfo.mape_pct}%`);
    if (!suppressMetrics && modelInfo.mae_mw != null) metrics.push(`MAE ${modelInfo.mae_mw.toFixed ? modelInfo.mae_mw.toFixed(1) : modelInfo.mae_mw} MW`);
    const metricsText = metrics.join(' · ');

    let degradedNotice = '';
    if (degradedMode || suppressMetrics) {
        const reasonText = degradedReasons.length > 0
            ? degradedReasons.join(', ')
            : 'fallback_or_unavailable_model_metrics';
        degradedNotice = `
            <div class="alert alert-warning mt-2 mb-0 py-2">
                <i class="fas fa-exclamation-triangle me-2"></i>
                <strong>Degraded mode:</strong> Model quality metrics unavailable for this forecast (${reasonText}).
            </div>
        `;
    }

    const summaryText = data.prediction || '';

    el.innerHTML = `
        <div class="alert alert-warning">
            <div class="d-flex justify-content-between align-items-center">
                <div>
                    <i class="fas fa-bolt me-2"></i>
                    <strong>Electricity Forecast Generated</strong>
                </div>
                <div class="text-end">
                    <span class="badge ${methodBadgeClass}">${methodLabel}</span><br>
                    <span class="badge bg-secondary mt-1"><i class="fas fa-map-marker-alt me-1"></i>${location}</span>
                    ${days ? `<span class="badge bg-info mt-1"><i class="fas fa-calendar me-1"></i>${days} days</span>` : ''}
                    ${confidenceBadge}
                </div>
            </div>
            ${metricsText ? `<small class="text-muted d-block mt-2">Model metrics: ${metricsText}</small>` : ''}
            ${degradedNotice}
        </div>
        <div class="row text-center mb-3">
            <div class="col-md-4 mb-2">
                <div class="card border-0 shadow-sm h-100">
                    <div class="card-body py-3">
                        <div class="fw-bold text-muted mb-1">Average Load</div>
                        <div style="font-size:1.4rem;">${avg != null ? avg.toFixed ? avg.toFixed(1) : avg : '—'} MW</div>
                    </div>
                </div>
            </div>
            <div class="col-md-4 mb-2">
                <div class="card border-0 shadow-sm h-100">
                    <div class="card-body py-3">
                        <div class="fw-bold text-muted mb-1">Peak Load</div>
                        <div style="font-size:1.4rem;">${peak != null ? peak.toFixed ? peak.toFixed(1) : peak : '—'} MW</div>
                    </div>
                </div>
            </div>
            <div class="col-md-4 mb-2">
                <div class="card border-0 shadow-sm h-100">
                    <div class="card-body py-3">
                        <div class="fw-bold text-muted mb-1">Lowest Load</div>
                        <div style="font-size:1.4rem;">${low != null ? low.toFixed ? low.toFixed(1) : low : '—'} MW</div>
                    </div>
                </div>
            </div>
        </div>
        ${summaryText ? `<div class="alert alert-light border text-start"><i class="fas fa-align-left me-2 text-warning"></i>${summaryText}</div>` : ''}
        ${_buildHourlyChart(data.hourly_series, avg)}
    `;
}

function _buildHourlyChart(series, avg) {
    if (!Array.isArray(series) || series.length === 0) return '';

    const values = series.map(s => s.load_mw);
    const minVal = Math.min(...values);
    const maxVal = Math.max(...values);
    const range = maxVal - minVal || 1;
    const chartHeight = 180;

    const bars = series.map((s, i) => {
        const pct = ((s.load_mw - minVal) / range);
        const height = Math.max(4, Math.round(pct * chartHeight));
        const dt = new Date(s.datetime);
        const hourLabel = dt.getHours().toString().padStart(2, '0') + ':00';
        const dateLabel = (dt.getMonth() + 1) + '/' + dt.getDate();

        let color;
        if (avg && s.load_mw > avg * 1.02) color = '#dc3545';
        else if (avg && s.load_mw < avg * 0.98) color = '#28a745';
        else color = '#ffc107';

        const showDateSep = i > 0 && new Date(series[i - 1].datetime).getDate() !== dt.getDate();
        const dateSep = showDateSep
            ? `<div style="position:absolute;top:-18px;left:-2px;font-size:0.6rem;color:#6c757d;white-space:nowrap;">${dateLabel}</div>`
            : (i === 0 ? `<div style="position:absolute;top:-18px;left:0;font-size:0.6rem;color:#6c757d;white-space:nowrap;">${dateLabel}</div>` : '');

        const showHourLabel = series.length <= 24 ? true : (dt.getHours() % 6 === 0);

        return `<div style="position:relative;flex:1;display:flex;flex-direction:column;align-items:center;min-width:0;" title="${dateLabel} ${hourLabel} — ${s.load_mw.toFixed(1)} MW">
            ${dateSep}
            <div style="flex:1;display:flex;align-items:flex-end;width:100%;justify-content:center;">
                <div style="width:70%;max-width:14px;height:${height}px;background:${color};border-radius:2px 2px 0 0;transition:height 0.3s;"></div>
            </div>
            ${showHourLabel ? `<div style="font-size:0.55rem;color:#888;margin-top:2px;white-space:nowrap;">${hourLabel}</div>` : `<div style="height:0.55rem;margin-top:2px;"></div>`}
        </div>`;
    }).join('');

    return `
        <div class="mt-3">
            <h6 class="text-muted mb-2"><i class="fas fa-chart-bar me-2"></i>Hourly Load Profile (${series.length}h)</h6>
            <div style="display:flex;align-items:flex-end;height:${chartHeight + 30}px;padding-top:20px;gap:1px;overflow-x:auto;">
                ${bars}
            </div>
            <div class="d-flex justify-content-center gap-3 mt-2" style="font-size:0.75rem;">
                <span><span style="display:inline-block;width:10px;height:10px;background:#28a745;border-radius:2px;"></span> Below avg</span>
                <span><span style="display:inline-block;width:10px;height:10px;background:#ffc107;border-radius:2px;"></span> Near avg</span>
                <span><span style="display:inline-block;width:10px;height:10px;background:#dc3545;border-radius:2px;"></span> Above avg</span>
            </div>
        </div>
    `;
}

async function handleWeatherForecastSubmit(event) {
    event.preventDefault();

    const location = document.getElementById('weather_location').value || 'Tokyo, Japan';
    const days = parseInt(document.getElementById('weather_days').value || '3', 10);
    const method = document.querySelector('input[name="weather_method"]:checked')?.value || 'langgraph';

    const payload = {
        location,
        days,
        prediction_days: days,
        timeframe: days,
    };

    let endpoint = '/api/forecast/predict-langgraph';
    if (method === 'hybrid') {
        // Hybrid currently has no /api/forecast/* alias; keep weather path.
        endpoint = '/api/weather/predict-hybrid';
    } else if (method === 'ensemble') {
        endpoint = '/api/forecast/predict-ensemble';
    }

    setLoading('weatherLoading', 'weatherSubmitBtn', true);

    try {
        const data = await callForecastApi(endpoint, payload);
        renderWeatherForecast('weatherResults', data, method);
    } catch (err) {
        console.error('Weather forecast error:', err);
        renderPlaceholderError('weatherResults', 'Weather forecast failed: ' + err.message);
    } finally {
        setLoading('weatherLoading', 'weatherSubmitBtn', false);
    }
}

async function handleElectricityForecastSubmit(event) {
    event.preventDefault();

    const region = document.getElementById('electricity_region').value || 'Tokyo';
    const horizonHours = parseInt(document.getElementById('electricity_horizon').value || '24', 10);
    const safeHorizon = Number.isFinite(horizonHours) ? horizonHours : 24;

    const payload = {
        // Backend accepts both `location` (preferred) and `region` for
        // convenience. RF endpoint also maps horizon_hours -> days.
        location: region,
        region,
        horizon_hours: safeHorizon,
    };

    const endpoint = '/api/forecast/electricity';

    setLoading('electricityLoading', 'electricitySubmitBtn', true);

    try {
        const data = await callForecastApi(endpoint, payload);
        renderElectricityForecast('electricityResults', data);
        await refreshForecastHealth(region);
    } catch (err) {
        console.error('Electricity forecast error:', err);
        renderPlaceholderError('electricityResults', 'Electricity forecast failed: ' + err.message);
    } finally {
        setLoading('electricityLoading', 'electricitySubmitBtn', false);
    }
}

// Attach listeners when the unified forecasts page is loaded

document.addEventListener('DOMContentLoaded', () => {
    const weatherForm = document.getElementById('weatherForecastForm');
    if (weatherForm) {
        weatherForm.addEventListener('submit', handleWeatherForecastSubmit);
    }

    const electricityForm = document.getElementById('electricityForecastForm');
    if (electricityForm) {
        electricityForm.addEventListener('submit', handleElectricityForecastSubmit);
    }

    const regionInput = document.getElementById('electricity_region');
    if (regionInput) {
        refreshForecastHealth(regionInput.value || 'Tokyo');
        regionInput.addEventListener('change', () => {
            refreshForecastHealth(regionInput.value || 'Tokyo');
        });
    }

    const refreshHealthBtn = document.getElementById('refreshForecastHealthBtn');
    if (refreshHealthBtn) {
        refreshHealthBtn.addEventListener('click', () => {
            const region = (document.getElementById('electricity_region') || {}).value || 'Tokyo';
            refreshForecastHealth(region);
        });
    }
});
