// Shared JS for electricity forecasts dashboard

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
    const dataQualityNotes = Array.isArray(data.data_quality_notes) ? data.data_quality_notes : [];

    const isOrchestrated = method.includes('orchestrated') || !!data.orchestration_trace;

    const methodLabel = 'LangGraph Orchestrated Pipeline';
    const methodBadgeClass = 'bg-purple';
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
    if (!suppressMetrics && modelInfo.r2_score != null) metrics.push(`R\u00B2 ${(modelInfo.r2_score).toFixed ? modelInfo.r2_score.toFixed(3) : modelInfo.r2_score}`);
    if (!suppressMetrics && modelInfo.mape_pct != null) metrics.push(`MAPE ${modelInfo.mape_pct.toFixed ? modelInfo.mape_pct.toFixed(2) : modelInfo.mape_pct}%`);
    if (!suppressMetrics && modelInfo.mae_mw != null) metrics.push(`MAE ${modelInfo.mae_mw.toFixed ? modelInfo.mae_mw.toFixed(1) : modelInfo.mae_mw} MW`);
    const metricsText = metrics.join(' \u00B7 ');

    let degradedNotice = '';
    if (degradedMode) {
        const reasonText = degradedReasons.length > 0
            ? degradedReasons.join(', ')
            : 'fallback_or_unavailable_model_metrics';
        degradedNotice = `
            <div class="alert alert-warning mt-2 mb-0 py-2">
                <i class="fas fa-exclamation-triangle me-2"></i>
                <strong>Degraded mode:</strong> Model quality metrics unavailable for this forecast (${reasonText}).
            </div>
        `;
    } else if (dataQualityNotes.length > 0) {
        degradedNotice = `
            <div class="alert alert-info mt-2 mb-0 py-2">
                <i class="fas fa-info-circle me-2"></i>
                <small>Using self-bootstrapped load history for this forward forecast.</small>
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
        ${_buildOrchestrationTraceHtml(data.orchestration_trace)}
        ${_buildHourlyChartHtml(data.hourly_series)}
    `;

    // Initialize Chart.js after DOM insertion
    _initHourlyLoadChart('hourlyLoadChart', data.hourly_series, avg);
}

// ---------- LangGraph orchestration trace ----------

const _NODE_DISPLAY = {
    resolve_weather:      { label: 'Weather Resolution', icon: 'fa-database',   color: '#0984e3' },
    route_model_path:     { label: 'Model Routing',      icon: 'fa-chart-line', color: '#6c5ce7' },
    run_predictions:      { label: 'Prediction Engine',  icon: 'fa-cloud-sun',  color: '#00b894' },
    aggregate_results:    { label: 'Aggregation',        icon: 'fa-layer-group',color: '#fdcb6e' },
    extract_metrics:      { label: 'Metrics Extraction', icon: 'fa-shield-alt', color: '#e17055' },
    classify_degradation: { label: 'Quality Control',    icon: 'fa-check-circle',color: '#00cec9' },
    build_response:       { label: 'Response Assembly',  icon: 'fa-flag-checkered', color: '#636e72' },
};

function _buildOrchestrationTraceHtml(trace) {
    if (!trace || !Array.isArray(trace.node_traces) || trace.node_traces.length === 0) return '';

    const totalMs = trace.node_traces.reduce((sum, n) => sum + (n.duration_ms || 0), 0);
    const routeLabel = trace.route_decision === 'full_model' ? 'Full Model' : 'Degraded Path';
    const jmaLabel = (trace.jma_source || 'defaults').replace(/_/g, ' ');

    const nodeRows = trace.node_traces.map(n => {
        const display = _NODE_DISPLAY[n.node] || { label: n.node, icon: 'fa-cog', color: '#636e72' };
        const statusIcon = n.success ? '<i class="fas fa-check-circle text-success"></i>' : '<i class="fas fa-times-circle text-danger"></i>';
        const durationStr = (n.duration_ms || 0) < 1 ? '<1ms' : `${n.duration_ms.toFixed(1)}ms`;
        const barWidth = totalMs > 0 ? Math.max(2, (n.duration_ms / totalMs) * 100) : 0;
        return `
            <div class="d-flex align-items-center mb-1" style="font-size:0.82rem;">
                <div style="width:22px;text-align:center;">
                    <i class="fas ${display.icon}" style="color:${display.color};"></i>
                </div>
                <div style="width:140px;" class="ms-2 text-truncate">${display.label}</div>
                <div class="flex-grow-1 mx-2">
                    <div style="background:#e9ecef;border-radius:3px;height:6px;overflow:hidden;">
                        <div style="width:${barWidth}%;background:${display.color};height:100%;border-radius:3px;"></div>
                    </div>
                </div>
                <div style="width:55px;text-align:right;" class="text-muted">${durationStr}</div>
                <div style="width:22px;text-align:center;" class="ms-1">${statusIcon}</div>
            </div>`;
    }).join('');

    return `
        <div class="card border-0 shadow-sm mb-3">
            <div class="card-body py-3">
                <div class="d-flex justify-content-between align-items-center mb-2">
                    <h6 class="mb-0"><i class="fas fa-project-diagram me-2" style="color:#6c5ce7;"></i>LangGraph Pipeline</h6>
                    <div>
                        <span class="badge bg-secondary">${routeLabel}</span>
                        <span class="badge bg-info ms-1">JMA: ${jmaLabel}</span>
                        <span class="badge bg-dark ms-1">${totalMs.toFixed(0)}ms total</span>
                    </div>
                </div>
                ${nodeRows}
                ${trace.trace_id ? `<div class="text-muted mt-1" style="font-size:0.72rem;">trace: ${trace.trace_id}</div>` : ''}
            </div>
        </div>`;
}

// ---------- Chart.js hourly load chart ----------

let _hourlyChartInstance = null;

function _buildHourlyChartHtml(series) {
    if (!Array.isArray(series) || series.length === 0) return '';
    return `
        <div class="mt-3">
            <h6 class="text-muted mb-2"><i class="fas fa-chart-line me-2"></i>Hourly Load Profile (${series.length}h)</h6>
            <div style="position:relative; height:220px;">
                <canvas id="hourlyLoadChart"></canvas>
            </div>
        </div>
    `;
}

function _initHourlyLoadChart(canvasId, series, avg) {
    if (!Array.isArray(series) || series.length === 0) return;
    if (typeof Chart === 'undefined') return;

    const canvas = document.getElementById(canvasId);
    if (!canvas) return;

    // Destroy previous chart to avoid canvas reuse issues
    if (_hourlyChartInstance) {
        _hourlyChartInstance.destroy();
        _hourlyChartInstance = null;
    }

    const labels = series.map(s => {
        const dt = new Date(s.datetime);
        const dayNames = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
        return dayNames[dt.getDay()] + ' ' + dt.getHours().toString().padStart(2, '0') + ':00';
    });
    const values = series.map(s => s.load_mw);

    const ctx = canvas.getContext('2d');
    const gradient = ctx.createLinearGradient(0, 0, 0, 220);
    gradient.addColorStop(0, 'rgba(255, 193, 7, 0.35)');
    gradient.addColorStop(1, 'rgba(255, 193, 7, 0.02)');

    const datasets = [{
        label: 'Load (MW)',
        data: values,
        borderColor: '#ffc107',
        backgroundColor: gradient,
        borderWidth: 2,
        fill: true,
        tension: 0.3,
        pointRadius: series.length <= 24 ? 3 : 1,
        pointHoverRadius: 5,
        pointBackgroundColor: '#ffc107',
    }];

    // Avg reference line
    if (avg != null && Number.isFinite(avg)) {
        datasets.push({
            label: 'Average (' + avg.toFixed(0) + ' MW)',
            data: new Array(values.length).fill(avg),
            borderColor: 'rgba(108, 117, 125, 0.5)',
            borderWidth: 1,
            borderDash: [6, 4],
            pointRadius: 0,
            fill: false,
        });
    }

    // Thin tick labels for 48h/72h charts
    const skipFactor = series.length <= 24 ? 1 : series.length <= 48 ? 2 : 3;

    _hourlyChartInstance = new Chart(ctx, {
        type: 'line',
        data: { labels, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: { display: true, position: 'top', labels: { boxWidth: 14, font: { size: 11 } } },
                tooltip: {
                    callbacks: {
                        title: (items) => items[0]?.label || '',
                        label: (item) => item.dataset.label + ': ' + item.parsed.y.toFixed(1) + ' MW',
                    },
                },
            },
            scales: {
                x: {
                    ticks: {
                        maxRotation: 45,
                        font: { size: 10 },
                        callback: function(val, idx) { return idx % skipFactor === 0 ? this.getLabelForValue(val) : ''; },
                    },
                    grid: { display: false },
                },
                y: {
                    title: { display: true, text: 'MW', font: { size: 11 } },
                    ticks: { font: { size: 10 } },
                    grid: { color: 'rgba(0,0,0,0.06)' },
                },
            },
        },
    });
}

async function handleElectricityForecastSubmit(event) {
    event.preventDefault();

    const region = document.getElementById('electricity_region').value || 'Tokyo';
    const horizonHours = parseInt(document.getElementById('electricity_horizon').value || '24', 10);
    const safeHorizon = Number.isFinite(horizonHours) ? horizonHours : 24;

    const payload = {
        location: region,
        region,
        horizon_hours: safeHorizon,
    };

    const endpoint = '/api/forecast/electricity-orchestrated';

    setLoading('electricityLoading', 'electricitySubmitBtn', true);

    try {
        const data = await callForecastApi(endpoint, payload);
        renderElectricityForecast('electricityResults', data);
    } catch (err) {
        console.error('Electricity forecast error:', err);
        renderPlaceholderError('electricityResults', 'Electricity forecast failed: ' + err.message);
    } finally {
        setLoading('electricityLoading', 'electricitySubmitBtn', false);
    }
}

// ---------- Horizon comparison view ----------

let _comparisonChartInstance = null;

async function handleCompareHorizons() {
    const region = (document.getElementById('electricity_region') || {}).value || 'Tokyo';
    const card = document.getElementById('comparisonResultsCard');
    const host = document.getElementById('comparisonResults');
    const btn = document.getElementById('compareHorizonsBtn');
    if (!card || !host) return;

    card.classList.remove('d-none');
    host.innerHTML = `
        <div class="text-center py-3">
            <div class="spinner-border text-warning mb-2" role="status"><span class="visually-hidden">Loading...</span></div>
            <p class="mb-0 text-muted">Running 24h, 48h, and 72h forecasts in parallel...</p>
        </div>
    `;
    if (btn) btn.disabled = true;

    try {
        const endpoint = '/api/forecast/electricity';
        const [r24, r48, r72] = await Promise.all([
            callForecastApi(endpoint, { location: region, region, horizon_hours: 24 }),
            callForecastApi(endpoint, { location: region, region, horizon_hours: 48 }),
            callForecastApi(endpoint, { location: region, region, horizon_hours: 72 }),
        ]);
        renderComparisonView(host, r24, r48, r72, region);
    } catch (err) {
        host.innerHTML = `<div class="alert alert-danger"><i class="fas fa-exclamation-triangle me-1"></i>Comparison failed: ${err.message}</div>`;
    } finally {
        if (btn) btn.disabled = false;
    }
}

function renderComparisonView(host, r24, r48, r72, region) {
    const horizons = [
        { label: '24h', data: r24, color: '#0984e3', bgAlpha: '0.15' },
        { label: '48h', data: r48, color: '#f59f00', bgAlpha: '0.10' },
        { label: '72h', data: r72, color: '#e03131', bgAlpha: '0.08' },
    ];

    // Summary cards
    const summaryCards = horizons.map(h => {
        const d = h.data;
        const ok = d && d.success;
        const avg = ok ? (d.predicted_avg_mw ?? 0).toFixed(1) : '--';
        const peak = ok ? (d.predicted_peak_mw ?? 0).toFixed(1) : '--';
        const low = ok ? (d.predicted_low_mw ?? 0).toFixed(1) : '--';
        const degraded = d?.degraded_mode ? '<span class="badge bg-warning text-dark ms-1" style="font-size:0.6rem">degraded</span>' : '';

        return `
            <div class="col-md-4 mb-2">
                <div class="card border-0 shadow-sm h-100" style="border-left: 3px solid ${h.color} !important;">
                    <div class="card-body py-2 px-3">
                        <div class="fw-bold mb-1" style="color:${h.color}">${h.label} Forecast ${degraded}</div>
                        <div class="d-flex justify-content-between" style="font-size:0.85rem">
                            <div><span class="text-muted">Avg:</span> ${avg} MW</div>
                            <div><span class="text-muted">Peak:</span> ${peak} MW</div>
                            <div><span class="text-muted">Low:</span> ${low} MW</div>
                        </div>
                    </div>
                </div>
            </div>
        `;
    }).join('');

    host.innerHTML = `
        <div class="row">${summaryCards}</div>
        <div class="mt-3">
            <h6 class="text-muted mb-2"><i class="fas fa-chart-line me-2"></i>Overlaid Load Profiles — ${region}</h6>
            <div style="position:relative; height:260px;">
                <canvas id="comparisonChart"></canvas>
            </div>
        </div>
    `;

    // Build overlaid Chart.js chart
    _initComparisonChart(horizons);
}

function _initComparisonChart(horizons) {
    if (typeof Chart === 'undefined') return;
    const canvas = document.getElementById('comparisonChart');
    if (!canvas) return;

    if (_comparisonChartInstance) {
        _comparisonChartInstance.destroy();
        _comparisonChartInstance = null;
    }

    // Build longest label set (72h)
    const longest = horizons.reduce((a, b) => {
        const aLen = (a.data?.hourly_series || []).length;
        const bLen = (b.data?.hourly_series || []).length;
        return bLen > aLen ? b : a;
    });
    const longestSeries = longest.data?.hourly_series || [];
    const labels = longestSeries.map(s => {
        const dt = new Date(s.datetime);
        const dayNames = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
        return dayNames[dt.getDay()] + ' ' + dt.getHours().toString().padStart(2, '0') + ':00';
    });

    const ctx = canvas.getContext('2d');

    const datasets = horizons.map(h => {
        const series = h.data?.hourly_series || [];
        const values = series.map(s => s.load_mw);

        const gradient = ctx.createLinearGradient(0, 0, 0, 260);
        gradient.addColorStop(0, h.color + '25');
        gradient.addColorStop(1, h.color + '03');

        return {
            label: h.label + ' Load (MW)',
            data: values,
            borderColor: h.color,
            backgroundColor: gradient,
            borderWidth: 2,
            fill: true,
            tension: 0.3,
            pointRadius: series.length <= 24 ? 2 : 0,
            pointHoverRadius: 4,
        };
    });

    const skipFactor = longestSeries.length <= 24 ? 1 : longestSeries.length <= 48 ? 2 : 3;

    _comparisonChartInstance = new Chart(ctx, {
        type: 'line',
        data: { labels, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: { display: true, position: 'top', labels: { boxWidth: 14, font: { size: 11 } } },
                tooltip: {
                    callbacks: {
                        label: (item) => item.dataset.label + ': ' + (item.parsed.y != null ? item.parsed.y.toFixed(1) : '--') + ' MW',
                    },
                },
            },
            scales: {
                x: {
                    ticks: {
                        maxRotation: 45,
                        font: { size: 9 },
                        callback: function(val, idx) { return idx % skipFactor === 0 ? this.getLabelForValue(val) : ''; },
                    },
                    grid: { display: false },
                },
                y: {
                    title: { display: true, text: 'MW', font: { size: 11 } },
                    ticks: { font: { size: 10 } },
                    grid: { color: 'rgba(0,0,0,0.06)' },
                },
            },
        },
    });
}

// Attach listeners when the unified forecasts page is loaded

document.addEventListener('DOMContentLoaded', () => {
    const electricityForm = document.getElementById('electricityForecastForm');
    if (electricityForm) {
        electricityForm.addEventListener('submit', handleElectricityForecastSubmit);
    }

    const compareBtn = document.getElementById('compareHorizonsBtn');
    if (compareBtn) {
        compareBtn.addEventListener('click', handleCompareHorizons);
    }
});
