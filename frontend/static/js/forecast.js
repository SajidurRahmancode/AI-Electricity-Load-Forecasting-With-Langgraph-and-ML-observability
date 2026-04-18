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

    const orderedSnaps = snapshots.slice().reverse();
    const missTrend = buildSparklineSvg(
        orderedSnaps.map(item => item.high_load_miss_rate_pct),
        '#f08c00',
    );
    const mapeTrend = buildSparklineSvg(
        orderedSnaps.map(item => item.mape_pct),
        '#0ca678',
    );
    const biasTrend = buildSparklineSvg(
        orderedSnaps.map(item => item.bias_pct),
        '#e03131',
    );
    const rmseTrend = buildSparklineSvg(
        orderedSnaps.map(item => item.rmse_mw),
        '#7048e8',
    );

    // 7-day trend time label from snapshot dates
    let trendLabel = '7-day trend';
    if (snapshots.length >= 2) {
        const newest = snapshots[0]?.captured_at;
        const oldest = snapshots[snapshots.length - 1]?.captured_at;
        if (newest && oldest) {
            const fmtDate = (iso) => {
                try { return new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }); }
                catch { return ''; }
            };
            const oldStr = fmtDate(oldest);
            const newStr = fmtDate(newest);
            if (oldStr && newStr) trendLabel = `${oldStr} — ${newStr}`;
        }
    }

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

        <div class="mt-2 mb-1">
            <div class="health-kpi-label text-muted" style="font-size:0.7rem">${trendLabel}</div>
        </div>
        <div class="health-sparkline-grid">
            <div>
                <div class="health-kpi-label" style="color:#f08c00">Miss Rate</div>
                ${missTrend}
            </div>
            <div>
                <div class="health-kpi-label" style="color:#0ca678">MAPE</div>
                ${mapeTrend}
            </div>
            <div>
                <div class="health-kpi-label" style="color:#e03131">Bias %</div>
                ${biasTrend}
            </div>
            <div>
                <div class="health-kpi-label" style="color:#7048e8">RMSE MW</div>
                ${rmseTrend}
            </div>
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
        updateHealthBadgeInline(payload);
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
    const dataQualityNotes = Array.isArray(data.data_quality_notes) ? data.data_quality_notes : [];

    const modelType = (modelInfo.model_type || '').toLowerCase();
    const isRandomForest = modelType === 'randomforest' || method.includes('rf');
    const isGradientBoosting = modelType === 'gradientboosting' || method.includes('gb');
    const isOrchestrated = method.includes('orchestrated') || !!data.orchestration_trace;

    let methodLabel = 'Electricity Load Model';
    let methodBadgeClass = 'bg-warning text-dark';
    if (isOrchestrated && isRandomForest) {
        methodLabel = 'LangGraph + RandomForest';
        methodBadgeClass = 'bg-purple';
    } else if (isOrchestrated) {
        methodLabel = 'LangGraph Orchestrated';
        methodBadgeClass = 'bg-purple';
    } else if (isRandomForest) {
        methodLabel = 'Direct RandomForest';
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

    const mode = document.querySelector('input[name="electricity_mode"]:checked')?.value || 'orchestrated';

    const payload = {
        location: region,
        region,
        horizon_hours: safeHorizon,
    };

    const endpoint = mode === 'orchestrated'
        ? '/api/forecast/electricity-orchestrated'
        : '/api/weather/predict-electricity';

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

// ---------- Health badge inline (next to Predict button) ----------

function updateHealthBadgeInline(payload) {
    const badge = document.getElementById('healthBadgeInline');
    if (!badge) return;

    const status = (payload?.status_flags || payload?.forecast_health?.status_flags || {});
    const overall = (status.overall_status || 'unknown').toLowerCase();

    const colorMap = { ok: '#20c997', warning: '#f59f00', critical: '#f03e3e', insufficient_data: '#adb5bd' };
    const color = colorMap[overall] || colorMap.insufficient_data;
    const labelMap = { ok: 'OK', warning: 'Warning', critical: 'Critical', insufficient_data: 'No data' };
    const label = labelMap[overall] || 'Unknown';

    badge.innerHTML = `<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${color};"></span>`;
    badge.title = `Forecast health: ${label}`;
    badge.style.display = 'inline';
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

    const compareBtn = document.getElementById('compareHorizonsBtn');
    if (compareBtn) {
        compareBtn.addEventListener('click', handleCompareHorizons);
    }
});
