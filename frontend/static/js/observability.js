// Minimal vanilla JavaScript for ML Observability & Model Health monitoring

document.addEventListener('DOMContentLoaded', () => {
    fetchObservabilityMetrics();
    fetchModelStatus();

    // Auto-refresh observability metrics every 15 seconds
    setInterval(fetchObservabilityMetrics, 15000);
});

async function fetchObservabilityMetrics() {
    try {
        const response = await fetch('/api/observability/metrics');
        if (!response.ok) throw new Error('Network response was not ok');
        const data = await response.json();

        // System Health
        if (data.summary) {
            document.getElementById('totPred').textContent = data.summary.total_predictions ?? 0;
            document.getElementById('succRate').textContent = `${data.summary.success_rate_pct ?? 100}%`;
            document.getElementById('actTraces').textContent = data.summary.active_traces ?? 0;
        }

        // Latency
        if (data.latency) {
            document.getElementById('latAvg').textContent = data.latency.avg_ms ?? '--';
            document.getElementById('latP50').textContent = data.latency.p50_ms ?? '--';
            document.getElementById('latP95').textContent = data.latency.p95_ms ?? '--';
            document.getElementById('latP99').textContent = data.latency.p99_ms ?? '--';
        }

        // Quality
        if (data.quality) {
            document.getElementById('avgConf').textContent = data.quality.avg_confidence ?? '--';
            document.getElementById('highConfRate').textContent = `${data.quality.high_conf_rate_pct ?? 0}%`;
        }

        // Methods
        const methodsContainer = document.getElementById('methodsContainer');
        if (data.methods && Object.keys(data.methods).length > 0) {
            methodsContainer.innerHTML = '';
            for (const [method, count] of Object.entries(data.methods)) {
                const methodDiv = document.createElement('div');
                methodDiv.className = 'd-flex justify-content-between align-items-center border-bottom pb-1 small';
                methodDiv.innerHTML = `
                    <span class="text-secondary font-monospace">${method}</span>
                    <span class="badge bg-secondary rounded-pill">${count}</span>
                `;
                methodsContainer.appendChild(methodDiv);
            }
        } else {
            methodsContainer.innerHTML = '<div class="text-muted small">No predictions recorded yet.</div>';
        }
    } catch (error) {
        console.error('Error fetching observability metrics:', error);
    }
}

async function fetchModelStatus() {
    try {
        const response = await fetch('/api/electricity/model-status');
        if (!response.ok) throw new Error('Network response was not ok');
        const data = await response.json();

        if (data.success && data.primary && data.primary.available) {
            const primary = data.primary;
            document.getElementById('modelTypeBadge').textContent = `${primary.model_type || 'GradientBoosting'} (v${primary.version || '1.0'})`;
            document.getElementById('pklPath').textContent = primary.pkl_path || '--';
            document.getElementById('trainedAt').textContent = primary.trained_at || '--';

            // Evaluation Metrics
            const evalMetricsContainer = document.getElementById('evalMetricsContainer');
            if (primary.test_metrics && Object.keys(primary.test_metrics).length > 0) {
                evalMetricsContainer.innerHTML = '';
                for (const [key, val] of Object.entries(primary.test_metrics)) {
                    const metricDiv = document.createElement('div');
                    metricDiv.className = 'd-flex justify-content-between align-items-center border-bottom pb-1 small';
                    let displayVal = typeof val === 'number' && !Number.isInteger(val) ? val.toFixed(3) : val;
                    if (key.includes('%')) displayVal += '%';
                    metricDiv.innerHTML = `
                        <span class="text-muted">${key}</span>
                        <span class="fw-bold text-dark">${displayVal}</span>
                    `;
                    evalMetricsContainer.appendChild(metricDiv);
                }
            } else {
                evalMetricsContainer.innerHTML = '<span class="text-muted small">No test metrics available.</span>';
            }

            // Top Features
            const topFeaturesContainer = document.getElementById('topFeaturesContainer');
            if (primary.top_features && Object.keys(primary.top_features).length > 0) {
                topFeaturesContainer.innerHTML = '';
                // Find max value for relative bar width scaling
                const maxVal = Math.max(...Object.values(primary.top_features));

                for (const [feature, importance] of Object.entries(primary.top_features)) {
                    const pct = maxVal > 0 ? (importance / maxVal) * 100 : 0;
                    const featureDiv = document.createElement('div');
                    featureDiv.className = 'feature-item';
                    featureDiv.innerHTML = `
                        <div class="d-flex justify-content-between align-items-center mb-1 small">
                            <span class="fw-bold text-secondary font-monospace">${feature}</span>
                            <span class="text-muted">${importance.toFixed(4)}</span>
                        </div>
                        <div class="feature-bar-container">
                            <div class="feature-bar" style="width: ${pct}%"></div>
                        </div>
                    `;
                    topFeaturesContainer.appendChild(featureDiv);
                }
            } else {
                topFeaturesContainer.innerHTML = '<div class="text-muted small">No feature importances available.</div>';
            }
        } else {
            document.getElementById('modelTypeBadge').textContent = 'Unavailable';
            document.getElementById('modelTypeBadge').className = 'badge bg-danger fs-6';
        }
    } catch (error) {
        console.error('Error fetching model status:', error);
        document.getElementById('modelTypeBadge').textContent = 'Error Loading Model Status';
        document.getElementById('modelTypeBadge').className = 'badge bg-danger fs-6';
    }
}
