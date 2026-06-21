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

        // Update Weekday vs Weekend Chart
        if (data.weekday_vs_weekend) {
            updateLoadProfileChart(data.weekday_vs_weekend.weekday_avg_mw, data.weekday_vs_weekend.weekend_avg_mw);
        }
        
        // Update Advanced Statistical Charts
        if (data.duck_curve_24h) {
            updateDuckCurveChart(data.duck_curve_24h);
        }
        if (data.horizon_confidence) {
            updateConfidenceChart(data.horizon_confidence);
        }
    } catch (error) {
        console.error('Error fetching observability metrics:', error);
    }
}

// Global variable to store chart instance
let loadProfileChart = null;

function updateLoadProfileChart(weekdayLoad, weekendLoad) {
    const canvas = document.getElementById('weekdayWeekendChart');
    if (!canvas) return;
    
    const ctx = canvas.getContext('2d');
    
    // Check if data is essentially zero/empty
    if (weekdayLoad === 0 && weekendLoad === 0) {
        return;
    }
    
    if (loadProfileChart) {
        // Update existing chart smoothly
        loadProfileChart.data.datasets[0].data = [weekdayLoad, weekendLoad];
        loadProfileChart.update();
        return;
    }
    
    // Create new premium doughnut chart
    loadProfileChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Weekday', 'Weekend'],
            datasets: [{
                data: [weekdayLoad, weekendLoad],
                backgroundColor: [
                    '#00b894', // Vibrant Green for weekday (higher load)
                    '#636e72'  // Deep Gray for weekend
                ],
                borderWidth: 0,
                hoverOffset: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '75%', // Thin elegant ring
            layout: {
                padding: { bottom: 10 }
            },
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        usePointStyle: true,
                        pointStyle: 'circle',
                        padding: 20,
                        color: '#636e72',
                        font: { size: 13, weight: '500' }
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(45, 52, 54, 0.95)',
                    titleColor: '#b2bec3',
                    titleFont: { size: 12 },
                    bodyFont: { size: 15, weight: 'bold' },
                    padding: 12,
                    cornerRadius: 8,
                    displayColors: true,
                    callbacks: {
                        label: function(context) {
                            return ' ' + context.formattedValue + ' MW';
                        }
                    }
                }
            }
        }
    });
}

// Global variables for new charts
let duckCurveChartInstance = null;
let confidenceChartInstance = null;

function updateDuckCurveChart(duckCurveData) {
    const canvas = document.getElementById('duckCurveChart');
    if (!canvas) return;
    
    if (Object.keys(duckCurveData).length === 0) return;
    
    const labels = Object.keys(duckCurveData).sort();
    const dataPoints = labels.map(l => duckCurveData[l]);
    
    if (duckCurveChartInstance) {
        duckCurveChartInstance.data.labels = labels;
        duckCurveChartInstance.data.datasets[0].data = dataPoints;
        duckCurveChartInstance.update();
        return;
    }
    
    const ctx = canvas.getContext('2d');
    
    let gradient = ctx.createLinearGradient(0, 0, 0, 300);
    gradient.addColorStop(0, 'rgba(0, 206, 201, 0.6)'); // Teal
    gradient.addColorStop(1, 'rgba(0, 206, 201, 0.05)');
    
    duckCurveChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Avg Load (MW)',
                data: dataPoints,
                borderColor: '#00cec9',
                backgroundColor: gradient,
                borderWidth: 2,
                pointBackgroundColor: '#fff',
                pointBorderColor: '#00cec9',
                pointHoverBackgroundColor: '#00cec9',
                pointHoverBorderColor: '#fff',
                pointRadius: 3,
                pointHoverRadius: 5,
                fill: true,
                tension: 0.4 // Smooth curve
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    mode: 'index',
                    intersect: false,
                    backgroundColor: 'rgba(45, 52, 54, 0.95)',
                    titleColor: '#b2bec3',
                    bodyFont: { weight: 'bold' },
                    callbacks: {
                        label: function(context) { return ' ' + context.formattedValue + ' MW'; }
                    }
                }
            },
            scales: {
                x: {
                    grid: { display: false },
                    ticks: { maxTicksLimit: 12 }
                },
                y: {
                    beginAtZero: false,
                    grid: { color: 'rgba(200, 200, 200, 0.2)' }
                }
            }
        }
    });
}

function updateConfidenceChart(confidenceData) {
    const canvas = document.getElementById('confidenceHorizonChart');
    if (!canvas) return;
    
    if (Object.keys(confidenceData).length === 0) return;
    
    // Sort by hours
    const labels = Object.keys(confidenceData).sort((a, b) => parseInt(a) - parseInt(b));
    const dataPoints = labels.map(l => confidenceData[l]);
    
    if (confidenceChartInstance) {
        confidenceChartInstance.data.labels = labels;
        confidenceChartInstance.data.datasets[0].data = dataPoints;
        confidenceChartInstance.update();
        return;
    }
    
    const ctx = canvas.getContext('2d');
    
    confidenceChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Confidence (R² Equivalent)',
                data: dataPoints,
                borderColor: '#fdcb6e', // Yellow/Warning
                backgroundColor: 'rgba(253, 203, 110, 0.1)',
                borderWidth: 3,
                borderDash: [5, 5], // Dashed line for theoretical projection
                pointBackgroundColor: '#fdcb6e',
                pointRadius: 5,
                pointHoverRadius: 8,
                fill: true,
                tension: 0.1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: 'rgba(45, 52, 54, 0.95)',
                    titleColor: '#fdcb6e',
                    bodyFont: { size: 14, weight: 'bold' },
                    callbacks: {
                        label: function(context) { return ' R² Score: ' + context.formattedValue; }
                    }
                }
            },
            scales: {
                x: { grid: { display: false } },
                y: {
                    min: 0.5,
                    max: 1.0,
                    grid: { color: 'rgba(200, 200, 200, 0.2)' }
                }
            }
        }
    });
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

                // Sort features by importance in descending order
                const sortedFeatures = Object.entries(primary.top_features).sort((a, b) => b[1] - a[1]);

                // Group features by category
                const groupedFeatures = {
                    'Autoregressive Features (The Heavy Lifters)': [],
                    'Calendar & Temporal Features': [],
                    'Weather Features': [],
                    'Other Features': []
                };

                for (const [feature, importance] of sortedFeatures) {
                    const featureLower = feature.toLowerCase();
                    let category = 'Other Features';
                    
                    if (featureLower.includes('lag')) {
                        category = 'Autoregressive Features (The Heavy Lifters)';
                    } else if (featureLower.includes('forecast') || featureLower.includes('temperature') || featureLower.includes('humidity')) {
                        category = 'Weather Features';
                    } else {
                        category = 'Calendar & Temporal Features';
                    }
                    
                    groupedFeatures[category].push([feature, importance]);
                }

                // Render grouped features
                let isFirstCategory = true;
                for (const [category, featuresList] of Object.entries(groupedFeatures)) {
                    if (featuresList.length === 0) continue;

                    let icon = 'fa-layer-group';
                    if (category.includes('Autoregressive')) icon = 'fa-history';
                    if (category.includes('Calendar')) icon = 'fa-calendar-alt';
                    if (category.includes('Weather')) icon = 'fa-cloud-sun';

                    // Add Category Header
                    const headerDiv = document.createElement('div');
                    const marginTop = isFirstCategory ? 'mb-2' : 'mt-4 mb-2';
                    isFirstCategory = false;
                    
                    headerDiv.className = `${marginTop} fw-bold text-primary border-bottom pb-1 small text-uppercase`;
                    headerDiv.style.letterSpacing = '0.5px';
                    headerDiv.innerHTML = `<i class="fas ${icon} me-2"></i>${category}`;
                    topFeaturesContainer.appendChild(headerDiv);

                    for (const [feature, importance] of featuresList) {
                        const pct = maxVal > 0 ? (importance / maxVal) * 100 : 0;
                        const featureDiv = document.createElement('div');
                        featureDiv.className = 'feature-item mb-2';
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
