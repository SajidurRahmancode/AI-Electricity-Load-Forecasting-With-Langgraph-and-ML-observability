let weatherSocket = null;
let socketConnected = false;
let activeLangGraphRequest = false;
let awaitingWorkflowBinding = false;
let currentWorkflowId = null;
let currentLoadingPercent = 0;

// CSRF Token
function getCSRFToken() {
    return document.querySelector('meta[name=csrf-token]') ?
           document.querySelector('meta[name=csrf-token]').getAttribute('content') : '';
}

function initializeWeatherSocket() {
    if (typeof io !== 'function') {
        console.warn('Socket.IO client unavailable; using HTTP-only loading state.');
        return;
    }

    weatherSocket = io();

    weatherSocket.on('connect', function() {
        socketConnected = true;
    });

    weatherSocket.on('disconnect', function() {
        socketConnected = false;
    });

    weatherSocket.on('workflow_status', function(data) {
        handleWorkflowStatusEvent(data);
    });

    weatherSocket.on('agent_status', function(data) {
        handleAgentStatusEvent(data);
    });

    weatherSocket.on('prediction_completed', function(data) {
        if (!activeLangGraphRequest) {
            return;
        }

        const workflowId = data && data.workflow_id ? data.workflow_id : null;
        if (currentWorkflowId && workflowId && workflowId !== currentWorkflowId) {
            return;
        }

        setMinimalLoadingState(100, 'Prediction completed. Preparing results...');
    });

    weatherSocket.on('prediction_error', function(data) {
        if (!activeLangGraphRequest) {
            return;
        }

        const workflowId = data && data.workflow_id ? data.workflow_id : null;
        if (currentWorkflowId && workflowId && workflowId !== currentWorkflowId) {
            return;
        }

        const errorMessage = (data && data.error) ? data.error : 'Prediction failed.';
        setMinimalLoadingState(currentLoadingPercent, errorMessage, true);
    });
}

function setMinimalLoadingState(percent, statusText, forcePercent = false) {
    const loadingPercent = document.getElementById('loadingPercentText');
    const loadingStatus = document.getElementById('loadingStatusText');

    let clamped = Number.isFinite(percent) ? Math.round(percent) : 0;
    clamped = Math.max(0, Math.min(100, clamped));

    if (!forcePercent) {
        currentLoadingPercent = Math.max(currentLoadingPercent, clamped);
    } else {
        currentLoadingPercent = clamped;
    }

    if (loadingPercent) {
        loadingPercent.textContent = `${currentLoadingPercent}%`;
    }
    if (loadingStatus && statusText) {
        loadingStatus.textContent = statusText;
    }
}

function resetLoadingState() {
    currentLoadingPercent = 0;
    setMinimalLoadingState(0, 'Preparing agents...', true);
}

function handleWorkflowStatusEvent(data) {
    if (!activeLangGraphRequest || !data) {
        return;
    }

    const workflowId = data.workflow_id || null;
    if (!currentWorkflowId && awaitingWorkflowBinding && workflowId) {
        currentWorkflowId = workflowId;
    }
    if (currentWorkflowId && workflowId && workflowId !== currentWorkflowId) {
        return;
    }

    const rawProgress = Number(data.progress);
    const progressPercent = Number.isFinite(rawProgress) ? (rawProgress <= 1 ? rawProgress * 100 : rawProgress) : currentLoadingPercent;
    const status = String(data.status || '').toLowerCase();

    let statusText = 'Agents are working...';
    if (status === 'pending') {
        statusText = 'Queued...';
    } else if (status === 'completed') {
        statusText = 'Finalizing response...';
    } else if (status === 'error' || status === 'failed') {
        statusText = 'Workflow failed.';
    }

    setMinimalLoadingState(progressPercent, statusText);

    if (status === 'completed') {
        setMinimalLoadingState(98, 'Finalizing response...');
    }
}

function handleAgentStatusEvent(data) {
    if (!activeLangGraphRequest || !data) {
        return;
    }

    const agentId = data.agent_id || '';
    const eventWorkflowId = agentId.includes('_') ? agentId.split('_')[0] : null;

    if (!currentWorkflowId && awaitingWorkflowBinding && eventWorkflowId) {
        currentWorkflowId = eventWorkflowId;
    }
    if (currentWorkflowId && eventWorkflowId && eventWorkflowId !== currentWorkflowId) {
        return;
    }

    const agentName = data.name || 'Agent';
    const message = String(data.message || 'Processing').split('.')[0].trim();
    setMinimalLoadingState(currentLoadingPercent, `${agentName}: ${message}`);
}

// Initialize page
document.addEventListener('DOMContentLoaded', function() {
    initializeWeatherSocket();
    checkLangGraphStatus();
});

// Check LangGraph system status
async function checkLangGraphStatus() {
    const statusDiv = document.getElementById('systemStatus');

    try {
        const response = await fetch('/api/weather/langgraph-status', {
            method: 'GET',
            headers: {
                'Content-Type': 'application/json',
            }
        });

        const data = await response.json();

        if (data.langgraph_available) {
            displaySystemStatus(data);
        } else {
            displaySystemUnavailable();
        }
    } catch (error) {
        console.error('Status check error:', error);
        displaySystemError();
    }
}

// Display system status
function displaySystemStatus(data) {
    const statusDiv = document.getElementById('systemStatus');
    const agentConfigs = data.agent_configs || {};

    let agentCards = '';
    const agents = [
        { key: 'data_collector', name: 'Data Collector', icon: 'fas fa-database', color: '#3498db' },
        { key: 'pattern_analyzer', name: 'Pattern Analyzer', icon: 'fas fa-chart-line', color: '#e74c3c' },
        { key: 'meteorologist', name: 'Meteorologist', icon: 'fas fa-cloud', color: '#9b59b6' },
        { key: 'confidence_assessor', name: 'Confidence Assessor', icon: 'fas fa-star', color: '#f39c12' },
        { key: 'quality_controller', name: 'Quality Controller', icon: 'fas fa-check-circle', color: '#27ae60' }
    ];

    agents.forEach(agent => {
        const config = agentConfigs[agent.key] || {};
        const threshold = config.confidence_threshold || 0.8;
        const description = config.description || 'AI Agent';

        agentCards += `
            <div class="agent-card">
                <div class="d-flex align-items-center mb-2">
                    <span class="agent-status active"></span>
                    <i class="${agent.icon} me-2" style="color: ${agent.color};"></i>
                    <strong>${agent.name}</strong>
                    <span class="badge bg-success ms-auto">Active</span>
                </div>
                <p class="small text-muted mb-2">${description}</p>
                <div class="d-flex justify-content-between align-items-center">
                    <small class="text-muted">Confidence Threshold:</small>
                    <span class="badge bg-light text-dark">${(threshold * 100)}%</span>
                </div>
                <div class="confidence-meter">
                    <div class="confidence-fill" style="width: ${(threshold * 100)}%"></div>
                </div>
            </div>
        `;
    });

    statusDiv.innerHTML = `
        <div class="alert alert-success">
            <div class="d-flex justify-content-between align-items-center">
                <div>
                    <i class="fas fa-check-circle me-2"></i>
                    <strong>LangGraph Multi-Agent System Online</strong>
                </div>
                <span class="badge bg-success">
                    <i class="fas fa-users me-1"></i>${data.agent_count || 5} Agents Active
                </span>
            </div>
        </div>

        <div class="agent-grid">
            ${agentCards}
        </div>

        <div class="mt-3">
            <h6 class="fw-bold text-info mb-2">
                <i class="fas fa-sitemap me-2"></i>Workflow Status
            </h6>
            <div class="row">
                <div class="col-md-4 text-center">
                    <i class="fas fa-project-diagram text-success" style="font-size: 1.5rem;"></i>
                    <div class="small mt-1">Prediction Graph</div>
                    <span class="badge bg-success">Ready</span>
                </div>
                <div class="col-md-4 text-center">
                    <i class="fas fa-route text-success" style="font-size: 1.5rem;"></i>
                    <div class="small mt-1">Service Selection</div>
                    <span class="badge bg-success">Ready</span>
                </div>
                <div class="col-md-4 text-center">
                    <i class="fas fa-shield-alt text-success" style="font-size: 1.5rem;"></i>
                    <div class="small mt-1">Quality Validation</div>
                    <span class="badge bg-success">Ready</span>
                </div>
            </div>
        </div>
    `;
}

// Display system unavailable
function displaySystemUnavailable() {
    const statusDiv = document.getElementById('systemStatus');
    statusDiv.innerHTML = `
        <div class="alert alert-warning">
            <i class="fas fa-exclamation-triangle me-2"></i>
            <strong>LangGraph System Unavailable</strong>
            <p class="mb-0 mt-2">The multi-agent system is not currently available. You can still use other prediction methods.</p>
        </div>
    `;
}

// Display system error
function displaySystemError() {
    const statusDiv = document.getElementById('systemStatus');
    statusDiv.innerHTML = `
        <div class="alert alert-danger">
            <i class="fas fa-times-circle me-2"></i>
            <strong>Status Check Failed</strong>
            <p class="mb-0 mt-2">Unable to check system status. Please try refreshing the page.</p>
        </div>
    `;
}

// Handle prediction form submission
document.getElementById('predictionForm').addEventListener('submit', function(e) {
    e.preventDefault();
    generatePrediction();
});

// Generate Weather Prediction
async function generatePrediction() {
    const form = document.getElementById('predictionForm');
    const formData = new FormData(form);
    const loading = document.getElementById('loadingSpinner');
    const results = document.getElementById('predictionResults');
    const predictionMethod = formData.get('predictionMethod');
    const isLangGraph = predictionMethod === 'langgraph';

    // Show loading state
    resetLoadingState();
    activeLangGraphRequest = isLangGraph;
    awaitingWorkflowBinding = isLangGraph && socketConnected;
    currentWorkflowId = null;
    setMinimalLoadingState(3, isLangGraph ? 'Preparing agents...' : 'Submitting request...');
    loading.style.display = 'block';
    results.innerHTML = '';

    try {
        // Determine endpoint and method description
        let endpoint, methodDescription;

        if (predictionMethod === 'langgraph') {
            endpoint = '/api/weather/predict-langgraph-websocket';
            methodDescription = 'LangGraph Multi-Agent System';

            if (!socketConnected) {
                setMinimalLoadingState(5, 'Running prediction...');
            }
        } else {
            if (currentLoadingPercent < 15) {
                setMinimalLoadingState(15, 'Processing request...');
            }
            // Map other methods to their endpoints
            switch(predictionMethod) {
                case 'langchain_rag':
                    endpoint = '/api/weather/predict-langchain-rag';
                    methodDescription = 'LangChain + RAG';
                    break;
                case 'rag_local':
                    endpoint = '/api/weather/predict-rag-local';
                    methodDescription = 'RAG + Local LLM';
                    break;
                case 'hybrid':
                default:
                    endpoint = '/api/weather/predict-hybrid';
                    methodDescription = 'Hybrid Smart Fallback';
            }
        }

        console.log(`Using ${methodDescription} prediction`);

        const response = await fetch(endpoint, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'X-CSRFToken': getCSRFToken()
            },
            body: JSON.stringify({
                location: formData.get('location'),
                timeframe: parseInt(formData.get('prediction_days'))
            })
        });

        const data = await response.json();
        if (isLangGraph && data.workflow_id) {
            currentWorkflowId = data.workflow_id;
        }

        // Hide loading
        setMinimalLoadingState(100, 'Prediction completed.', true);
        loading.style.display = 'none';

        if (data.success) {
            displayPredictionResults(data, predictionMethod);
        } else {
            displayError(data.error || 'Prediction failed', data.error_type);
        }
    } catch (error) {
        console.error('Prediction error:', error);
        setMinimalLoadingState(currentLoadingPercent, 'Prediction failed.', true);
        loading.style.display = 'none';
        displayError('Network error occurred');
    } finally {
        activeLangGraphRequest = false;
        awaitingWorkflowBinding = false;
        currentWorkflowId = null;
    }
}

// Display prediction results
function formatWeatherPrediction(data) {
    // ------------------------------------------------------------------
    // Priority 1: server already parsed the JSON -> use forecast_days array
    // ------------------------------------------------------------------
    let days = (data && Array.isArray(data.forecast_days) && data.forecast_days.length > 0)
        ? data.forecast_days : null;
    let analysis = (data && data.forecast_analysis) ? data.forecast_analysis : null;

    // ------------------------------------------------------------------
    // Priority 2: try to parse data.prediction string client-side
    // (backup for other prediction methods that don't go through the
    //  server-side parser)
    // ------------------------------------------------------------------
    if (!days) {
        const predictionStr = (data && data.prediction) ? data.prediction : (typeof data === 'string' ? data : '');
        let cleaned = predictionStr.trim();
        cleaned = cleaned.replace(/^```json\s*/i, '').replace(/^```\s*/i, '').replace(/```\s*$/i, '').trim();
        let forecast = null;
        try { forecast = JSON.parse(cleaned); } catch(e) {}
        if (forecast && Array.isArray(forecast.predictions) && forecast.predictions.length > 0) {
            days = forecast.predictions;
            analysis = forecast.analysis || null;
        }
        if (!days) {
            // Final fallback: raw preformatted text
            const raw = (data && data.prediction) ? data.prediction : (typeof data === 'string' ? data : '');
            return `<div class="card"><div class="card-body"><pre class="weather-forecast mb-0">${raw}</pre></div></div>`;
        }
    }

    // ------------------------------------------------------------------
    // Render structured day cards
    // ------------------------------------------------------------------
    const confidenceBadge = (c) => {
        const map = { high: 'success', medium: 'warning', low: 'danger' };
        return `<span class="badge bg-${map[(c||'').toLowerCase()] || 'secondary'}">${(c||'').toUpperCase()}</span>`;
    };
    const conditionIcon = (cond) => {
        const t = (cond || '').toLowerCase();
        if (t.includes('snow')) return '🌨️';
        if (t.includes('rain') || t.includes('shower')) return '🌧️';
        if (t.includes('thunder') || t.includes('storm')) return '⛈️';
        if (t.includes('fog') || t.includes('mist')) return '🌫️';
        if (t.includes('overcast')) return '☁️';
        if (t.includes('partly cloudy') || t.includes('partly')) return '⛅';
        if (t.includes('cloudy')) return '🌥️';
        if (t.includes('clear') || t.includes('sunny')) return '☀️';
        return '🌤️';
    };

    const dayCards = days.map(d => {
        const dateLabel = d.date
            ? new Date(d.date + 'T12:00:00').toLocaleDateString('en-US', {weekday:'short', month:'short', day:'numeric'})
            : `Day ${d.day}`;
        const precip = d.precipitation_chance != null ? d.precipitation_chance : 0;
        const precipBar = `<div class="progress" style="height:6px;" title="${precip}% precipitation">
            <div class="progress-bar bg-info" style="width:${precip}%"></div></div>`;
        return `
        <div class="card border-0 shadow-sm mb-3">
          <div class="card-body py-3">
            <div class="row align-items-center">
              <div class="col-2 text-center">
                <div style="font-size:2rem;">${conditionIcon(d.conditions)}</div>
                <small class="text-muted fw-bold">${dateLabel}</small>
              </div>
              <div class="col-5">
                <div class="fw-semibold mb-1">${d.conditions || ''}</div>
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

    const analysisBlock = analysis
        ? `<div class="alert alert-light border mt-3"><i class="fas fa-microscope me-2 text-info"></i><strong>Analysis:</strong> ${analysis}</div>`
        : '';

    return `<div>${dayCards}${analysisBlock}</div>`;
}

function displayPredictionResults(data, method) {
    const results = document.getElementById('predictionResults');

    // Determine method badge and description
    let methodBadge, methodDescription, badgeClass;

    if (method === 'langgraph') {
        methodBadge = '<span class="badge langgraph-badge"><i class="fas fa-network-wired me-1"></i>LangGraph Multi-Agent</span>';
        methodDescription = 'Generated by 5 specialized AI agents working in harmony';

        // Show agent insights if available
        let agentInsights = '';
        if (data.agent_insights && Array.isArray(data.agent_insights)) {
            agentInsights = `
                <div class="mt-4">
                    <h6 class="fw-bold text-info mb-3">
                        <i class="fas fa-users me-2"></i>Agent Insights
                    </h6>
                    <div class="agent-grid">
            `;

            data.agent_insights.forEach((insight, index) => {
                const agentNames = ['Data Collector', 'Pattern Analyzer', 'Meteorologist', 'Confidence Assessor', 'Quality Controller'];
                const agentIcons = ['fas fa-database', 'fas fa-chart-line', 'fas fa-cloud', 'fas fa-star', 'fas fa-check-circle'];
                const agentColors = ['#3498db', '#e74c3c', '#9b59b6', '#f39c12', '#27ae60'];

                agentInsights += `
                    <div class="agent-card">
                        <div class="d-flex align-items-center mb-2">
                            <i class="${agentIcons[index] || 'fas fa-robot'} me-2" style="color: ${agentColors[index] || '#6c5ce7'};"></i>
                            <strong>${agentNames[index] || `Agent ${index + 1}`}</strong>
                        </div>
                        <p class="small mb-0">${typeof insight === 'string' ? insight : JSON.stringify(insight)}</p>
                    </div>
                `;
            });

            agentInsights += `
                    </div>
                </div>
            `;
        }

        // Show confidence scores if available
        let confidenceDisplay = '';
        if (data.confidence_scores) {
            const overallConfidence = Object.values(data.confidence_scores).reduce((a, b) => a + b, 0) / Object.keys(data.confidence_scores).length;
            confidenceDisplay = `
                <div class="mt-3">
                    <h6 class="fw-bold text-success mb-2">
                        <i class="fas fa-chart-bar me-2"></i>Confidence Assessment
                    </h6>
                    <div class="d-flex justify-content-between align-items-center mb-2">
                        <span>Overall Confidence:</span>
                        <span class="fw-bold">${(overallConfidence * 100).toFixed(1)}%</span>
                    </div>
                    <div class="confidence-meter">
                        <div class="confidence-fill" style="width: ${(overallConfidence * 100)}%"></div>
                    </div>
                </div>
            `;
        }

        results.innerHTML = `
            <div class="alert alert-success">
                <div class="d-flex justify-content-between align-items-center">
                    <div>
                        <i class="fas fa-check-circle me-2"></i>
                        <strong>Multi-Agent Prediction Generated Successfully</strong>
                    </div>
                    <div class="text-end">
                        ${methodBadge}
                        <br>
                        <span class="badge bg-secondary mt-1"><i class="fas fa-map-marker-alt me-1"></i>${data.location}</span>
                        <span class="badge bg-info mt-1"><i class="fas fa-calendar me-1"></i>${data.timeframe || data.prediction_days} days</span>
                    </div>
                </div>
                <small class="text-muted d-block mt-2">${methodDescription}</small>
            </div>

            <div class="prediction-content">
                ${formatWeatherPrediction(data)}
            </div>

            ${confidenceDisplay}
            ${agentInsights}

            <div class="mt-4 alert alert-info">
                <i class="fas fa-info-circle me-2"></i>
                <strong>Multi-Agent Advantage:</strong> This prediction was generated using 5 specialized AI agents that collaborated to analyze data patterns, apply meteorological science, and ensure quality control for maximum accuracy.
            </div>

            <div class="mt-3">
                <div class="row text-center">
                    <div class="col-md-4">
                        <small class="text-muted">
                            <i class="fas fa-clock me-1"></i>
                            Generated: ${new Date(data.timestamp || Date.now()).toLocaleString()}
                        </small>
                    </div>
                    <div class="col-md-4">
                        <small class="text-muted">
                            <i class="fas fa-network-wired me-1"></i>
                            Agents: 5 Specialists
                        </small>
                    </div>
                    <div class="col-md-4">
                        <small class="text-muted">
                            <i class="fas fa-shield-alt me-1"></i>
                            Quality: Validated
                        </small>
                    </div>
                </div>
            </div>
        `;
    } else {
        // Handle other prediction methods
        switch(method) {
            case 'langchain_rag':
                methodBadge = '<span class="badge bg-purple"><i class="fas fa-star me-1"></i>LangChain + RAG</span>';
                methodDescription = 'Advanced orchestration with conversation memory + RAG';
                break;
            case 'rag_local':
                methodBadge = '<span class="badge bg-success"><i class="fas fa-brain me-1"></i>RAG + Local LLM</span>';
                methodDescription = 'Historical patterns + local AI processing';
                break;
            case 'hybrid':
            default:
                methodBadge = '<span class="badge bg-info"><i class="fas fa-magic me-1"></i>Hybrid Smart</span>';
                methodDescription = 'Intelligent method selection with fallback';
        }

        results.innerHTML = `
            <div class="alert alert-success">
                <div class="d-flex justify-content-between align-items-center">
                    <div>
                        <i class="fas fa-check-circle me-2"></i>
                        <strong>Prediction Generated Successfully</strong>
                    </div>
                    <div class="text-end">
                        ${methodBadge}
                        <br>
                        <span class="badge bg-secondary mt-1"><i class="fas fa-map-marker-alt me-1"></i>${data.location}</span>
                        <span class="badge bg-info mt-1"><i class="fas fa-calendar me-1"></i>${data.timeframe || data.prediction_days} days</span>
                    </div>
                </div>
                <small class="text-muted d-block mt-2">${methodDescription}</small>
            </div>

            <div class="prediction-content">
                ${formatWeatherPrediction(data)}
            </div>
        `;
    }

    // Update agent status list
    updateAgentStatusList();

    // Scroll to results
    results.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// Update agent status list
function updateAgentStatusList() {
    const agentStatusDiv = document.getElementById('agentStatusList');

    agentStatusDiv.innerHTML = `
        <div class="small">
            <div class="d-flex justify-content-between align-items-center mb-2">
                <span><i class="fas fa-database me-1 text-primary"></i>Data Collector</span>
                <span class="badge bg-success">Complete</span>
            </div>
            <div class="d-flex justify-content-between align-items-center mb-2">
                <span><i class="fas fa-chart-line me-1 text-warning"></i>Pattern Analyzer</span>
                <span class="badge bg-success">Complete</span>
            </div>
            <div class="d-flex justify-content-between align-items-center mb-2">
                <span><i class="fas fa-cloud me-1 text-info"></i>Meteorologist</span>
                <span class="badge bg-success">Complete</span>
            </div>
            <div class="d-flex justify-content-between align-items-center mb-2">
                <span><i class="fas fa-star me-1 text-warning"></i>Confidence Assessor</span>
                <span class="badge bg-success">Complete</span>
            </div>
            <div class="d-flex justify-content-between align-items-center">
                <span><i class="fas fa-check-circle me-1 text-success"></i>Quality Controller</span>
                <span class="badge bg-success">Complete</span>
            </div>
        </div>
    `;
}

// Display error message
function displayError(errorMessage, errorType = null) {
    const results = document.getElementById('predictionResults');

    results.innerHTML = `
        <div class="alert alert-danger">
            <i class="fas fa-exclamation-triangle me-2"></i>
            <strong>Prediction Error:</strong> ${errorMessage}
        </div>
        <div class="text-center py-3">
            <button class="btn btn-outline-primary" onclick="generatePrediction()">
                <i class="fas fa-redo me-2"></i>Try Again
            </button>
        </div>
    `;
}
