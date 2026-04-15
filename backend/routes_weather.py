"""Core and advanced weather route registrations."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Callable

from flask import jsonify, request, session

from backend.auth_guard import require_auth, get_session_user_id
from backend.extensions import csrf

logger = logging.getLogger(__name__)


def _get_production_guards():
    """Return (guards_active, rate_limiter, security_guard, WeatherPredictionRequest, ValidationError, pydantic_available)."""
    try:
        from backend.rate_limiter import rate_limiter
        from backend.prompt_security import security_guard
        try:
            from backend.validators import WeatherPredictionRequest, ValidationError, PYDANTIC_AVAILABLE
        except Exception:
            WeatherPredictionRequest = None
            ValidationError = Exception
            PYDANTIC_AVAILABLE = False
        return True, rate_limiter, security_guard, WeatherPredictionRequest, ValidationError, PYDANTIC_AVAILABLE
    except Exception:
        return False, None, None, None, Exception, False


def register_weather_routes(
    api,
    *,
    get_weather_service: Callable[[], Any],
    get_websocket_service: Callable[[], Any],
    persist_forecast_ledger_entry: Callable[..., dict[str, Any] | None],
):
    """Register advanced weather prediction and alias routes."""

    @api.route('/weather/test', methods=['GET', 'POST'])
    def test_weather_api():
        """Test endpoint to verify API connectivity."""
        try:
            logger.info('🧪 Weather API test endpoint called')

            if 'user_id' not in session:
                logger.warning('❌ Unauthorized test request')
                return jsonify({'error': 'Authentication required', 'endpoint': 'test'}), 401

            ws = get_weather_service()
            service_status = 'available' if ws is not None else 'unavailable'

            method = request.method
            data = None

            if method == 'POST':
                if request.is_json:
                    data = request.get_json()
                    logger.info('📊 Received JSON: %s', data)
                else:
                    data = request.form.to_dict()
                    logger.info('📊 Received form: %s', data)
            else:
                data = request.args.to_dict()
                logger.info('📊 Received query: %s', data)

            logger.info('✅ Weather API test completed successfully')

            return jsonify({
                'status': 'success',
                'message': 'Weather API endpoint is working',
                'method': method,
                'data_received': data,
                'weather_service': service_status,
                'timestamp': datetime.now().isoformat(),
            }), 200

        except Exception as e:
            logger.error('❌ Weather API test failed: %s', str(e))
            return jsonify({
                'status': 'error',
                'message': f'API test failed: {str(e)}',
                'endpoint': 'test',
            }), 500

    @api.route('/weather/predict', methods=['GET', 'POST'])
    @csrf.exempt
    @require_auth
    def predict_weather():
        """Weather prediction endpoint using LangChain and Gemini AI."""
        try:
            logger.info('🔮 Weather prediction request received')

            ws = get_weather_service()
            if ws is None:
                logger.error('❌ Weather service not available')
                return jsonify({
                    'error': 'Weather service not available',
                    'message': 'Please check Gemini API key configuration',
                }), 500

            if request.method == 'POST':
                if request.is_json:
                    data = request.get_json() or {}
                    logger.info('📊 Received JSON data: %s', data)
                else:
                    data = request.form.to_dict()
                    logger.info('📊 Received form data: %s', data)
            else:
                data = request.args.to_dict()
                logger.info('📊 Received query params: %s', data)

            location = data.get('location', 'Tokyo')
            prediction_days = int(data.get('prediction_days', 3))

            logger.info('🌍 Predicting weather for %s, %s days', location, prediction_days)

            if prediction_days < 1 or prediction_days > 10:
                logger.warning('❌ Invalid prediction days: %s', prediction_days)
                return jsonify({
                    'error': 'Invalid prediction days',
                    'message': 'Prediction days must be between 1 and 10',
                }), 400

            logger.info('🤖 Calling weather service for prediction...')
            result = ws.predict_weather(location, prediction_days)

            logger.info('📈 Prediction result status: %s', result.get('success', False))

            if result.get('success'):
                logger.info('✅ Weather prediction completed successfully')
                return jsonify(result), 200

            logger.error('❌ Weather prediction failed: %s', result.get('error', 'Unknown error'))
            return jsonify(result), 500

        except ValueError as e:
            logger.error('❌ ValueError in predict_weather: %s', e)
            return jsonify({'error': 'Invalid input data', 'message': str(e), 'success': False}), 400
        except Exception as e:
            logger.error('❌ Exception in predict_weather: %s', e)
            return jsonify({'error': 'Prediction failed', 'message': str(e), 'success': False}), 500

    @api.route('/weather/data-summary', methods=['GET'])
    def get_weather_data_summary():
        """Get summary of the weather dataset."""
        if 'user_id' not in session:
            return jsonify({'error': 'Authentication required'}), 401

        ws = get_weather_service()
        if ws is None:
            return jsonify({'error': 'Weather service not available'}), 500

        try:
            logger.debug('Getting weather data summary...')
            summary = ws.get_data_summary()
            logger.debug('Summary result: %s', summary)

            if summary:
                return jsonify(summary)
            logger.warning('get_data_summary returned empty/None')
            return jsonify({'error': 'Unable to load data summary'}), 500
        except Exception as e:
            logger.error('Exception in get_weather_data_summary: %s', e, exc_info=True)
            return jsonify({'error': 'Failed to get data summary', 'message': str(e)}), 500

    @api.route('/weather/recent-data', methods=['GET'])
    def get_recent_weather_data():
        """Get recent weather data for visualization."""
        if 'user_id' not in session:
            return jsonify({'error': 'Authentication required'}), 401

        ws = get_weather_service()
        if ws is None:
            return jsonify({'error': 'Weather service not available'}), 500

        try:
            days = int(request.args.get('days', 7))
            logger.debug('get_recent_weather_data: days=%d', days)
            recent_data = ws.get_recent_weather_data(days)

            if recent_data is not None:
                result = {
                    'data': recent_data.to_dict('records'),
                    'dates': [str(date) for date in recent_data.index],
                    'days_requested': days,
                }
                return jsonify(result)
            logger.warning('get_recent_weather_data returned None')
            return jsonify({'error': 'Unable to load recent data'}), 500
        except Exception as e:
            logger.error('Failed to get recent data: %s', e, exc_info=True)
            return jsonify({'error': 'Failed to get recent data', 'message': str(e)}), 500

    @api.route('/weather/predict-local', methods=['POST'])
    @csrf.exempt
    @require_auth
    def predict_weather_local():
        """Local LLM weather prediction endpoint."""
        try:
            logger.info('🏠 Local LLM weather prediction request received')

            data = request.get_json()
            if not data:
                return jsonify({'error': 'No data provided'}), 400

            logger.info('📊 Received JSON data: %s', data)

            location = data.get('location', 'Tokyo')
            timeframe = int(data.get('timeframe', 3))

            if timeframe < 1 or timeframe > 10:
                return jsonify({'error': 'Timeframe must be between 1 and 10 days'}), 400

            logger.info('🏠 Predicting weather for %s, %s days using local LLM', location, timeframe)
            logger.info('🤖 Calling weather service for local LLM prediction...')

            ws = get_weather_service()
            if not ws:
                return jsonify({'error': 'Weather service not available'}), 500
            result = ws.predict_weather_with_local_llm(location, timeframe)

            if result and result.get('success'):
                logger.info('✅ Local LLM weather prediction successful')
                return jsonify(result), 200

            logger.error('❌ Local LLM weather prediction failed: %s', result)
            return jsonify(result), 500

        except Exception as e:
            logger.error('❌ Local LLM prediction endpoint error: %s', str(e))
            return jsonify({'error': f'Server error: {str(e)}', 'success': False}), 500

    @api.route('/weather/predict-hybrid', methods=['POST'])
    @csrf.exempt
    @require_auth
    def predict_weather_hybrid():
        """Hybrid prediction endpoint with intelligent fallback."""
        try:
            logger.info('🔄 Hybrid weather prediction request received')

            data = request.get_json()
            if not data:
                return jsonify({'error': 'No data provided'}), 400

            location = data.get('location', 'Tokyo')
            timeframe = int(data.get('timeframe') or data.get('prediction_days') or data.get('days', 3))
            prefer_local = data.get('prefer_local', True)

            if timeframe < 1 or timeframe > 10:
                return jsonify({'error': 'Timeframe must be between 1 and 10 days'}), 400

            logger.info('🔄 Hybrid prediction for %s, %s days (prefer_local=%s)', location, timeframe, prefer_local)

            ws = get_weather_service()
            if not ws:
                return jsonify({'error': 'Weather service not available'}), 500
            result = ws.predict_weather_hybrid(location, timeframe, prefer_local)

            if result and result.get('success'):
                logger.info('✅ Hybrid weather prediction successful')
                # Supplement missing forecast_days so the UI always renders day cards
                if 'forecast_days' not in result or not result['forecast_days']:
                    try:
                        stat_result = ws.generate_statistical_prediction(location, timeframe)
                        if stat_result and stat_result.get('forecast_days'):
                            result['forecast_days'] = stat_result['forecast_days']
                            result['forecast_analysis'] = result.get('forecast_analysis') or stat_result.get('forecast_analysis', '')
                    except Exception:
                        pass
                return jsonify(result), 200

            logger.error('❌ Hybrid prediction failed')
            return jsonify(result), 500

        except Exception as e:
            logger.error('❌ Hybrid prediction endpoint error: %s', str(e))
            return jsonify({'error': f'Server error: {str(e)}', 'success': False}), 500

    @api.route('/weather/lm-studio-status', methods=['GET'])
    def get_lm_studio_status():
        """Get LM Studio service status and connection info."""
        try:
            if 'user_id' not in session:
                return jsonify({'error': 'Authentication required'}), 401

            logger.info('📊 LM Studio status request received')

            ws = get_weather_service()
            if not ws:
                return jsonify({'error': 'Weather service not available'}), 500
            status = ws.get_lm_studio_status()

            return jsonify({
                'success': True,
                'lm_studio_status': status,
                'timestamp': datetime.now().isoformat(),
            }), 200

        except Exception as e:
            logger.error('❌ LM Studio status error: %s', str(e))
            return jsonify({
                'error': f'LM Studio status check failed: {str(e)}',
                'success': False,
            }), 500

    @api.route('/weather/service-overview', methods=['GET'])
    def get_service_overview():
        """Get comprehensive overview of all weather prediction services."""
        try:
            if 'user_id' not in session:
                return jsonify({'error': 'Authentication required'}), 401

            logger.info('📈 Service overview request received')

            overview = {'timestamp': datetime.now().isoformat(), 'services': {}}

            ws = get_weather_service()
            overview['services']['gemini'] = {
                'name': 'Google Gemini AI',
                'available': ws is not None and hasattr(ws, 'llm') and ws.llm is not None,
                'type': 'cloud',
                'quota_limited': True,
                'endpoints': ['/weather/predict'],
            }

            lm_studio_available = (
                ws is not None and hasattr(ws, 'lm_studio') and ws.lm_studio is not None and ws.lm_studio.available
            )
            overview['services']['lm_studio'] = {
                'name': 'LM Studio Local LLM',
                'available': lm_studio_available,
                'type': 'local',
                'quota_limited': False,
                'endpoints': ['/weather/predict-local'],
            }

            overview['services']['hybrid'] = {
                'name': 'Hybrid Intelligent Fallback',
                'available': True,
                'type': 'intelligent',
                'quota_limited': False,
                'endpoints': ['/weather/predict-hybrid'],
                'fallback_chain': [
                    'Local LLM',
                    'Standard Gemini',
                    'Statistical Analysis',
                ],
            }

            overview['services']['statistical'] = {
                'name': 'Statistical Analysis',
                'available': True,
                'type': 'fallback',
                'quota_limited': False,
                'endpoints': ['Embedded in all prediction methods'],
            }

            available_services = sum(1 for service in overview['services'].values() if service['available'])
            quota_free_services = sum(
                1
                for service in overview['services'].values()
                if service['available'] and not service['quota_limited']
            )

            overview['summary'] = {
                'total_services': len(overview['services']),
                'available_services': available_services,
                'quota_free_services': quota_free_services,
                'recommended_endpoint': '/weather/predict-hybrid',
                'status': '✅ Operational' if available_services >= 2 else '⚠️ Limited',
            }

            return jsonify({'success': True, 'overview': overview}), 200

        except Exception as e:
            logger.error('❌ Service overview error: %s', str(e))
            return jsonify({'error': f'Service overview failed: {str(e)}', 'success': False}), 500

    @api.route('/weather/predict-langgraph', methods=['POST'])
    @csrf.exempt
    @require_auth
    def predict_weather_langgraph():
        """Ultimate weather prediction using LangGraph multi-agent system."""
        try:
            logger.info('🧠 LangGraph multi-agent weather prediction request received')

            data = request.get_json()
            if not data:
                return jsonify({'error': 'No JSON data provided', 'success': False}), 400

            location = data.get('location', 'Tokyo')
            timeframe = int(data.get('timeframe') or data.get('prediction_days') or data.get('days', 3))

            if not isinstance(timeframe, int) or timeframe < 1 or timeframe > 14:
                return jsonify({'error': 'Invalid timeframe. Must be between 1 and 14 days', 'success': False}), 400

            logger.info('🧠 LangGraph multi-agent prediction for %s, %s days', location, timeframe)

            ws = get_weather_service()
            if not ws or not hasattr(ws, 'predict_weather_with_langgraph'):
                logger.error('❌ LangGraph multi-agent method not available on weather service')
                return jsonify({
                    'error': 'LangGraph multi-agent method not available',
                    'success': False,
                    'alternatives': [
                        '🏠 Local LLM: /weather/predict-local',
                        '🔄 Hybrid: /weather/predict-hybrid',
                    ],
                }), 503

            result = ws.predict_weather_with_langgraph(location, timeframe)

            if result and result.get('success'):
                logger.info('✅ LangGraph multi-agent weather prediction successful')
                raw_pred = result.get('prediction', '')
                if isinstance(raw_pred, str):
                    import re as _re

                    stripped = _re.sub(r'^```json\s*', '', raw_pred.strip(), flags=_re.IGNORECASE)
                    stripped = _re.sub(r'^```\s*', '', stripped, flags=_re.IGNORECASE)
                    stripped = _re.sub(r'```\s*$', '', stripped, flags=_re.IGNORECASE).strip()
                    parsed_forecast = None

                    try:
                        parsed_forecast = json.loads(stripped)
                    except json.JSONDecodeError:
                        pass

                    if not (parsed_forecast and isinstance(parsed_forecast.get('predictions'), list)):
                        day_matches = _re.findall(r'\{[^{}]+\}', stripped)
                        complete_days = []
                        for m in day_matches:
                            try:
                                obj = json.loads(m)
                                if 'day' in obj or 'conditions' in obj or 'temperature_c' in obj:
                                    complete_days.append(obj)
                            except Exception:
                                pass
                        if complete_days:
                            analysis_match = _re.search(r'"analysis"\s*:\s*"(.*?)(?:"|$)', stripped, _re.DOTALL)
                            analysis_text = analysis_match.group(1) if analysis_match else ''
                            parsed_forecast = {'predictions': complete_days, 'analysis': analysis_text}
                            logger.info('✅ Forecast repaired via day-object extraction: %s days', len(complete_days))

                    if parsed_forecast and isinstance(parsed_forecast.get('predictions'), list):
                        result['forecast_days'] = parsed_forecast['predictions']
                        result['forecast_analysis'] = parsed_forecast.get('analysis', '')
                        logger.info('✅ Forecast parsed server-side: %s days', len(result['forecast_days']))

                # Supplement missing forecast_days from statistical data so
                # the frontend always renders structured day cards
                if 'forecast_days' not in result or not result['forecast_days']:
                    try:
                        stat_result = ws.generate_statistical_prediction(location, timeframe)
                        if stat_result and stat_result.get('forecast_days'):
                            result['forecast_days'] = stat_result['forecast_days']
                            result['forecast_analysis'] = result.get('forecast_analysis') or stat_result.get('forecast_analysis', '')
                            logger.info('✅ Supplemented forecast_days from statistical engine: %s days', len(result['forecast_days']))
                    except Exception:
                        pass

                ledger_entry = persist_forecast_ledger_entry(
                    result=result,
                    request_data=data,
                    default_location=location,
                    default_method='langgraph_forecast',
                )
                if ledger_entry:
                    result.update(ledger_entry)
                return jsonify(result), 200

            logger.error('❌ LangGraph multi-agent prediction failed')
            error_response = result or {'error': 'Prediction failed', 'success': False}

            if result and (
                result.get('timeout_occurred')
                or (result.get('error') and 'timeout' in str(result.get('error')).lower())
                or (result.get('note') and 'taking longer than expected' in str(result.get('note')).lower())
            ):
                error_response['error_type'] = 'timeout'
                if not error_response.get('error'):
                    error_response['error'] = 'Prediction is taking longer than expected'

            elif result and (
                'not available' in str(result.get('error', '')).lower()
                or 'service unavailable' in str(result.get('error', '')).lower()
                or 'not properly initialized' in str(result.get('error', '')).lower()
            ):
                error_response['error_type'] = 'service_unavailable'
                if not error_response.get('error'):
                    error_response['error'] = 'LangGraph multi-agent service is not currently available'

            return jsonify(error_response), 500

        except Exception as e:
            logger.error('❌ LangGraph multi-agent prediction endpoint error: %s', str(e))
            return jsonify({'error': f'Server error: {str(e)}', 'success': False}), 500

    @api.route('/weather/predict-langgraph-websocket', methods=['POST'])
    def predict_weather_langgraph_websocket():
        """Ultimate weather prediction using LangGraph with real-time WebSocket updates."""
        try:
            if 'user_id' not in session:
                return jsonify({'error': 'Authentication required'}), 401

            logger.info('🧠🔗 LangGraph WebSocket multi-agent weather prediction request received')

            data = request.get_json()
            if not data:
                return jsonify({'error': 'No JSON data provided', 'success': False}), 400

            location = data.get('location', 'Tokyo')
            timeframe = int(data.get('timeframe') or data.get('prediction_days') or data.get('days', 3))

            if not isinstance(timeframe, int) or timeframe < 1 or timeframe > 14:
                return jsonify({'error': 'Timeframe must be an integer between 1 and 14 days', 'success': False}), 400

            if not location or len(location.strip()) == 0:
                return jsonify({'error': 'Location cannot be empty', 'success': False}), 400

            logger.info('🧠🔗 LangGraph WebSocket prediction for %s, %s days', location, timeframe)

            ws = get_weather_service()
            if not ws:
                return jsonify({'error': 'Weather service not available', 'success': False, 'error_type': 'service_unavailable'}), 503

            if not hasattr(ws, 'predict_weather_with_langgraph'):
                return jsonify({
                    'error': 'LangGraph multi-agent system not available in weather service',
                    'success': False,
                    'error_type': 'feature_unavailable',
                    'available_methods': ['basic', 'local_llm', 'hybrid'],
                }), 501

            websocket_service = get_websocket_service()

            workflow_id = None
            if websocket_service:
                workflow_id = websocket_service.start_workflow(
                    workflow_type='weather_prediction',
                    params={'location': location, 'prediction_days': timeframe},
                )
                logger.info('🔗 Started WebSocket workflow: %s', workflow_id)

            result = ws.predict_weather_with_langgraph(
                location=location,
                prediction_days=timeframe,
                workflow_id=workflow_id,
            )

            if result and result.get('success'):
                logger.info('✅ LangGraph WebSocket multi-agent weather prediction successful')

                if workflow_id:
                    result['workflow_id'] = workflow_id
                    result['websocket_enabled'] = True

                return jsonify(result), 200

            logger.error('❌ LangGraph WebSocket multi-agent prediction failed')
            error_response = {
                'error': result.get('error', 'LangGraph prediction failed - unknown error'),
                'success': False,
                'method': 'langgraph_websocket_failed',
                'location': location,
                'timeframe': timeframe,
                'error_type': 'prediction_failed',
            }

            if websocket_service and workflow_id and hasattr(websocket_service, 'broadcast_error'):
                try:
                    websocket_service.broadcast_error(workflow_id, error_response['error'])
                except Exception as ws_exc:
                    logger.warning('⚠️ Failed to broadcast prediction error over WebSocket: %s', ws_exc)

            return jsonify(error_response), 500

        except Exception as e:
            logger.error('❌ LangGraph WebSocket prediction endpoint error: %s', str(e))

            websocket_service = get_websocket_service()
            if 'workflow_id' in locals() and websocket_service and workflow_id and hasattr(websocket_service, 'broadcast_error'):
                try:
                    websocket_service.broadcast_error(workflow_id, f'Server error: {str(e)}')
                except Exception as ws_exc:
                    logger.warning('⚠️ Failed to broadcast server error over WebSocket: %s', ws_exc)

            return jsonify({'error': f'Server error: {str(e)}', 'success': False, 'error_type': 'server_error'}), 500

    @api.route('/weather/langgraph-status', methods=['GET'])
    def get_langgraph_status():
        """Get LangGraph multi-agent service status and capabilities."""
        try:
            if 'user_id' not in session:
                return jsonify({'error': 'Authentication required'}), 401

            logger.info('📊 LangGraph multi-agent status request received')

            ws = get_weather_service()
            if not ws:
                return jsonify({'error': 'Weather service not available'}), 500
            status = ws.get_langgraph_status() or {}

            available = bool(status.get('available'))
            agent_configs = status.get('agent_configs') or {}

            return jsonify({
                'success': True,
                'langgraph_status': status,
                'langgraph_available': available,
                'agent_configs': agent_configs,
                'agent_count': len(agent_configs),
                'timestamp': datetime.now().isoformat(),
            }), 200

        except Exception as e:
            logger.error('❌ LangGraph status check error: %s', str(e))
            return jsonify({'error': f'LangGraph status check failed: {str(e)}', 'success': False}), 500

    @api.route('/weather/predict-ensemble', methods=['POST'])
    @csrf.exempt
    @require_auth
    def predict_weather_ensemble():
        """Confidence-weighted ensemble prediction with production guards."""
        try:
            user_id = str(get_session_user_id())
            production_guards, rate_limiter, security_guard, WeatherPredictionRequest, ValidationError, pydantic_available = _get_production_guards()

            if production_guards:
                allowed, rl_info = rate_limiter.check(user_id, 'authenticated')
                if not allowed:
                    return jsonify({'error': 'Rate limit exceeded', **rl_info}), 429

            data = request.get_json() or {}

            if production_guards and pydantic_available and WeatherPredictionRequest:
                try:
                    req = WeatherPredictionRequest(**data)
                    location = req.location
                    days = req.days
                    season = req.season or 'auto'
                    enable_multiquery = req.enable_multiquery
                except ValidationError as ve:
                    if production_guards:
                        rate_limiter.release(user_id)
                    return jsonify({'error': 'Validation failed', 'details': str(ve)}), 400
            else:
                location = str(data.get('location', 'Tokyo')).strip() or 'Tokyo'
                days = int(data.get('days', data.get('prediction_days', 3)))
                season = str(data.get('season', 'auto'))
                enable_multiquery = bool(data.get('enable_multiquery', True))

            if production_guards:
                sec = security_guard.validate_location(location)
                if not sec.is_safe:
                    rate_limiter.release(user_id)
                    return jsonify({'error': sec.rejection_reason, 'success': False}), 400
                location = sec.sanitized_input

            if not (1 <= days <= 14):
                if production_guards:
                    rate_limiter.release(user_id)
                return jsonify({'error': 'days must be between 1 and 14'}), 400
            if season not in ('auto', 'Winter', 'Spring', 'Summer', 'Autumn'):
                season = 'auto'

            logger.info(
                '🎯 Ensemble prediction: location=%s days=%d season=%s multiquery=%s',
                location,
                days,
                season,
                enable_multiquery,
            )

            ws = get_weather_service()
            if not ws:
                return jsonify({'error': 'Weather service not available', 'success': False}), 503

            import concurrent.futures as _cf

            ens_timeout = 300
            pool = _cf.ThreadPoolExecutor(max_workers=1)
            future = pool.submit(
                ws.predict_weather_ensemble,
                location=location,
                prediction_days=days,
                season=season,
                enable_multiquery=enable_multiquery,
            )
            pool.shutdown(wait=False)
            try:
                result = future.result(timeout=ens_timeout)
            except _cf.TimeoutError:
                logger.warning('⏱️ Ensemble route timeout after %ss', ens_timeout)
                if production_guards:
                    rate_limiter.release(user_id)
                return jsonify({
                    'success': False,
                    'error': 'Ensemble prediction timed out. The model took too long to respond.',
                    'error_type': 'timeout',
                    'location': location,
                    'days': days,
                }), 504

            if result and result.get('success'):
                ledger_entry = persist_forecast_ledger_entry(
                    result=result,
                    request_data=data,
                    default_location=location,
                    default_method='ensemble_forecast',
                )
                if ledger_entry:
                    result.update(ledger_entry)
                logger.info('✅ Ensemble prediction successful')
                return jsonify(result), 200

            logger.error('❌ Ensemble prediction failed: %s', result.get('error', 'unknown'))
            return jsonify({
                'error': result.get('error', 'Ensemble prediction failed'),
                'success': False,
                'method': 'ensemble_failed',
                'location': location,
                'prediction_days': days,
            }), 500

        except (TypeError, ValueError) as e:
            pg, rl, *_ = _get_production_guards()
            if pg:
                rl.release(str(get_session_user_id()) if 'user_id' in session else '__none__')
            return jsonify({'error': f'Invalid parameters: {str(e)}', 'success': False}), 400

        except Exception as e:
            logger.error('Ensemble endpoint error: %s', str(e))
            pg, rl, *_ = _get_production_guards()
            if pg:
                rl.release(str(get_session_user_id()) if 'user_id' in session else '__none__')
            return jsonify({'error': f'Server error: {str(e)}', 'success': False}), 500

        finally:
            pg, rl, *_ = _get_production_guards()
            if pg:
                try:
                    rl.release(str(session.get('user_id', '__none__')))
                except Exception:
                    pass

    @api.route('/forecast/predict-ensemble', methods=['POST'])
    @csrf.exempt
    @require_auth
    def forecast_predict_ensemble():
        """Alias for the ensemble prediction endpoint under /api/forecast."""
        return predict_weather_ensemble()

    @api.route('/forecast/predict-langgraph', methods=['POST'])
    @csrf.exempt
    @require_auth
    def forecast_predict_langgraph():
        """Alias for the LangGraph multi-agent endpoint under /api/forecast."""
        return predict_weather_langgraph()

    @api.route('/weather/ensemble-status', methods=['GET'])
    @require_auth
    def get_ensemble_status():
        """Return status of the ensemble prediction service."""
        try:
            ws = get_weather_service()
            status = ws.get_ensemble_status() if ws else {'available': False}
            return jsonify({'success': True, 'ensemble_status': status, 'timestamp': datetime.now().isoformat()}), 200

        except Exception as e:
            logger.error('❌ Ensemble status error: %s', str(e))
            return jsonify({'error': str(e), 'success': False}), 500

    return {
        'test_weather_api': test_weather_api,
        'predict_weather': predict_weather,
        'get_weather_data_summary': get_weather_data_summary,
        'get_recent_weather_data': get_recent_weather_data,
        'predict_weather_local': predict_weather_local,
        'predict_weather_hybrid': predict_weather_hybrid,
        'get_lm_studio_status': get_lm_studio_status,
        'get_service_overview': get_service_overview,
        'predict_weather_langgraph': predict_weather_langgraph,
        'predict_weather_langgraph_websocket': predict_weather_langgraph_websocket,
        'get_langgraph_status': get_langgraph_status,
        'predict_weather_ensemble': predict_weather_ensemble,
        'forecast_predict_ensemble': forecast_predict_ensemble,
        'forecast_predict_langgraph': forecast_predict_langgraph,
        'get_ensemble_status': get_ensemble_status,
    }
