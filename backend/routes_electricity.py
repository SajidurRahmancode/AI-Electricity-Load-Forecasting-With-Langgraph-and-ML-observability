"""Electricity/load forecast route registrations extracted from routes.py."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict

from flask import jsonify, session


def _resolve_days_from_horizon(raw_horizon: Any) -> int:
    try:
        horizon_hours = float(raw_horizon) if raw_horizon is not None else 24.0
    except (TypeError, ValueError):
        horizon_hours = 24.0
    return int(max(1, min(14, round(horizon_hours / 24.0) or 1)))


def register_electricity_routes(
    api,
    *,
    csrf,
    require_auth,
    logger,
    get_primary_electricity_model: Callable[[], Any],
    get_canary_electricity_model: Callable[[], Any],
    get_rf_electricity_model: Callable[[], Any],
    persist_forecast_ledger_entry: Callable[..., Dict[str, Any] | None],
    record_electricity_prediction_observability: Callable[..., None],
):
    """Register electricity model routes on the shared API blueprint."""

    @api.route('/forecast/electricity', methods=['POST'])
    @csrf.exempt
    @require_auth
    def forecast_electricity_load():
        """Alias for the primary electricity load prediction endpoint."""
        return predict_electricity_load()

    @api.route('/weather/predict-electricity', methods=['POST'])
    @csrf.exempt
    @require_auth
    def predict_electricity_load():
        """Predict electricity load using the active primary model service."""
        from flask import request

        data = request.get_json(silent=True) or {}

        location = data.get('location', 'Tokyo')
        days = min(int(data.get('days', 7)), 14)

        user_id = session.get('user_id')
        logger.info(
            '⚡ Electricity prediction request user_id=%s location=%s days=%s',
            user_id,
            location,
            days,
        )

        em = get_primary_electricity_model()
        if em is None:
            logger.error(
                '⚡ Electricity model unavailable for user_id=%s (service import failed)',
                user_id,
            )
            return jsonify({
                'success': False,
                'error': (
                    'Electricity model service is not available. Check model '
                    'artifact compatibility with current sklearn/joblib versions.'
                ),
            }), 503

        try:
            result = em.predict_for_weather(
                location=location,
                days=days,
                forecast_temp=float(data.get('forecast_temp', 20.0)),
                forecast_humidity=float(data.get('forecast_humidity', 65.0)),
                forecast_solar=float(data.get('forecast_solar', 4.5)),
                forecast_wind=float(data.get('forecast_wind', 6.0)),
                forecast_rain=float(data.get('forecast_rain', 4.8)),
                forecast_cloud=float(data.get('forecast_cloud', 3.3)),
                season=data.get('season', 'Autumn'),
                is_holiday=int(data.get('is_holiday', 0)),
                belnder_forecast=float(data.get('belnder_forecast', 1076.5)),
            )

            if result.get('success'):
                model_type = str((result.get('model_info') or {}).get('model_type', '')).lower()
                if 'randomforest' in model_type:
                    result['method'] = 'electricity_model_rf_primary'
                else:
                    result['method'] = 'electricity_model_primary'

                ledger_entry = persist_forecast_ledger_entry(
                    result=result,
                    request_data=data,
                    default_location=location,
                    default_method=result.get('method') or 'electricity_model_primary',
                )
                if ledger_entry:
                    result.update(ledger_entry)

            record_electricity_prediction_observability(
                result=result,
                request_data=data,
                default_method='electricity_model_primary',
            )

            if result.get('success'):
                logger.info(
                    '⚡ Electricity prediction success user_id=%s location=%s days=%s avg_mw=%s',
                    user_id,
                    location,
                    days,
                    result.get('predicted_avg_mw'),
                )
            else:
                logger.error(
                    '⚡ Electricity prediction failed user_id=%s error=%s',
                    user_id,
                    result.get('error'),
                )

            return jsonify(result), 200 if result.get('success') else 500

        except Exception as e:
            logger.error('⚡ Electricity load prediction error: %s', e)
            return jsonify({'success': False, 'error': str(e)}), 500

    @api.route('/weather/predict-electricity-v2', methods=['POST'])
    @csrf.exempt
    @require_auth
    def predict_electricity_load_v2():
        """Canary endpoint for retrained v2 electricity model artifact."""
        from flask import request

        data = request.get_json(silent=True) or {}
        location = data.get('location', 'Tokyo')
        days = min(int(data.get('days', 7)), 14)

        user_id = session.get('user_id')
        logger.info(
            '⚡ Canary v2 prediction request user_id=%s location=%s days=%s',
            user_id,
            location,
            days,
        )

        em = get_canary_electricity_model()
        if em is None or not em.is_available():
            return jsonify({
                'success': False,
                'error': 'Canary electricity model is not available',
            }), 503

        try:
            result = em.predict_for_weather(
                location=location,
                days=days,
                forecast_temp=float(data.get('forecast_temp', 20.0)),
                forecast_humidity=float(data.get('forecast_humidity', 65.0)),
                forecast_solar=float(data.get('forecast_solar', 4.5)),
                forecast_wind=float(data.get('forecast_wind', 6.0)),
                forecast_rain=float(data.get('forecast_rain', 4.8)),
                forecast_cloud=float(data.get('forecast_cloud', 3.3)),
                season=data.get('season', 'Autumn'),
                is_holiday=int(data.get('is_holiday', 0)),
                belnder_forecast=float(data.get('belnder_forecast', 1076.5)),
            )
            if result.get('success'):
                result['method'] = 'electricity_model_canary_v2'
            return jsonify(result), 200 if result.get('success') else 500
        except Exception as e:
            logger.error('⚡ Canary v2 electricity prediction error: %s', e)
            return jsonify({'success': False, 'error': str(e)}), 500

    @api.route('/forecast/predict-electricity-v2', methods=['POST'])
    @csrf.exempt
    @require_auth
    def forecast_predict_electricity_load_v2():
        """Forecast alias for canary v2 electricity prediction endpoint."""
        return predict_electricity_load_v2()

    @api.route('/weather/predict-electricity-compare', methods=['POST'])
    @csrf.exempt
    @require_auth
    def predict_electricity_compare_v1_v2():
        """Run side-by-side v1(primary) and v2(canary) electricity predictions."""
        from flask import request

        data = request.get_json(silent=True) or {}
        location = data.get('location', 'Tokyo')
        days = min(int(data.get('days', 7)), 14)

        primary = get_primary_electricity_model()
        canary = get_canary_electricity_model()
        if primary is None:
            return jsonify({'success': False, 'error': 'Primary electricity model unavailable'}), 503
        if canary is None or not canary.is_available():
            return jsonify({'success': False, 'error': 'Canary electricity model unavailable'}), 503

        kwargs = {
            'location': location,
            'days': days,
            'forecast_temp': float(data.get('forecast_temp', 20.0)),
            'forecast_humidity': float(data.get('forecast_humidity', 65.0)),
            'forecast_solar': float(data.get('forecast_solar', 4.5)),
            'forecast_wind': float(data.get('forecast_wind', 6.0)),
            'forecast_rain': float(data.get('forecast_rain', 4.8)),
            'forecast_cloud': float(data.get('forecast_cloud', 3.3)),
            'season': data.get('season', 'Autumn'),
            'is_holiday': int(data.get('is_holiday', 0)),
            'belnder_forecast': float(data.get('belnder_forecast', 1076.5)),
        }

        primary_result = primary.predict_for_weather(**kwargs)
        canary_result = canary.predict_for_weather(**kwargs)

        primary_avg = primary_result.get('predicted_avg_mw')
        canary_avg = canary_result.get('predicted_avg_mw')
        delta_avg = None
        if isinstance(primary_avg, (int, float)) and isinstance(canary_avg, (int, float)):
            delta_avg = round(float(canary_avg) - float(primary_avg), 3)

        return jsonify({
            'success': bool(primary_result.get('success')) and bool(canary_result.get('success')),
            'location': location,
            'prediction_days': days,
            'primary': primary_result,
            'canary_v2': canary_result,
            'comparison': {
                'predicted_avg_mw_delta': delta_avg,
                'primary_degraded_mode': bool(primary_result.get('degraded_mode')),
                'canary_degraded_mode': bool(canary_result.get('degraded_mode')),
            },
            'method': 'electricity_model_v1_vs_v2_compare',
        }), 200

    @api.route('/forecast/predict-electricity-compare', methods=['POST'])
    @csrf.exempt
    @require_auth
    def forecast_predict_electricity_compare_v1_v2():
        """Forecast alias for side-by-side primary vs canary comparison."""
        return predict_electricity_compare_v1_v2()

    @api.route('/weather/electricity-model-status', methods=['GET'])
    @require_auth
    def electricity_model_status():
        """Return metadata for active primary/canary model services."""
        rf = get_rf_electricity_model()
        canary = get_canary_electricity_model()

        payload = {'success': True}

        if rf is not None:
            payload['rf_model'] = rf.get_model_info()
        else:
            payload['rf_model'] = {'available': False, 'error': 'RF service import failed'}

        if canary is not None:
            payload['canary_model'] = canary.get_model_info()
        else:
            payload['canary_model'] = {'available': False, 'error': 'Canary service import failed'}

        payload['legacy_gb_model'] = {
            'available': False,
            'status': 'retired',
            'message': 'Legacy GB artifact has been retired and archived under older_models/.',
        }

        primary = rf if rf is not None and rf.is_available() else canary
        payload['primary'] = primary.get_model_info() if primary is not None else {
            'available': False,
            'error': 'No electricity model available',
        }

        return jsonify(payload), 200

    @api.route('/weather/predict-electricity-rf', methods=['POST'])
    @csrf.exempt
    @require_auth
    def predict_electricity_load_rf():
        """Predict electricity load using the experimental RF model."""
        from flask import request

        data = request.get_json(silent=True) or {}

        user_id = session.get('user_id')
        logger.info(
            '⚡ RF electricity prediction request user_id=%s payload_keys=%s',
            user_id,
            sorted(list(data.keys())),
        )

        location = data.get('location') or data.get('region') or 'Tokyo'
        days = _resolve_days_from_horizon(data.get('horizon_hours'))

        em = get_rf_electricity_model()
        if em is None:
            logger.error(
                '⚡ RF electricity model unavailable for user_id=%s (service import failed)',
                user_id,
            )
            return jsonify({
                'success': False,
                'error': (
                    'RF electricity model not available. Run: '
                    'python -m experiments.japan_existing_weather_electricity.03_train_electricity_model'
                ),
            }), 503

        try:
            result = em.predict_for_weather(
                location=location,
                days=days,
                forecast_temp=float(data.get('forecast_temp', 20.0)),
                forecast_humidity=float(data.get('forecast_humidity', 65.0)),
                forecast_solar=float(data.get('forecast_solar', 4.5)),
                forecast_wind=float(data.get('forecast_wind', 6.0)),
                forecast_rain=float(data.get('forecast_rain', 4.8)),
                forecast_cloud=float(data.get('forecast_cloud', 3.3)),
                season=data.get('season', 'Autumn'),
                is_holiday=int(data.get('is_holiday', 0)),
                belnder_forecast=float(data.get('belnder_forecast', 1076.5)),
            )
            if result.get('success'):
                result['method'] = 'electricity_model_rf_experiment'
                ledger_entry = persist_forecast_ledger_entry(
                    result=result,
                    request_data=data,
                    default_location=location,
                    default_method=result.get('method') or 'electricity_model_rf_experiment',
                )
                if ledger_entry:
                    result.update(ledger_entry)
                logger.info(
                    '⚡ RF electricity prediction success user_id=%s location=%s days=%s avg_mw=%s',
                    user_id,
                    location,
                    days,
                    result.get('predicted_avg_mw'),
                )
            else:
                logger.error(
                    '⚡ RF electricity prediction failed user_id=%s error=%s',
                    user_id,
                    result.get('error'),
                )

            record_electricity_prediction_observability(
                result=result,
                request_data=data,
                default_method='electricity_model_rf_experiment',
            )

            return jsonify(result), 200 if result.get('success') else 500

        except Exception as e:
            logger.error('⚡ RF electricity load prediction error: %s', e, exc_info=True)
            return jsonify({'success': False, 'error': str(e)}), 500

    @api.route('/weather/predict-electricity-gb', methods=['POST'])
    @csrf.exempt
    @require_auth
    def predict_electricity_load_gb():
        """Retired endpoint retained only for backwards-compatible error signalling."""
        return jsonify({
            'success': False,
            'status': 'retired',
            'error': 'Legacy GB model has been retired. Use /api/forecast/electricity or /api/forecast/predict-electricity-v2.',
        }), 410

    @api.route('/weather/electricity-model-status-rf', methods=['GET'])
    @require_auth
    def electricity_model_status_rf():
        """Return metadata and performance metrics for the RF experiment model."""
        em = get_rf_electricity_model()
        if em is None:
            return jsonify({'success': False, 'error': 'Service unavailable'}), 503
        info = em.get_model_info()
        return jsonify({'success': True, **info, 'timestamp': datetime.now().isoformat()}), 200

    @api.route('/weather/electricity-model-status-v2', methods=['GET'])
    @require_auth
    def electricity_model_status_v2():
        """Return metadata and availability for canary v2 model."""
        em = get_canary_electricity_model()
        if em is None:
            return jsonify({'success': False, 'error': 'Canary model service unavailable'}), 503
        info = em.get_model_info()
        return jsonify({'success': True, **info, 'timestamp': datetime.now().isoformat()}), 200

    @api.route('/forecast/electricity-model-status-v2', methods=['GET'])
    @require_auth
    def forecast_electricity_model_status_v2():
        """Forecast alias for canary v2 status endpoint."""
        return electricity_model_status_v2()
