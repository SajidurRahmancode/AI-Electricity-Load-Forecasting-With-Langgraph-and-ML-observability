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
    get_rf_electricity_model: Callable[[], Any],
    get_gb_electricity_model: Callable[[], Any],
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
                    'Electricity model not available. Ensure the RandomForest '
                    'experiment artifact is trained, or fall back to the legacy '
                    'GradientBoosting model.'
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
                elif 'gradientboosting' in model_type:
                    result['method'] = 'electricity_model_gb_legacy'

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

    @api.route('/weather/electricity-model-status', methods=['GET'])
    @require_auth
    def electricity_model_status():
        """Return metadata for both RF (primary) and legacy GB models."""
        rf = get_rf_electricity_model()
        gb = get_gb_electricity_model()

        payload = {'success': True}

        if rf is not None:
            payload['rf_model'] = rf.get_model_info()
        else:
            payload['rf_model'] = {'available': False, 'error': 'RF service import failed'}

        if gb is not None:
            payload['gb_model'] = gb.get_model_info()
        else:
            payload['gb_model'] = {'available': False, 'error': 'GB service import failed'}

        primary = rf if rf is not None and rf.is_available() else gb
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
        """Predict electricity load using the legacy GradientBoosting model."""
        from flask import request

        data = request.get_json(silent=True) or {}

        user_id = session.get('user_id')
        logger.info(
            '⚡ GB electricity prediction request user_id=%s payload_keys=%s',
            user_id,
            sorted(list(data.keys())),
        )

        location = data.get('location') or data.get('region') or 'Tokyo'
        days = _resolve_days_from_horizon(data.get('horizon_hours'))

        em = get_gb_electricity_model()
        if em is None:
            logger.error(
                '⚡ GB electricity model unavailable for user_id=%s (service import failed)',
                user_id,
            )
            return jsonify({
                'success': False,
                'error': (
                    'Legacy GB electricity model not available. Ensure '
                    'data/electricity_load_model.pkl exists.'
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
                result['method'] = 'electricity_model_gb_legacy'
                ledger_entry = persist_forecast_ledger_entry(
                    result=result,
                    request_data=data,
                    default_location=location,
                    default_method=result.get('method') or 'electricity_model_gb_legacy',
                )
                if ledger_entry:
                    result.update(ledger_entry)
                logger.info(
                    '⚡ GB electricity prediction success user_id=%s location=%s days=%s avg_mw=%s',
                    user_id,
                    location,
                    days,
                    result.get('predicted_avg_mw'),
                )
            else:
                logger.error(
                    '⚡ GB electricity prediction failed user_id=%s error=%s',
                    user_id,
                    result.get('error'),
                )

            record_electricity_prediction_observability(
                result=result,
                request_data=data,
                default_method='electricity_model_gb_legacy',
            )

            return jsonify(result), 200 if result.get('success') else 500

        except Exception as e:
            logger.error('⚡ GB electricity load prediction error: %s', e, exc_info=True)
            return jsonify({'success': False, 'error': str(e)}), 500

    @api.route('/weather/electricity-model-status-rf', methods=['GET'])
    @require_auth
    def electricity_model_status_rf():
        """Return metadata and performance metrics for the RF experiment model."""
        em = get_rf_electricity_model()
        if em is None:
            return jsonify({'success': False, 'error': 'Service unavailable'}), 503
        info = em.get_model_info()
        return jsonify({'success': True, **info, 'timestamp': datetime.now().isoformat()}), 200
