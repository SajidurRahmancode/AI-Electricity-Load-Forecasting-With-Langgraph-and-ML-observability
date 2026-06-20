"""Create observability and service security tables.

Revision ID: 20260804_0001
Revises:
Create Date: 2026-08-04 00:01:00
"""

from __future__ import annotations

from alembic import context, op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "20260804_0001"
down_revision = None
branch_labels = None
depends_on = None


class _OfflineInspector:
    def get_table_names(self):
        return []

    def get_indexes(self, _table_name: str):
        return []


def _table_exists(inspector: sa.Inspector, table_name: str) -> bool:
    return table_name in inspector.get_table_names()


def _index_exists(inspector: sa.Inspector, table_name: str, index_name: str) -> bool:
    return any(ix.get("name") == index_name for ix in inspector.get_indexes(table_name))


def _refresh_inspector(bind):
    if context.is_offline_mode():
        return _OfflineInspector()
    return sa.inspect(bind)


def upgrade() -> None:
    bind = op.get_bind()
    inspector = _refresh_inspector(bind)

    if not _table_exists(inspector, "load_forecast"):
        op.create_table(
            "load_forecast",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("location", sa.String(length=100), nullable=False),
            sa.Column("forecast_datetime", sa.DateTime(), nullable=False),
            sa.Column("horizon_hours", sa.Integer(), nullable=False, server_default="24"),
            sa.Column("method", sa.String(length=64), nullable=False),
            sa.Column("predicted_load_mw", sa.Float(), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )

    inspector = _refresh_inspector(bind)
    if _table_exists(inspector, "load_forecast"):
        if not _index_exists(inspector, "load_forecast", "ix_load_forecast_location"):
            op.create_index("ix_load_forecast_location", "load_forecast", ["location"], unique=False)
        if not _index_exists(inspector, "load_forecast", "ix_load_forecast_forecast_datetime"):
            op.create_index("ix_load_forecast_forecast_datetime", "load_forecast", ["forecast_datetime"], unique=False)

    load_forecast_exists = _table_exists(inspector, "load_forecast")

    if not _table_exists(inspector, "load_forecast_audit"):
        forecast_fk = [sa.ForeignKeyConstraint(["forecast_id"], ["load_forecast.id"])] if load_forecast_exists else []
        op.create_table(
            "load_forecast_audit",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("forecast_id", sa.Integer(), nullable=False),
            sa.Column("region", sa.String(length=100), nullable=False),
            sa.Column("model_path", sa.String(length=255), nullable=True),
            sa.Column("model_version", sa.String(length=64), nullable=True),
            sa.Column("features_hash", sa.String(length=64), nullable=True),
            sa.Column("request_fingerprint", sa.String(length=64), nullable=True),
            sa.Column("actor_type", sa.String(length=32), nullable=False, server_default="session_user"),
            sa.Column("actor_id", sa.Integer(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.UniqueConstraint("forecast_id", name="uq_load_forecast_audit_forecast_id"),
            *forecast_fk,
        )

    inspector = _refresh_inspector(bind)
    if _table_exists(inspector, "load_forecast_audit"):
        if not _index_exists(inspector, "load_forecast_audit", "ix_load_forecast_audit_forecast_id"):
            op.create_index("ix_load_forecast_audit_forecast_id", "load_forecast_audit", ["forecast_id"], unique=False)
        if not _index_exists(inspector, "load_forecast_audit", "ix_load_forecast_audit_region"):
            op.create_index("ix_load_forecast_audit_region", "load_forecast_audit", ["region"], unique=False)
        if not _index_exists(inspector, "load_forecast_audit", "ix_load_forecast_audit_features_hash"):
            op.create_index("ix_load_forecast_audit_features_hash", "load_forecast_audit", ["features_hash"], unique=False)
        if not _index_exists(inspector, "load_forecast_audit", "ix_load_forecast_audit_request_fingerprint"):
            op.create_index("ix_load_forecast_audit_request_fingerprint", "load_forecast_audit", ["request_fingerprint"], unique=False)

    if not _table_exists(inspector, "forecast_actual_load_link"):
        link_fk = [sa.ForeignKeyConstraint(["forecast_id"], ["load_forecast.id"])] if load_forecast_exists else []
        op.create_table(
            "forecast_actual_load_link",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("forecast_id", sa.Integer(), nullable=False),
            sa.Column("region", sa.String(length=100), nullable=False),
            sa.Column("forecast_datetime", sa.DateTime(), nullable=False),
            sa.Column("horizon_hours", sa.Integer(), nullable=False, server_default="24"),
            sa.Column("predicted_load_mw", sa.Float(), nullable=False),
            sa.Column("actual_load_mw", sa.Float(), nullable=False),
            sa.Column("error_pct", sa.Float(), nullable=True),
            sa.Column("match_method", sa.String(length=64), nullable=False, server_default="forecast_id"),
            sa.Column("matcher_inputs_json", sa.Text(), nullable=True),
            sa.Column("ingested_by", sa.String(length=32), nullable=False, server_default="session_user"),
            sa.Column("ingested_by_id", sa.Integer(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.UniqueConstraint("forecast_id", name="uq_forecast_actual_load_link_forecast_id"),
            *link_fk,
        )

    inspector = _refresh_inspector(bind)
    if _table_exists(inspector, "forecast_actual_load_link"):
        if not _index_exists(inspector, "forecast_actual_load_link", "ix_forecast_actual_load_link_forecast_id"):
            op.create_index("ix_forecast_actual_load_link_forecast_id", "forecast_actual_load_link", ["forecast_id"], unique=False)
        if not _index_exists(inspector, "forecast_actual_load_link", "ix_forecast_actual_load_link_region"):
            op.create_index("ix_forecast_actual_load_link_region", "forecast_actual_load_link", ["region"], unique=False)
        if not _index_exists(inspector, "forecast_actual_load_link", "ix_forecast_actual_load_link_forecast_datetime"):
            op.create_index("ix_forecast_actual_load_link_forecast_datetime", "forecast_actual_load_link", ["forecast_datetime"], unique=False)
        if not _index_exists(inspector, "forecast_actual_load_link", "ix_forecast_actual_load_link_created_at"):
            op.create_index("ix_forecast_actual_load_link_created_at", "forecast_actual_load_link", ["created_at"], unique=False)

    if not _table_exists(inspector, "observability_prediction_record"):
        op.create_table(
            "observability_prediction_record",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("region", sa.String(length=100), nullable=False),
            sa.Column("forecast_id", sa.Integer(), nullable=True),
            sa.Column("forecast_datetime", sa.DateTime(), nullable=True),
            sa.Column("horizon_hours", sa.Integer(), nullable=True),
            sa.Column("predicted_load_mw", sa.Float(), nullable=False),
            sa.Column("actual_load_mw", sa.Float(), nullable=True),
            sa.Column("error_pct", sa.Float(), nullable=True),
            sa.Column("features_json", sa.Text(), nullable=True),
            sa.Column("degraded_mode", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("method", sa.String(length=64), nullable=False, server_default="unknown"),
            sa.Column("recorded_at", sa.DateTime(), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )

    inspector = _refresh_inspector(bind)
    if _table_exists(inspector, "observability_prediction_record"):
        if not _index_exists(inspector, "observability_prediction_record", "ix_observability_prediction_record_region"):
            op.create_index("ix_observability_prediction_record_region", "observability_prediction_record", ["region"], unique=False)
        if not _index_exists(inspector, "observability_prediction_record", "ix_observability_prediction_record_forecast_id"):
            op.create_index("ix_observability_prediction_record_forecast_id", "observability_prediction_record", ["forecast_id"], unique=False)
        if not _index_exists(inspector, "observability_prediction_record", "ix_observability_prediction_record_forecast_datetime"):
            op.create_index("ix_observability_prediction_record_forecast_datetime", "observability_prediction_record", ["forecast_datetime"], unique=False)
        if not _index_exists(inspector, "observability_prediction_record", "ix_observability_prediction_record_recorded_at"):
            op.create_index("ix_observability_prediction_record_recorded_at", "observability_prediction_record", ["recorded_at"], unique=False)

    if not _table_exists(inspector, "observability_state_snapshot"):
        op.create_table(
            "observability_state_snapshot",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("state_key", sa.String(length=64), nullable=False),
            sa.Column("state_json", sa.Text(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
            sa.UniqueConstraint("state_key", name="uq_observability_state_snapshot_state_key"),
        )

    inspector = _refresh_inspector(bind)
    if _table_exists(inspector, "observability_state_snapshot"):
        if not _index_exists(inspector, "observability_state_snapshot", "ix_observability_state_snapshot_state_key"):
            op.create_index("ix_observability_state_snapshot_state_key", "observability_state_snapshot", ["state_key"], unique=False)
        if not _index_exists(inspector, "observability_state_snapshot", "ix_observability_state_snapshot_updated_at"):
            op.create_index("ix_observability_state_snapshot_updated_at", "observability_state_snapshot", ["updated_at"], unique=False)

    if not _table_exists(inspector, "forecast_health_snapshot"):
        op.create_table(
            "forecast_health_snapshot",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("region", sa.String(length=100), nullable=False),
            sa.Column("sample_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("high_load_threshold_mw", sa.Float(), nullable=True),
            sa.Column("peak_error_pct", sa.Float(), nullable=True),
            sa.Column("bias_mw", sa.Float(), nullable=True),
            sa.Column("bias_pct", sa.Float(), nullable=True),
            sa.Column("high_load_miss_rate_pct", sa.Float(), nullable=True),
            sa.Column("mape_pct", sa.Float(), nullable=True),
            sa.Column("rmse_mw", sa.Float(), nullable=True),
            sa.Column("captured_at", sa.DateTime(), nullable=False),
        )

    inspector = _refresh_inspector(bind)
    if _table_exists(inspector, "forecast_health_snapshot"):
        if not _index_exists(inspector, "forecast_health_snapshot", "ix_forecast_health_snapshot_region"):
            op.create_index("ix_forecast_health_snapshot_region", "forecast_health_snapshot", ["region"], unique=False)
        if not _index_exists(inspector, "forecast_health_snapshot", "ix_forecast_health_snapshot_captured_at"):
            op.create_index("ix_forecast_health_snapshot_captured_at", "forecast_health_snapshot", ["captured_at"], unique=False)

    if not _table_exists(inspector, "service_replay_nonce_guard"):
        op.create_table(
            "service_replay_nonce_guard",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("service_name", sa.String(length=128), nullable=False),
            sa.Column("nonce", sa.String(length=128), nullable=False),
            sa.Column("request_hash", sa.String(length=64), nullable=False),
            sa.Column("request_timestamp", sa.DateTime(), nullable=False),
            sa.Column("expires_at", sa.DateTime(), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.UniqueConstraint("service_name", "nonce", name="uq_service_nonce_guard_service_nonce"),
        )

    inspector = _refresh_inspector(bind)
    if _table_exists(inspector, "service_replay_nonce_guard"):
        if not _index_exists(inspector, "service_replay_nonce_guard", "ix_service_replay_nonce_guard_service_name"):
            op.create_index("ix_service_replay_nonce_guard_service_name", "service_replay_nonce_guard", ["service_name"], unique=False)
        if not _index_exists(inspector, "service_replay_nonce_guard", "ix_service_replay_nonce_guard_nonce"):
            op.create_index("ix_service_replay_nonce_guard_nonce", "service_replay_nonce_guard", ["nonce"], unique=False)
        if not _index_exists(inspector, "service_replay_nonce_guard", "ix_service_replay_nonce_guard_request_hash"):
            op.create_index("ix_service_replay_nonce_guard_request_hash", "service_replay_nonce_guard", ["request_hash"], unique=False)
        if not _index_exists(inspector, "service_replay_nonce_guard", "ix_service_replay_nonce_guard_request_timestamp"):
            op.create_index("ix_service_replay_nonce_guard_request_timestamp", "service_replay_nonce_guard", ["request_timestamp"], unique=False)
        if not _index_exists(inspector, "service_replay_nonce_guard", "ix_service_replay_nonce_guard_expires_at"):
            op.create_index("ix_service_replay_nonce_guard_expires_at", "service_replay_nonce_guard", ["expires_at"], unique=False)

    if not _table_exists(inspector, "service_principal_audit_log"):
        op.create_table(
            "service_principal_audit_log",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("service_name", sa.String(length=128), nullable=False),
            sa.Column("endpoint", sa.String(length=255), nullable=False),
            sa.Column("method", sa.String(length=16), nullable=False, server_default="POST"),
            sa.Column("required_scope", sa.String(length=128), nullable=True),
            sa.Column("nonce", sa.String(length=128), nullable=True),
            sa.Column("request_timestamp", sa.DateTime(), nullable=True),
            sa.Column("response_status", sa.Integer(), nullable=False),
            sa.Column("outcome", sa.String(length=64), nullable=False),
            sa.Column("replay_blocked", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("rate_limited", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("latency_ms", sa.Float(), nullable=True),
            sa.Column("details_json", sa.Text(), nullable=True),
            sa.Column("ip_address", sa.String(length=64), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )

    inspector = _refresh_inspector(bind)
    if _table_exists(inspector, "service_principal_audit_log"):
        if not _index_exists(inspector, "service_principal_audit_log", "ix_service_principal_audit_log_service_name"):
            op.create_index("ix_service_principal_audit_log_service_name", "service_principal_audit_log", ["service_name"], unique=False)
        if not _index_exists(inspector, "service_principal_audit_log", "ix_service_principal_audit_log_endpoint"):
            op.create_index("ix_service_principal_audit_log_endpoint", "service_principal_audit_log", ["endpoint"], unique=False)
        if not _index_exists(inspector, "service_principal_audit_log", "ix_service_principal_audit_log_response_status"):
            op.create_index("ix_service_principal_audit_log_response_status", "service_principal_audit_log", ["response_status"], unique=False)
        if not _index_exists(inspector, "service_principal_audit_log", "ix_service_principal_audit_log_outcome"):
            op.create_index("ix_service_principal_audit_log_outcome", "service_principal_audit_log", ["outcome"], unique=False)
        if not _index_exists(inspector, "service_principal_audit_log", "ix_service_principal_audit_log_created_at"):
            op.create_index("ix_service_principal_audit_log_created_at", "service_principal_audit_log", ["created_at"], unique=False)


def downgrade() -> None:
    bind = op.get_bind()
    inspector = _refresh_inspector(bind)

    for table_name in [
        "service_principal_audit_log",
        "service_replay_nonce_guard",
        "forecast_health_snapshot",
        "observability_state_snapshot",
        "observability_prediction_record",
        "forecast_actual_load_link",
        "load_forecast_audit",
    ]:
        if table_name in inspector.get_table_names():
            op.drop_table(table_name)
            inspector = _refresh_inspector(bind)
