# We gather and register all our API route blueprints here to keep our routing structure organized.

import logging

from flask import Blueprint

from backend.controllers.user_controller import user_bp
from backend.controllers.electricity_controller import electricity_bp

logger = logging.getLogger(__name__)
# Blueprint assembly
api = Blueprint('api', __name__)
# Register all sub-blueprints here
api.register_blueprint(user_bp)
# Electricity load forecasting routes
api.register_blueprint(electricity_bp)
