# We handle user session logins and lightweight system health checks here,
# keeping our JSON API responses clean and standardized.

from __future__ import annotations

import logging
from fastapi import APIRouter, Request, Depends, HTTPException, Body
from sqlalchemy.orm import Session
from backend.services.auth_service import AuthService
from backend.models import get_db

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post('/auth/login-json')
async def api_session_login(request: Request, data: dict = Body(default={}), db: Session = Depends(get_db)):
    # Authenticates user credentials via JSON and establishes a secure FastAPI session.
    # Support both 'username' and 'email' fields for login, prioritizing 'username' if both are provided
    username_or_email = str(data.get('username') or data.get('email') or '').strip()
    password = data.get('password') or ''

    success, user, err_msg, err_code = AuthService.authenticate_user(db, username_or_email, password)

    if not success:
        status_code = 400 if err_code == "missing_fields" else 401
        raise HTTPException(status_code=status_code, detail={'message': err_msg or 'Invalid credentials'})

    if user:
        request.session['user_id'] = user.id
        logger.info('JSON login success user_id=%s', user.id)
        return {'message': 'Login successful', 'user': user.to_dict_safe()}

    raise HTTPException(status_code=500, detail={'message': 'An unexpected error occurred'})


@router.get('/health')
async def health_check():
    # Verifies that our API is up and running correctly.
    return {'status': 'healthy', 'message': 'FastAPI is running'}
