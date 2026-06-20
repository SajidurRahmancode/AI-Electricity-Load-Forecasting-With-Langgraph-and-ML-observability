# We handle user session logins and lightweight system health checks here,
# keeping our JSON API responses clean and standardized.

from __future__ import annotations

import logging
from fastapi import APIRouter, Request, Depends, HTTPException, Body
from sqlalchemy.orm import Session
from app.backend.services.auth_service import AuthService
from app.backend.models import get_db
from app.backend.models.schemas import LoginRequest

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post('/auth/login-json')
async def api_session_login(request: Request, payload: LoginRequest = Body(...), db: Session = Depends(get_db)):
    # Authenticates user credentials via JSON and establishes a secure FastAPI session.
    username_or_email = payload.username_or_email
    password = payload.password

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
