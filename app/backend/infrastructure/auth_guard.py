# maintaining our core authentication dependencies here, keeping session access checks
# consistent and centralized across both our JSON APIs and frontend HTML pages.

import logging
from fastapi import Request, HTTPException, Depends
from sqlalchemy.orm import Session
from app.backend.models import get_db
from app.backend.models.user import User

logger = logging.getLogger(__name__)


class RequiresLoginException(Exception):
    # Custom exception to redirect unauthenticated users to login page
    pass


def require_auth(request: Request, db: Session = Depends(get_db)) -> User:
    # Secures our JSON API endpoints by verifying that the incoming request has a valid active session.
    user_id = request.session.get('user_id')  #returns none if doesnt exist
    if not user_id:
        logger.debug("Unauthenticated request to API")
        raise HTTPException(status_code=401, detail="Authentication required")
    
    user = db.get(User, user_id)
    if not user:
        request.session.clear()
        raise HTTPException(status_code=401, detail="Authentication required")
    
    return user


def page_login_required(request: Request, db: Session = Depends(get_db)) -> User:
    # Protects our frontend HTML pages by raising an exception that will trigger a redirect to the login screen.
    user_id = request.session.get('user_id')
    if not user_id:
        raise RequiresLoginException()
        
    user = db.get(User, user_id)
    if not user:
        request.session.clear()
        raise RequiresLoginException()
        
    return user


from app.backend.infrastructure.rate_limiter import rate_limiter

def enforce_rate_limit(request: Request):
    # Dependency to apply sliding window and concurrent burst rate limits.
    user_id = request.session.get('user_id')
    if user_id:
        tier = 'authenticated'
        uid = str(user_id)
    else:
        tier = 'anonymous'
        client_host = getattr(request.client, 'host', 'unknown')
        uid = f"anon:{client_host}"
    
    allowed, headers = rate_limiter.check(uid, tier)
    if not allowed:
        # FastAPI takes headers in HTTPException
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded or too many concurrent requests.",
            headers={k: str(v) for k, v in headers.items()}
        )
    
    try:
        yield
    finally:
        rate_limiter.release(uid)
