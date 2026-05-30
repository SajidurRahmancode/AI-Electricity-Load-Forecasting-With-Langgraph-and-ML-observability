# maintaining our core authentication dependencies here, keeping session access checks
# consistent and centralized across both our JSON APIs and frontend HTML pages.

import logging
from fastapi import Request, HTTPException, Depends
from sqlalchemy.orm import Session
from backend.models import get_db
from backend.models.user import User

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
