from fastapi import APIRouter
from app.backend.controllers.auth_controller import router as auth_router
from app.backend.controllers.user_controller import router as user_router
from app.backend.controllers.electricity_controller import router as electricity_router
from app.backend.controllers.scraper_controller import router as scraper_router

api = APIRouter()
api.include_router(user_router)
api.include_router(electricity_router)
api.include_router(scraper_router)

# We can group these under different prefixes in app.py if needed, 
# but auth_router is handled separately.
