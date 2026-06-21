# We handle all our frontend HTML authentication views here—including user login,
# signup, logout, and rendering the main user and forecasting dashboards.
import logging
from fastapi import APIRouter, Request, Depends, Form
from fastapi.responses import RedirectResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from werkzeug.datastructures import MultiDict

from app.backend.infrastructure.auth_guard import page_login_required
from app.backend.services.auth_service import AuthService
from app.backend.models import get_db
from app.backend.models.user import User
from app.backend.views.forms import LoginForm, SignupForm

router = APIRouter()
logger = logging.getLogger(__name__)

# Note: Jinja2Templates configuration should ideally happen at the app level, 
# but for local usage within this router:
templates = Jinja2Templates(directory="app/frontend/templates")

def is_logged_in(request: Request) -> bool:
    return 'user_id' in request.session

def get_flashed_messages(request: Request):
    # Retrieve and clear flash messages from session
    if 'flashes' in request.session:
        flashes = request.session.pop('flashes')
        return flashes
    return []

def flash(request: Request, message: str, category: str = "info"):
    # Add a flash message to the session
    if 'flashes' not in request.session:
        request.session['flashes'] = []
    request.session['flashes'].append({"category": category, "message": message})


@router.get('/login', response_class=HTMLResponse)
async def login_get(request: Request):
    if is_logged_in(request):
        return RedirectResponse(url="/auth/dashboard", status_code=303)
    form = LoginForm()
    return templates.TemplateResponse(request=request, name="login.html", context={"form": form, "get_flashed_messages": lambda: get_flashed_messages(request)})

@router.post('/login', response_class=HTMLResponse)
def login_post(
    request: Request, 
    db: Session = Depends(get_db),
    username_or_email: str = Form(...),
    password: str = Form(...),
    remember_me: bool = Form(False)
):
    if is_logged_in(request):
        return RedirectResponse(url="/auth/dashboard", status_code=303)

    form_data = {
        'username_or_email': username_or_email,
        'password': password,
    }
    if remember_me:
        form_data['remember_me'] = 'y'

    form = LoginForm(MultiDict(form_data))
    if not form.validate():
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={"form": form, "get_flashed_messages": lambda: get_flashed_messages(request)},
        )

    username_or_email = form.username_or_email.data.strip()
    password = form.password.data
    
    success, user, err_msg, err_code = AuthService.authenticate_user(db, username_or_email, password)
    if success and user:
        request.session['user_id'] = user.id
        # In a real app with Starlette session middleware, permanent session max_age can be set globally
        flash(request, 'Login successful!', 'success')
        return RedirectResponse(url="/auth/dashboard", status_code=303)
    else:
        flash(request, err_msg or 'Invalid username/email or password.', 'error')

    return templates.TemplateResponse(request=request, name="login.html", context={"form": form, "get_flashed_messages": lambda: get_flashed_messages(request)})


@router.get('/signup', response_class=HTMLResponse)
async def signup_get(request: Request):
    if is_logged_in(request):
        return RedirectResponse(url="/auth/dashboard", status_code=303)
    form = SignupForm()
    return templates.TemplateResponse(request=request, name="signup.html", context={"form": form, "get_flashed_messages": lambda: get_flashed_messages(request)})


@router.post('/signup', response_class=HTMLResponse)
def signup_post(
    request: Request, 
    db: Session = Depends(get_db),
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    confirm_password: str = Form(...),
    agree_terms: bool = Form(False),
):
    if is_logged_in(request):
        return RedirectResponse(url="/auth/dashboard", status_code=303)

    form_data = {
        'username': username,
        'email': email,
        'password': password,
        'confirm_password': confirm_password,
    }
    if agree_terms:
        form_data['agree_terms'] = 'y'

    form = SignupForm(MultiDict(form_data))
    if not form.validate():
        return templates.TemplateResponse(
            request=request,
            name="signup.html",
            context={"form": form, "get_flashed_messages": lambda: get_flashed_messages(request)},
        )

    success, new_user, err_msg, err_code = AuthService.register_user(
        db=db,
        username=form.username.data,
        email=form.email.data,
        password=form.password.data
    )
    if success and new_user:
        request.session['user_id'] = new_user.id
        flash(request, 'Account created successfully! Welcome!', 'success')
        return RedirectResponse(url="/auth/dashboard", status_code=303)
    else:
        flash(request, err_msg or 'Error creating account. Please try again.', 'error')

    return templates.TemplateResponse(request=request, name="signup.html", context={"form": form, "get_flashed_messages": lambda: get_flashed_messages(request)})


@router.get('/dashboard', response_class=HTMLResponse)
# The main user dashboard, protected by our page_login_required dependency to ensure only authenticated users can access it.
async def dashboard(request: Request, current_user: User = Depends(page_login_required)):
    response = templates.TemplateResponse(request=request, name="dashboard.html", context={"current_user": current_user, "get_flashed_messages": lambda: get_flashed_messages(request)})
    # Disable cache for auth pages
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    return response


@router.get('/forecasts', response_class=HTMLResponse)
# The forecasting dashboard, also protected by page_login_required to ensure only logged-in users can access it.
async def forecasts_dashboard(request: Request, current_user: User = Depends(page_login_required)):
    response = templates.TemplateResponse(request=request, name="forecast_dashboard.html", context={"current_user": current_user, "get_flashed_messages": lambda: get_flashed_messages(request)})
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    return response


@router.get('/observability', response_class=HTMLResponse)
# The observability dashboard, also protected by page_login_required to ensure only logged-in users can access it.
async def observability_dashboard(request: Request, current_user: User = Depends(page_login_required)):
    response = templates.TemplateResponse(request=request, name="observability_dashboard.html", context={"current_user": current_user, "get_flashed_messages": lambda: get_flashed_messages(request)})
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    return response


@router.get('/logout')
# Logs the user out by clearing their session and redirecting them to the login page with a flash message confirming the logout.
async def logout(request: Request):
    user_id = request.session.get('user_id')
    request.session.clear()
    logger.info('Logout user_id=%s', user_id)
    flash(request, 'You have been logged out successfully.', 'info')
    return RedirectResponse(url="/auth/login", status_code=303)