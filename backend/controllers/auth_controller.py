# We handle all our frontend HTML authentication views here—including user login,
# signup, logout, and rendering the main user and forecasting dashboards.
import logging
from flask import Blueprint, request, render_template, redirect, url_for, flash, session
from backend.views.forms import LoginForm, SignupForm
from backend.infrastructure.auth_guard import page_login_required
from backend.services.auth_service import AuthService

auth_bp = Blueprint('auth', __name__)
logger = logging.getLogger(__name__)

#after request hook to disable browser caching on auth HTML pages,
#after logout, the user cannot press “Back” and see a cached dashboard.
@auth_bp.after_request
def no_cache_auth_pages(response):
    # Prevents browsers from caching sensitive account pages so logged-out users can't press 'Back' to view them.
    is_auth_page = request.endpoint and request.endpoint.startswith('auth.')
    is_html = response.content_type and 'text/html' in response.content_type
    if is_auth_page and is_html:
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
    return response


def is_logged_in():
    # check if user is logged in
    return 'user_id' in session



@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    if is_logged_in():
        return redirect(url_for('auth.dashboard'))
    # handle login form submission
    form = LoginForm(request.form)
    if request.method == 'POST' and form.validate():
        # strip whitespace from username/email input
        username_or_email = form.username_or_email.data.strip()
        password = form.password.data
        
        success, user, err_msg, err_code = AuthService.authenticate_user(username_or_email, password)
        if success and user:
            session['user_id'] = user.id
            session.permanent = form.remember_me.data
            flash('Login successful!', 'success')
            return redirect(url_for('auth.dashboard'))
        else:
            flash(err_msg or 'Invalid username/email or password.', 'error')
    elif request.method == 'POST':
        flash('Please check your form data and try again.', 'error')

    return render_template('login.html', form=form)


@auth_bp.route('/signup', methods=['GET', 'POST'])
def signup():
    if is_logged_in():
        return redirect(url_for('auth.dashboard'))

    form = SignupForm(request.form)
    if request.method == 'POST' and form.validate():
        success, new_user, err_msg, err_code = AuthService.register_user(
            username=form.username.data,
            email=form.email.data,
            password=form.password.data
        )
        if success and new_user:
            session['user_id'] = new_user.id
            flash('Account created successfully! Welcome!', 'success')
            return redirect(url_for('auth.dashboard'))
        else:
            flash(err_msg or 'Error creating account. Please try again.', 'error')
    elif request.method == 'POST':
        flash('Please check your form data and try again.', 'error')

    return render_template('signup.html', form=form)


@auth_bp.route('/dashboard')
@page_login_required
def dashboard(current_user):
    return render_template('dashboard.html', current_user=current_user)


@auth_bp.route('/forecasts')
@page_login_required
def forecasts_dashboard(current_user):
    return render_template('forecast_dashboard.html', current_user=current_user)


@auth_bp.route('/observability')
@page_login_required
def observability_dashboard(current_user):
    return render_template('observability_dashboard.html', current_user=current_user)


@auth_bp.route('/logout')
def logout():
    user_id = session.get('user_id')
    session.clear()
    logger.info('Logout user_id=%s', user_id)
    flash('You have been logged out successfully.', 'info')
    return redirect(url_for('auth.login'))