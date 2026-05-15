"""Session-based auth views (HTML pages).
login, signup, logout, dashboard, forecasts.
- Login: username/email + password, with "Remember Me" option.
- Signup: username, email, password (with validation).
- Dashboard: shows user info."""
from flask import Blueprint, request, render_template, redirect, url_for, flash, session
from backend.models import db, User
from backend.views.forms import LoginForm, SignupForm
import logging

auth_bp = Blueprint('auth', __name__)
logger = logging.getLogger(__name__)


@auth_bp.after_request
def no_cache_auth_pages(response):
    """Disable browser caching on auth HTML pages."""
    is_auth_page = request.endpoint and request.endpoint.startswith('auth.')
    is_html = response.content_type and 'text/html' in response.content_type
    if is_auth_page and is_html:
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
    return response


def is_logged_in():
    # check if user is logged in
    return 'user_id' in session


def get_current_user():
    # return user if logged in
    if is_logged_in():
        return db.session.get(User, session['user_id'])
    return None


@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    if is_logged_in():
        return redirect(url_for('auth.dashboard'))
    # handle login form submission
    form = LoginForm(request.form)
    if request.method == 'POST' and form.validate():
        username_or_email = form.username_or_email.data.strip()
        password = form.password.data
        # Check if username or email exists
        user = User.query.filter(
            (User.username == username_or_email) |
            (User.email == username_or_email)
        ).first()

        # Check if password is correct and user is active
        if user and user.check_password(password):
            if user.is_active:
                session['user_id'] = user.id
                session.permanent = form.remember_me.data
                flash('Login successful!', 'success')
                return redirect(url_for('auth.dashboard'))
            else:
                flash('Account is deactivated.', 'error')
        else:
            flash('Invalid username/email or password.', 'error')
    elif request.method == 'POST':
        flash('Please check your form data and try again.', 'error')

    return render_template('login.html', form=form)


@auth_bp.route('/signup', methods=['GET', 'POST'])
def signup():
    if is_logged_in():
        return redirect(url_for('auth.dashboard'))

    form = SignupForm(request.form)
    if request.method == 'POST' and form.validate():
        # Check if username or email already exists
        if User.query.filter_by(username=form.username.data).first():
            flash('Username already exists.', 'error')
            return render_template('signup.html', form=form)
        
        # Check if email already exists
        if User.query.filter_by(email=form.email.data).first():
            flash('Email already registered.', 'error')
            return render_template('signup.html', form=form)

        # create new user and login
        try:
            new_user = User(username=form.username.data, email=form.email.data)
            new_user.set_password(form.password.data)
            db.session.add(new_user)
            db.session.commit()
            session['user_id'] = new_user.id
            flash('Account created successfully! Welcome!', 'success')
            return redirect(url_for('auth.dashboard'))
        except Exception as e:
            #rollback and log the error
            db.session.rollback()
            logger.error("Signup DB error: %s", e, exc_info=True)
            flash('Error creating account. Please try again.', 'error')
    elif request.method == 'POST':
        flash('Please check your form data and try again.', 'error')

    return render_template('signup.html', form=form)


@auth_bp.route('/dashboard')
def dashboard():
    if not is_logged_in():
        return redirect(url_for('auth.login'))

    current_user = get_current_user()
    if not current_user:
        session.clear()
        return redirect(url_for('auth.login'))

    return render_template('dashboard.html', current_user=current_user)


@auth_bp.route('/forecasts')
def forecasts_dashboard():
    # redirect to forecast dashboard if logged in else redirect to login page
    if not is_logged_in():
        return redirect(url_for('auth.login'))

    current_user = get_current_user()
    if not current_user:
        # if no current user, clear the session and redirect to login
        session.clear()
        return redirect(url_for('auth.login'))

    return render_template('forecast_dashboard.html', current_user=current_user)


@auth_bp.route('/logout')
def logout():
    user_id = session.get('user_id')
    session.clear()
    logger.info('Logout user_id=%s', user_id)
    flash('You have been logged out successfully.', 'info')
    return redirect(url_for('auth.login'))