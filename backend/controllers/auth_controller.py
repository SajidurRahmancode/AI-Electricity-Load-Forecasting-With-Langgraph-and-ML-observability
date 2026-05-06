"""Session-based auth views (HTML pages).

Kept for POC: login, signup, logout, dashboard, forecasts.
- Login: username/email + password, with "Remember Me" option.
- Signup: username, email, password (with validation).
- Dashboard: shows user info; admins see all users.""" 

from flask import Blueprint, request, render_template, redirect, url_for, flash, session
from backend.models import db, User
from backend.views.forms import LoginForm, SignupForm
from backend.helpers.auth_helpers import is_admin_user
import logging
import re

auth_bp = Blueprint('auth', __name__)
logger = logging.getLogger(__name__)


@auth_bp.after_request
def no_cache_auth_pages(response):
    """Disable browser caching on auth HTML pages."""
    if request.endpoint and request.endpoint.startswith('auth.') and response.content_type and 'text/html' in response.content_type: 
        # Ensure auth pages are not cached by browsers
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        # For HTTP/1.0 backward compatibility
        response.headers['Pragma'] = 'no-cache'

    return response


def validate_password(password):
    """Validate password: ≥6 chars, at least one letter and one digit."""
    if len(password) < 6:
        return False, "Password must be at least 6 characters long"
    if not re.search(r'[A-Za-z]', password):
        return False, "Password must contain at least one letter"
    if not re.search(r'\d', password):
        return False, "Password must contain at least one number"
    return True, "Valid password"


def is_logged_in():
    return 'user_id' in session


def get_current_user():
    if is_logged_in():
        return db.session.get(User, session['user_id'])
    return None


@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    if is_logged_in():
        return redirect(url_for('auth.dashboard'))

    form = LoginForm()
    if form.validate_on_submit():
        username_or_email = form.username_or_email.data.strip()
        password = form.password.data

        user = User.query.filter(
            (User.username == username_or_email) |
            (User.email == username_or_email)
        ).first()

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

    form = SignupForm()
    if form.validate_on_submit():
        if User.query.filter_by(username=form.username.data).first():
            flash('Username already exists.', 'error')
            return render_template('signup.html', form=form)

        if User.query.filter_by(email=form.email.data).first():
            flash('Email already registered.', 'error')
            return render_template('signup.html', form=form)

        try:
            new_user = User(username=form.username.data, email=form.email.data)
            new_user.set_password(form.password.data)
            db.session.add(new_user)
            db.session.commit()
            session['user_id'] = new_user.id
            flash('Account created successfully! Welcome!', 'success')
            return redirect(url_for('auth.dashboard'))
        except Exception as e:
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

    # Admins see all users; regular users see only themselves
    if is_admin_user(current_user):
        users = User.query.all()
    else:
        users = [current_user]

    return render_template('dashboard.html',
                           current_user=current_user,
                           users=users,
                           total_users=len(users),
                           active_sessions=len([u for u in users if u.is_active]))


@auth_bp.route('/forecasts')
def forecasts_dashboard():
    if not is_logged_in():
        return redirect(url_for('auth.login'))

    current_user = get_current_user()
    if not current_user:
        session.clear()
        return redirect(url_for('auth.login'))

    return render_template('forecast_dashboard.html', current_user=current_user)


@auth_bp.route('/logout')
def logout():
    user_id = session.get('user_id')
    session.clear()
    logger.info("Logout user_id=%s", user_id)
    flash('You have been logged out successfully.', 'info')
    return redirect(url_for('auth.login'))