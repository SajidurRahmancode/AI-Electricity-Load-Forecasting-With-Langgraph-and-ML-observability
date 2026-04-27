"""Session-based auth views and admin user management (HTML pages).

All routes in this module use Flask server-side sessions (not JWT).  Templates
are rendered via WTForms form classes defined in ``backend.views.forms``.  Admin
endpoints are gated by ``require_admin_page_access()`` which checks the user's
email against the ``ADMIN_EMAILS`` env-var list.
"""

from flask import Blueprint, request, jsonify, render_template, redirect, url_for, flash, session
from backend.models import db, User
from backend.views.forms import LoginForm, SignupForm, ProfileForm, AddUserForm, EditUserForm
from backend.extensions import csrf
from backend.helpers.auth_helpers import is_admin_user
import logging
import re

auth_bp = Blueprint('auth', __name__)
logger = logging.getLogger(__name__)


@auth_bp.after_request
def no_cache_auth_pages(response):
    """Disable browser caching on auth HTML pages to prevent stale session state."""
    if request.endpoint and request.endpoint.startswith('auth.') and response.content_type and 'text/html' in response.content_type:
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
    return response

def validate_email(email):
    """Return True if *email* matches a basic RFC-style local@domain pattern."""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

def validate_password(password):
    """Validate password strength: ≥6 chars, at least one letter and one digit.

    Returns:
        tuple[bool, str]: (is_valid, human-readable message).
    """
    if len(password) < 6:
        return False, "Password must be at least 6 characters long"
    if not re.search(r'[A-Za-z]', password):
        return False, "Password must contain at least one letter"
    if not re.search(r'\d', password):
        return False, "Password must contain at least one number"
    return True, "Valid password"

def is_logged_in():
    """Return True when the Flask session contains a user_id."""
    return 'user_id' in session

def get_current_user():
    """Load the User from the session, or None if not logged in."""
    if is_logged_in():
        return db.session.get(User, session['user_id'])
    return None


def require_admin_page_access():
    """Gate for admin-only HTML pages.

    Returns:
        A redirect Response to the dashboard with an error flash if the
        current session user is not an admin, or ``None`` to allow access.
    """
    current_user = get_current_user()
    if not is_admin_user(current_user):
        flash('Admin privileges are required for this action.', 'error')
        return redirect(url_for('auth.dashboard'))
    return None

# ---------------------------------------------------------------------------
# Template routes — each handler renders/processes a WTForms form and returns
# an HTML page or a redirect.
# ---------------------------------------------------------------------------

@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    """``GET /auth/login``  — render login form.
    ``POST /auth/login`` — validate credentials, set session, redirect to dashboard.

    Already-authenticated users are redirected to the dashboard immediately.
    On POST, looks up the user by username **or** email, verifies the password
    hash, checks ``is_active``, then stores ``user_id`` in the Flask session.
    ``remember_me`` controls ``session.permanent`` (7-day lifetime).
    """
    if is_logged_in():
        logger.debug("Login page hit while already authenticated; redirecting user_id=%s", session.get('user_id'))
        return redirect(url_for('auth.dashboard'))
    
    form = LoginForm()
    if form.validate_on_submit():
        username_or_email = form.username_or_email.data.strip()
        password = form.password.data

        logger.info(
            "Login attempt identifier=%s ip=%s",
            username_or_email,
            request.remote_addr,
        )

        # Lookup by username OR email — allows either as the login identifier
        user = User.query.filter(
            (User.username == username_or_email) |
            (User.email == username_or_email)
        ).first()

        if user and user.check_password(password):
            if user.is_active:
                # Persist user identity in server-side session
                session['user_id'] = user.id
                # permanent=True keeps the cookie for PERMANENT_SESSION_LIFETIME (7 days)
                session.permanent = form.remember_me.data
                logger.info(
                    "Login success user_id=%s email=%s ip=%s",
                    user.id,
                    user.email,
                    request.remote_addr,
                )
                flash('Login successful!', 'success')
                return redirect(url_for('auth.dashboard'))
            else:
                logger.warning(
                    "Login for deactivated account user_id=%s email=%s ip=%s",
                    user.id,
                    user.email,
                    request.remote_addr,
                )
                flash('Account is deactivated.', 'error')
        else:
            logger.warning(
                "Login failed identifier=%s ip=%s",
                username_or_email,
                request.remote_addr,
            )
            flash('Invalid username/email or password.', 'error')
    else:
        if request.method == 'POST':
            logger.warning("Login form validation failed ip=%s errors=%s", request.remote_addr, form.errors)
            flash('Please check your form data and try again.', 'error')

    return render_template('login.html', form=form)

@auth_bp.route('/signup', methods=['GET', 'POST'])
def signup():
    """``GET /auth/signup``  — render registration form.
    ``POST /auth/signup`` — create account, auto-login, redirect to dashboard.

    Validates username/email uniqueness *before* inserting to avoid
    IntegrityError.  On success the new user is immediately logged in
    via ``session['user_id']``.  On DB failure the transaction is rolled back
    and a flash error is shown.
    """
    if is_logged_in():
        return redirect(url_for('auth.dashboard'))
    
    form = SignupForm()
    
    if form.validate_on_submit():
        # Check uniqueness before INSERT to give a friendly flash instead of IntegrityError
        if User.query.filter_by(username=form.username.data).first():
            flash('Username already exists. Please choose a different one.', 'error')
            return render_template('signup.html', form=form)

        if User.query.filter_by(email=form.email.data).first():
            flash('Email already registered. Please use a different email address.', 'error')
            return render_template('signup.html', form=form)

        try:
            new_user = User(
                username=form.username.data,
                email=form.email.data
            )
            new_user.set_password(form.password.data)  # bcrypt hash

            db.session.add(new_user)
            db.session.commit()

            logger.info("Signup success user_id=%s email=%s", new_user.id, new_user.email)
            # Auto-login: skip a separate login step after registration
            session['user_id'] = new_user.id
            flash('Account created successfully! Welcome!', 'success')
            return redirect(url_for('auth.dashboard'))

        except Exception as e:
            db.session.rollback()
            logger.error("Signup DB error: %s", e, exc_info=True)
            flash('Error creating account. Please try again.', 'error')
    else:
        if request.method == 'POST':
            flash('Please check your form data and try again.', 'error')
            logger.debug("Signup form validation errors: %s", form.errors)
    
    return render_template('signup.html', form=form)

@auth_bp.route('/dashboard')
def dashboard():
    """``GET /auth/dashboard`` — main dashboard (session-protected).

    Requires an active session.  Admins see all users; regular users see only
    themselves.  Template receives ``current_user``, ``users``, ``total_users``,
    and ``active_sessions`` counts.
    """
    if not is_logged_in():
        return redirect(url_for('auth.login'))
    
    current_user = get_current_user()
    if not current_user:
        session.clear()
        return redirect(url_for('auth.login'))
    
    # Admin gate: admins see the full user table; regular users only themselves
    if is_admin_user(current_user):
        users = User.query.all()
    else:
        users = [current_user]

    # Summary stats passed to the dashboard template
    total_users = len(users)
    active_sessions = len([u for u in users if u.is_active])
    
    return render_template('dashboard.html', 
                         current_user=current_user,
                         users=users,
                         total_users=total_users,
                         active_sessions=active_sessions)

@auth_bp.route('/forecasts')
def forecasts_dashboard():
    """``GET /auth/forecasts`` — AI electricity load forecasts dashboard (session-protected).

    Renders the interactive forecast UI where authenticated users can submit
    prediction requests and view results.  Unauthenticated visitors are
    redirected to the login page.
    """
    if not is_logged_in():
        return redirect(url_for('auth.login'))

    current_user = get_current_user()
    if not current_user:
        session.clear()
        return redirect(url_for('auth.login'))

    return render_template('forecast_dashboard.html', current_user=current_user)

@auth_bp.route('/profile', methods=['GET', 'POST'])
def profile():
    """``GET /auth/profile``  — render profile form pre-filled with current data.
    ``POST /auth/profile`` — update username/email and optionally change password.

    Username and email uniqueness are checked manually before committing.
    Password change requires the current password to be verified first
    (enforced by both the WTForms validator and an explicit ``check_password``
    call here).  On DB error the transaction is rolled back.
    """
    if not is_logged_in():
        return redirect(url_for('auth.login'))
    
    current_user = get_current_user()
    if not current_user:
        session.clear()
        return redirect(url_for('auth.login'))
    
    form = ProfileForm(obj=current_user)
    
    if form.validate_on_submit():
        # Only check uniqueness when the value actually changed
        if form.username.data != current_user.username:
            if User.query.filter_by(username=form.username.data).first():
                flash('Username already exists. Please choose a different one.', 'error')
                return render_template('profile.html', form=form, current_user=current_user)

        if form.email.data != current_user.email:
            if User.query.filter_by(email=form.email.data).first():
                flash('Email already registered. Please use a different email address.', 'error')
                return render_template('profile.html', form=form, current_user=current_user)

        try:
            current_user.username = form.username.data
            current_user.email = form.email.data

            # Password change is optional — only processed when new_password is non-empty
            if form.new_password.data:
                if current_user.check_password(form.current_password.data):
                    current_user.set_password(form.new_password.data)
                else:
                    flash('Current password is incorrect.', 'error')
                    return render_template('profile.html', form=form, current_user=current_user)
            
            db.session.commit()
            flash('Profile updated successfully!', 'success')
            return redirect(url_for('auth.profile'))
            
        except Exception as e:
            db.session.rollback()
            flash('Error updating profile. Please try again.', 'error')
    
    return render_template('profile.html', form=form, current_user=current_user)

@auth_bp.route('/add_user', methods=['POST'])
def add_user():
    """``POST /auth/add_user`` — create a new user (admin-only).

    Gated by ``require_admin_page_access()``.  Validates unique username/email,
    hashes the password, inserts the User row, and redirects back to the
    dashboard.  On duplicate or DB error the transaction is rolled back and a
    flash message is shown.
    """
    if not is_logged_in():
        return redirect(url_for('auth.login'))

    admin_gate = require_admin_page_access()
    if admin_gate is not None:
        return admin_gate
    
    form = AddUserForm()
    if form.validate_on_submit():
        # Manual validation for unique username and email
        if User.query.filter_by(username=form.username.data).first():
            flash('Username already exists. Please choose a different one.', 'error')
            return redirect(url_for('auth.dashboard'))
        
        if User.query.filter_by(email=form.email.data).first():
            flash('Email already registered. Please use a different email address.', 'error')
            return redirect(url_for('auth.dashboard'))
        
        try:
            new_user = User(
                username=form.username.data,
                email=form.email.data
            )
            new_user.set_password(form.password.data)
            
            db.session.add(new_user)
            db.session.commit()
            logger.info("Admin add_user success user_id=%s username=%s", new_user.id, new_user.username)
            flash(f'User "{new_user.username}" added successfully!', 'success')

        except Exception as e:
            db.session.rollback()
            logger.error("Admin add_user DB error: %s", e, exc_info=True)
            flash('Error adding user. Please try again.', 'error')
    else:
        for field, errors in form.errors.items():
            for error in errors:
                flash(f'{field}: {error}', 'error')
    
    return redirect(url_for('auth.dashboard'))

@auth_bp.route('/edit_user/<int:user_id>', methods=['POST'])
def edit_user(user_id):
    """``POST /auth/edit_user/<id>`` — update an existing user (admin-only).

    Gated by ``require_admin_page_access()``.  Fetches the target user via
    ``get_or_404``, validates uniqueness of changed username/email, updates
    fields, and optionally re-hashes the password if a new one is provided.
    Redirects to the dashboard with a success or error flash.
    """
    if not is_logged_in():
        return redirect(url_for('auth.login'))

    admin_gate = require_admin_page_access()
    if admin_gate is not None:
        return admin_gate
    
    user = User.query.get_or_404(user_id)
    form = EditUserForm()
    
    if form.validate_on_submit():
        # Manual validation for unique username and email
        if form.username.data != user.username:
            if User.query.filter_by(username=form.username.data).first():
                flash('Username already exists. Please choose a different one.', 'error')
                return redirect(url_for('auth.dashboard'))
        
        if form.email.data != user.email:
            if User.query.filter_by(email=form.email.data).first():
                flash('Email already registered. Please use a different email address.', 'error')
                return redirect(url_for('auth.dashboard'))
        
        try:
            user.username = form.username.data
            user.email = form.email.data
            
            if form.password.data:
                user.set_password(form.password.data)
            
            db.session.commit()
            logger.info("Admin edit_user success user_id=%s", user_id)
            flash(f'User "{user.username}" updated successfully!', 'success')

        except Exception as e:
            db.session.rollback()
            logger.error("Admin edit_user DB error user_id=%s: %s", user_id, e, exc_info=True)
            flash('Error updating user. Please try again.', 'error')
    else:
        for field, errors in form.errors.items():
            for error in errors:
                flash(f'{field}: {error}', 'error')
    
    return redirect(url_for('auth.dashboard'))

@auth_bp.route('/delete_user/<int:user_id>', methods=['POST'])
def delete_user(user_id):
    """``POST /auth/delete_user/<id>`` — permanently delete a user (admin-only).

    Gated by ``require_admin_page_access()``.  Prevents self-deletion (admins
    must use the separate ``/delete_account`` flow for their own account).
    On DB error the transaction is rolled back and a flash message is shown.
    """
    if not is_logged_in():
        return redirect(url_for('auth.login'))

    admin_gate = require_admin_page_access()
    if admin_gate is not None:
        return admin_gate
    
    # Prevent admin self-deletion through this endpoint; use /delete_account instead
    current_user = get_current_user()
    if current_user and current_user.id == user_id:
        flash('You cannot delete your own account from here.', 'error')
        return redirect(url_for('auth.dashboard'))
    
    user = User.query.get_or_404(user_id)
    username = user.username
    
    try:
        db.session.delete(user)
        db.session.commit()
        logger.info("Admin delete_user success user_id=%s username=%s", user_id, username)
        flash(f'User "{username}" deleted successfully!', 'success')
    except Exception as e:
        db.session.rollback()
        logger.error("Admin delete_user DB error user_id=%s: %s", user_id, e, exc_info=True)
        flash('Error deleting user. Please try again.', 'error')
    
    return redirect(url_for('auth.dashboard'))

@auth_bp.route('/delete_account', methods=['POST'])
def delete_account():
    """``POST /auth/delete_account`` — self-service account deletion.

    Requires the user to confirm their password via the form body field
    ``password``.  On success the User row is removed, the session is cleared,
    and the user is redirected to the login page.  Failed password verification
    redirects back to the profile page with an error flash.
    """
    if not is_logged_in():
        return redirect(url_for('auth.login'))
    
    current_user = get_current_user()
    if not current_user:
        return redirect(url_for('auth.login'))
    
    # Confirmation password comes from a raw form field, not a WTForms object
    password = request.form.get('password')
    if not password or not current_user.check_password(password):
        logger.warning("delete_account failed password check user_id=%s", current_user.id)
        flash('Invalid password. Account deletion cancelled.', 'error')
        return redirect(url_for('auth.profile'))

    try:
        uid = current_user.id
        db.session.delete(current_user)
        db.session.commit()
        session.clear()  # wipe session after successful deletion
        logger.info("Account self-deleted user_id=%s", uid)
        flash('Your account has been deleted successfully.', 'info')
        return redirect(url_for('auth.login'))
    except Exception as e:
        db.session.rollback()
        logger.error("delete_account DB error user_id=%s: %s", current_user.id, e, exc_info=True)
        flash('Error deleting account. Please try again.', 'error')
        return redirect(url_for('auth.profile'))

@auth_bp.route('/logout')
def logout():
    """``GET /auth/logout`` — clear the session and redirect to login.

    Wipes the entire Flask session (including ``user_id`` and any flash state)
    and redirects to the login page with a confirmation flash message.
    """
    user_id = session.get('user_id')
    session.clear()
    logger.info("Logout user_id=%s", user_id)
    flash('You have been logged out successfully.', 'info')
    return redirect(url_for('auth.login'))

