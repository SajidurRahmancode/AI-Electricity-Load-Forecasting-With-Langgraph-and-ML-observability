"""Admin user management views.

All routes in this module are gated by ``require_admin_page_access()`` which
checks the user's email against the ``ADMIN_EMAILS`` env-var list.
"""

from flask import Blueprint, request, redirect, url_for, flash, session
from backend.models import db, User
from backend.views.forms import AddUserForm, EditUserForm
from backend.helpers.auth_helpers import is_admin_user
import logging

admin_bp = Blueprint('admin', __name__)
logger = logging.getLogger(__name__)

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

@admin_bp.route('/add_user', methods=['POST'])
def add_user():
    """``POST /admin/add_user`` — create a new user (admin-only).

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

@admin_bp.route('/edit_user/<int:user_id>', methods=['POST'])
def edit_user(user_id):
    """``POST /admin/edit_user/<id>`` — update an existing user (admin-only).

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

@admin_bp.route('/delete_user/<int:user_id>', methods=['POST'])
def delete_user(user_id):
    """``POST /admin/delete_user/<id>`` — permanently delete a user (admin-only).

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
