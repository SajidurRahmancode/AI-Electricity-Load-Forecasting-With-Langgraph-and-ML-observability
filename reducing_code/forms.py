"""WTForms form classes for POC auth pages.

Removed: ProfileForm, AddUserForm, EditUserForm (admin/profile features removed).
Kept: LoginForm, SignupForm.
"""

from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, EmailField, BooleanField, SubmitField
from wtforms.validators import DataRequired, Length, Email, EqualTo, Optional


class LoginForm(FlaskForm):
    """Login form: username/email, password, remember-me."""

    username_or_email = StringField(
        'Username or Email',
        validators=[DataRequired(), Length(min=3, max=80)],
        render_kw={'placeholder': 'Enter your username or email'}
    )
    password = PasswordField(
        'Password',
        validators=[DataRequired()],
        render_kw={'placeholder': 'Enter your password'}
    )
    remember_me = BooleanField('Remember Me')
    submit = SubmitField('Sign In')


class SignupForm(FlaskForm):
    """Registration form."""

    username = StringField(
        'Username',
        validators=[DataRequired(), Length(min=3, max=20)],
        render_kw={'placeholder': 'Choose a unique username'}
    )
    email = EmailField(
        'Email Address',
        validators=[DataRequired(), Email()],
        render_kw={'placeholder': 'Enter your email address'}
    )
    password = PasswordField(
        'Password',
        validators=[DataRequired(), Length(min=6)],
        render_kw={'placeholder': 'Create a strong password'}
    )
    confirm_password = PasswordField(
        'Confirm Password',
        validators=[DataRequired(), EqualTo('password', message='Passwords must match')],
        render_kw={'placeholder': 'Confirm your password'}
    )
    agree_terms = BooleanField(
        'I agree to the Terms of Service and Privacy Policy',
        validators=[DataRequired()]
    )
    submit = SubmitField('Create Account')
