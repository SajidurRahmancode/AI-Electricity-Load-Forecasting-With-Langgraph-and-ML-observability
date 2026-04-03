from flask_wtf.csrf import CSRFProtect

# Shared CSRF extension used by app bootstrap and route decorators.
csrf = CSRFProtect()
