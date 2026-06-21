# Frontend - Jinja2 Templates

This directory contains the frontend components for the FastAPI authentication app using Jinja2 templates instead of React.

## Directory Structure

```
frontend/
├── templates/                    # Jinja2 HTML templates
│   ├── base.html                # Base template with navigation and layout
│   ├── login.html               # User login page
│   ├── signup.html              # User registration page
│   ├── dashboard.html           # User management dashboard
│   ├── forecast_dashboard.html  # Electricity forecast & health dashboard
│   └── profile.html             # User profile editing page
└── static/                      # Static assets (CSS, JS, images)
    ├── css/
    │   └── main.css             # Custom styles for authentication and UI
    └── js/
        ├── main.js              # Client-side JavaScript for forms and interactions
        └── forecast.js          # Forecast form, result rendering, health card, hourly chart
```

## Features

- **Server-side rendering** with Jinja2 templates
- **Bootstrap 5** for responsive design and components
- **Standard HTML Forms** for form handling
- **Font Awesome** icons for UI elements
- **Custom CSS** for authentication forms and dashboard styling
- **JavaScript enhancements** for form validation and user interactions

## Template Features

### Base Template (base.html)
- Responsive navigation bar with user authentication state
- Flash message display system
- Bootstrap 5 and Font Awesome integration
- Mobile-responsive design

### Authentication Templates
- **Login**: Username/email login with remember me option
- **Signup**: User registration with password confirmation and terms agreement
- **Profile**: Account editing with password change functionality

### Dashboard Template
- User statistics and overview
- User management table with CRUD operations
- Modal forms for adding and editing users
- Account information sidebar

### Forecast Dashboard Template
- Electricity load prediction form (location, horizon, weather parameters)
- All forecasts use LangGraph orchestration with request-level `trace_id` metadata
- Hourly prediction chart and result cards with model metrics (R2, MAPE, MAE)
- Error and status indicators for forecast outcomes and data quality
- Forecast Health card with business metrics, alert flags, and historical snapshots

## Technology Stack

- **Backend**: FastAPI with Jinja2 templating
- **Frontend**: Bootstrap 5, Font Awesome, Custom CSS/JS
- **Forms**: Standard HTML Forms
- **Database**: MySQL with SQLAlchemy ORM
- **Session Management**: FastAPI sessions (Starlette SessionMiddleware) for authentication state

## Migration from React

This frontend replaces the previous React.js single-page application with server-side rendered Jinja2 templates, providing:

- Faster initial page loads
- Better SEO capabilities
- Simplified development workflow
- No client-side build process required
- Direct integration with FastAPI backend
