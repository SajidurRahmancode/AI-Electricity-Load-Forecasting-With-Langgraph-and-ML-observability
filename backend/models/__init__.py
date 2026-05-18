# We set up our core SQLAlchemy database instance here, keeping our connection pool centralized.
# This file is used to initialize the SQLAlchemy instance and can be imported by other modules in the application to access the database functionality. 
# By centralizing the database instance here, we can ensure that all parts of the application use the same database connection and configuration, 
# making it easier to manage and maintain the database interactions throughout the application.
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()
