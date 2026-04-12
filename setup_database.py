"""
Database setup script for MySQL/XAMPP
Run this script to create the database and tables
"""

import pymysql
import os
from dotenv import load_dotenv

load_dotenv()

# Database configuration
DB_HOST = os.getenv('DB_HOST', 'localhost')
DB_PORT = int(os.getenv('DB_PORT', '3306'))
DB_NAME = os.getenv('DB_NAME', 'flask_react_app')
DB_USER = os.getenv('DB_USER', 'root')
DB_PASSWORD = os.getenv('DB_PASSWORD', '')

def create_database():
    """Create the database if it doesn't exist"""
    try:
        # Connect to MySQL server (without specifying database)
        connection = pymysql.connect(
            host=DB_HOST,
            port=DB_PORT,
            user=DB_USER,
            password=DB_PASSWORD
        )
        
        cursor = connection.cursor()
        
        # Create database if it doesn't exist
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_NAME} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        
        print(f"✅ Database '{DB_NAME}' created successfully or already exists")
        
        cursor.close()
        connection.close()
        
        return True
        
    except Exception as e:
        print(f"❌ Error creating database: {e}")
        return False

def test_connection():
    """Test the database connection"""
    try:
        connection = pymysql.connect(
            host=DB_HOST,
            port=DB_PORT,
            user=DB_USER,
            password=DB_PASSWORD,
            database=DB_NAME
        )
        
        cursor = connection.cursor()
        cursor.execute("SELECT VERSION()")
        version = cursor.fetchone()
        
        print(f"✅ Successfully connected to MySQL")
        print(f"📊 MySQL Version: {version[0]}")
        print(f"🏠 Host: {DB_HOST}:{DB_PORT}")
        print(f"💾 Database: {DB_NAME}")
        print(f"👤 User: {DB_USER}")
        
        cursor.close()
        connection.close()
        
        return True
        
    except Exception as e:
        print(f"❌ Error connecting to database: {e}")
        print("\n🔧 Troubleshooting:")
        print("1. Make sure XAMPP is running")
        print("2. Check MySQL service is started in XAMPP Control Panel")
        print("3. Verify database credentials in .env file")
        print("4. Ensure MySQL port 3306 is not blocked")
        return False

if __name__ == "__main__":
    print("🚀 Setting up MySQL database for Flask React App...")
    print("=" * 50)
    
    # Create database
    if create_database():
        # Test connection
        if test_connection():
            print("\n✅ Database setup completed successfully!")
            print("🔥 You can now run 'python app.py' to start your Flask app")
        else:
            print("\n❌ Database setup failed - connection test failed")
    else:
        print("\n❌ Database setup failed - could not create database")