
import pymysql
import os
from dotenv import load_dotenv

load_dotenv()

# Database configuration
DB_HOST = os.getenv('DB_HOST', 'localhost')
DB_PORT = int(os.getenv('DB_PORT', '3306'))
DB_NAME = os.getenv('DB_NAME', 'electricity_load_db')
DB_USER = os.getenv('DB_USER', 'root')
DB_PASSWORD = os.getenv('DB_PASSWORD', '')

def create_database_if_not_exists():
    """Create the database if it doesn't exist"""
    connection = None
    try:
        # Connect to MySQL server without specifying database
        connection = pymysql.connect(
            host=DB_HOST,
            port=DB_PORT,
            user=DB_USER,
            password=DB_PASSWORD,
            charset='utf8mb4',
            cursorclass=pymysql.cursors.DictCursor #
            
            )
        
        with connection.cursor() as cursor:
            # Create database if it doesn't exist
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            print(f"✅ Database '{DB_NAME}' created or already exists")
            
        connection.commit()
        return True
        
    except Exception as e:
        print(f"❌ Error creating database: {e}")
        return False
    finally:
        if connection:
            connection.close()

def create_tables_if_not_exist():
    """Create application tables if they don't exist.

    Note: SQLAlchemy db.create_all() in app.py handles this automatically at
    startup. This function is a convenience fallback for cold-start or CI setups
    where the Flask app hasn't run yet.
    """
    connection = None
    try:
        connection = pymysql.connect(
            host=DB_HOST,
            port=DB_PORT,
            user=DB_USER,
            password=DB_PASSWORD,
            database=DB_NAME,
            charset='utf8mb4',
            cursorclass=pymysql.cursors.DictCursor
        )

        statements = [
            (
                "user",
                """
                CREATE TABLE IF NOT EXISTS `user` (
                    `id` INT AUTO_INCREMENT PRIMARY KEY,
                    `username` VARCHAR(80) NOT NULL UNIQUE,
                    `email` VARCHAR(120) NOT NULL UNIQUE,
                    `password_hash` VARCHAR(256) NOT NULL,
                    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP,
                    `is_active` BOOLEAN DEFAULT TRUE,
                    INDEX `idx_username` (`username`),
                    INDEX `idx_email` (`email`)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """,
            ),
            (
                "load_forecast",
                """
                CREATE TABLE IF NOT EXISTS `load_forecast` (
                    `id` INT AUTO_INCREMENT PRIMARY KEY,
                    `location` VARCHAR(100) NOT NULL,
                    `forecast_datetime` DATETIME NOT NULL,
                    `horizon_hours` INT NOT NULL DEFAULT 24,
                    `method` VARCHAR(64) NOT NULL,
                    `predicted_load_mw` DOUBLE NOT NULL,
                    `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    INDEX `idx_location` (`location`),
                    INDEX `idx_forecast_datetime` (`forecast_datetime`)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """,
            ),
            (
                "load_forecast_audit",
                """
                CREATE TABLE IF NOT EXISTS `load_forecast_audit` (
                    `id` INT AUTO_INCREMENT PRIMARY KEY,
                    `forecast_id` INT NOT NULL UNIQUE,
                    `region` VARCHAR(100) NOT NULL,
                    `model_path` VARCHAR(255),
                    `model_version` VARCHAR(64),
                    `features_hash` VARCHAR(64),
                    `request_fingerprint` VARCHAR(64),
                    `actor_type` VARCHAR(32) NOT NULL DEFAULT 'session_user',
                    `actor_id` INT,
                    `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (`forecast_id`) REFERENCES `load_forecast` (`id`) ON DELETE CASCADE,
                    INDEX `idx_region` (`region`),
                    INDEX `idx_features_hash` (`features_hash`),
                    INDEX `idx_request_fingerprint` (`request_fingerprint`)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """,
            ),
            (
                "jma_scraper_log",
                """
                CREATE TABLE IF NOT EXISTS `jma_scraper_log` (
                    `id` INT AUTO_INCREMENT PRIMARY KEY,
                    `prefecture` VARCHAR(64) NOT NULL,
                    `area_code` VARCHAR(16),
                    `temp_code` VARCHAR(16),
                    `scraped_at` DATETIME NOT NULL,
                    `report_datetime` VARCHAR(64),
                    `forecast_json` TEXT NOT NULL,
                    `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    INDEX `idx_prefecture` (`prefecture`),
                    INDEX `idx_scraped_at` (`scraped_at`)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """,
            ),
        ]

        with connection.cursor() as cursor:
            for table_name, ddl in statements:
                cursor.execute(ddl)
                print(f"✅ Table '{table_name}' created or already exists")

        connection.commit()
        return True

    except Exception as e:
        print(f"❌ Error creating tables: {e}")
        return False
    finally:
        if connection:
            connection.close()

def test_connection():
    """Test database connection and show info"""
    connection = None
    try:
        connection = pymysql.connect(
            host=DB_HOST,
            port=DB_PORT,
            user=DB_USER,
            password=DB_PASSWORD,
            database=DB_NAME,
            charset='utf8mb4',
            cursorclass=pymysql.cursors.DictCursor
        )
        
        with connection.cursor() as cursor:
            # Get MySQL version
            cursor.execute("SELECT VERSION() as version")
            version = cursor.fetchone()
            
            # Get table count
            cursor.execute(f"SELECT COUNT(*) as table_count FROM information_schema.tables WHERE table_schema = '{DB_NAME}'")
            table_info = cursor.fetchone()
            
            print(f"✅ Successfully connected to MySQL")
            print(f"📊 MySQL Version: {version['version']}")
            print(f"🏠 Host: {DB_HOST}:{DB_PORT}")
            print(f"💾 Database: {DB_NAME}")
            print(f"👤 User: {DB_USER}")
            print(f"📋 Tables in database: {table_info['table_count']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Database connection test failed: {e}")
        print("\n🔧 Troubleshooting:")
        print("1. Make sure XAMPP is running")
        print("2. Check MySQL service is started in XAMPP Control Panel")
        print("3. Verify database credentials in .env file")
        print("4. Ensure MySQL port 3306 is not blocked")
        return False
    finally:
        if connection:
            connection.close()

def initialize_database():
    """Main function to initialize the database"""
    print("🚀 Initializing MySQL database for AI Electricity Load Forecasting...")
    print("=" * 60)
    
    # Step 1: Create database
    if not create_database_if_not_exists():
        print("\n❌ Database initialization failed - could not create database")
        return False
    
    # Step 2: Create tables
    if not create_tables_if_not_exist():
        print("\n❌ Database initialization failed - could not create tables")
        return False
    
    # Step 3: Test connection
    if not test_connection():
        print("\n❌ Database initialization failed - connection test failed")
        return False
    
    print("\n✅ Database initialization completed successfully!")
    print("🔥 Database is ready for Flask app")
    return True

if __name__ == "__main__":
    success = initialize_database()
    if not success:
        exit(1)