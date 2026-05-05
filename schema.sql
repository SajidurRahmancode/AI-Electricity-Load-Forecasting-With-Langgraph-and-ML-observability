
-- Create Database
CREATE DATABASE IF NOT EXISTS electricity_load_db 
CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

USE electricity_load_db;

-- User Table (backend/models/user.py)
CREATE TABLE IF NOT EXISTS `user` (
    `id` INT AUTO_INCREMENT PRIMARY KEY,
    `username` VARCHAR(80) NOT NULL UNIQUE,
    `email` VARCHAR(120) NOT NULL UNIQUE,
    `password_hash` VARCHAR(256) NOT NULL,
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP,
    `is_active` BOOLEAN DEFAULT TRUE,
    INDEX `idx_username` (`username`),
    INDEX `idx_email` (`email`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Electricity load forecast records (backend/models/forecast.py :: LoadForecast)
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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Forecast audit trail (backend/models/forecast.py :: LoadForecastAudit)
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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- JMA weather scrape log (backend/models/scraper.py :: JMAScraperLog)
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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

