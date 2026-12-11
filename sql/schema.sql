-- ============================================================================
--  Diet Risk Predictor — MySQL schema
-- ----------------------------------------------------------------------------
--  Build the database and tables:
--      mysql -u root -p < sql/schema.sql
--
--  Or from inside the MySQL shell:
--      SOURCE sql/schema.sql;
--
--  The app reads connection details from environment variables (see .env.example):
--      DR_DB_HOST, DR_DB_PORT, DR_DB_USER, DR_DB_PASSWORD, DR_DB_NAME
--
--  Charset is utf8mb4 so Burmese (မြန်မာ) text, emoji and every unicode name
--  are stored losslessly.
-- ============================================================================

CREATE DATABASE IF NOT EXISTS diet_risk
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE diet_risk;

-- ----------------------------------------------------------------------------
--  users — one row per account
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
  id             BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  email          VARCHAR(255)    NOT NULL,
  full_name      VARCHAR(120)    NOT NULL DEFAULT '',
  password_hash  VARCHAR(255)    NOT NULL,
  language       VARCHAR(5)      NOT NULL DEFAULT 'en',       -- 'en' | 'my'
  created_at     TIMESTAMP       NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at     TIMESTAMP       NOT NULL DEFAULT CURRENT_TIMESTAMP
                                 ON UPDATE CURRENT_TIMESTAMP,
  last_login_at  TIMESTAMP       NULL DEFAULT NULL,
  PRIMARY KEY (id),
  UNIQUE KEY uq_users_email (email)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ----------------------------------------------------------------------------
--  screening_history — every screening a signed-in user runs
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS screening_history (
  id                       BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  user_id                  BIGINT UNSIGNED NOT NULL,

  -- what was run
  mode                     VARCHAR(20)     NOT NULL DEFAULT 'nutrients', -- 'meal' | 'nutrients'
  model                    VARCHAR(64)     NOT NULL DEFAULT 'auto',
  language                 VARCHAR(5)      NOT NULL DEFAULT 'en',

  -- quick-access summary (so the history list is one fast query)
  diabetes_probability     DECIMAL(6,4)    NULL,
  diabetes_threshold       DECIMAL(6,4)    NULL,
  diabetes_risk            VARCHAR(16)     NULL,   -- Low | Elevated | High
  hypertension_probability DECIMAL(6,4)    NULL,
  hypertension_threshold   DECIMAL(6,4)    NULL,
  hypertension_risk        VARCHAR(16)     NULL,

  -- full inputs / outputs as JSON (kept so a past result can be re-opened exactly)
  demographics             JSON            NULL,
  daily_nutrients          JSON            NULL,   -- list of per-day nutrient maps
  weekly_log               JSON            NULL,   -- list of {dishes:[...]} for meal mode
  response                 JSON            NULL,   -- the complete PredictResponse
  recommendations          JSON            NULL,

  inference_ms             DECIMAL(10,2)   NULL,
  created_at               TIMESTAMP       NOT NULL DEFAULT CURRENT_TIMESTAMP,

  PRIMARY KEY (id),
  KEY idx_history_user_created (user_id, created_at),
  KEY idx_history_user_risk (user_id, diabetes_risk, hypertension_risk),
  CONSTRAINT fk_history_user
    FOREIGN KEY (user_id) REFERENCES users (id)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
