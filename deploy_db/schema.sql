-- =====================================================================================
-- DEPLOYMENT DATABASE SCHEMA (consolidated) - student_promotion_deployment
-- FA2 Student Promotion decision support | Group 9: HAKIZIMANA Daniel (26RP00437), MUHIZI SHYAKA Patrick (26RP20491), NIKUZWE Marie Mercie (26RP00265) | RP Huye College
-- Separate from the training database student_promotion_lo2_lab. Non-destructive (IF NOT EXISTS).
-- Preferred installation: python scripts/init_deploy_db.py   (applies deploy_db/migrations/*.sql,
-- records them in schema_migrations and creates the least-privilege account sp_app).
-- =====================================================================================
CREATE DATABASE IF NOT EXISTS `student_promotion_deployment` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE `student_promotion_deployment`;

CREATE TABLE IF NOT EXISTS schema_migrations (
  version VARCHAR(60) PRIMARY KEY, applied_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP);

CREATE TABLE IF NOT EXISTS departments (
  id            INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  code          VARCHAR(10)  NOT NULL UNIQUE,
  name          VARCHAR(80)  NOT NULL UNIQUE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS programmes (
  id            INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  name          VARCHAR(60)  NOT NULL UNIQUE,          -- must match the model's trained programme names
  department_id INT UNSIGNED NOT NULL,
  CONSTRAINT fk_prog_dept FOREIGN KEY (department_id) REFERENCES departments(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS users (
  id              INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  username        VARCHAR(40)  NOT NULL UNIQUE,
  full_name       VARCHAR(100) NOT NULL,
  role            ENUM('ADMIN','REGISTRAR','HOD','LECTURER','STUDENT') NOT NULL,
  department_id   INT UNSIGNED NULL,                    -- required for HOD and LECTURER (enforced in app)
  password_hash   VARCHAR(255) NOT NULL,                -- werkzeug scrypt hash, never plain text
  is_active       TINYINT(1)   NOT NULL DEFAULT 1,
  failed_logins   INT UNSIGNED NOT NULL DEFAULT 0,
  locked_until    DATETIME     NULL,
  last_login_at   DATETIME     NULL,
  created_by      INT UNSIGNED NULL,
  created_at      DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_user_dept FOREIGN KEY (department_id) REFERENCES departments(id),
  CONSTRAINT fk_user_creator FOREIGN KEY (created_by) REFERENCES users(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS students (
  id             INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  student_no     VARCHAR(12)  NOT NULL UNIQUE,         -- e.g. 26RP90001 (unique student identifier)
  user_id        INT UNSIGNED NULL UNIQUE,             -- login account of the student
  full_name      VARCHAR(100) NOT NULL,                -- display only, never a model input
  programme_id   INT UNSIGNED NOT NULL,
  level          TINYINT      NOT NULL,
  academic_year  CHAR(9)      NOT NULL,
  created_by     INT UNSIGNED NOT NULL,
  created_at     DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT ck_student_level CHECK (level BETWEEN 5 AND 7),
  CONSTRAINT ck_student_no CHECK (REGEXP_LIKE(student_no, '^[0-9]{2}RP[0-9]{5}$')),
  CONSTRAINT ck_student_year CHECK (REGEXP_LIKE(academic_year, '^[0-9]{4}/[0-9]{4}$')),
  CONSTRAINT fk_student_user FOREIGN KEY (user_id) REFERENCES users(id),
  CONSTRAINT fk_student_prog FOREIGN KEY (programme_id) REFERENCES programmes(id),
  CONSTRAINT fk_student_creator FOREIGN KEY (created_by) REFERENCES users(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS modules (
  id             INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  code           VARCHAR(12)  NOT NULL,
  title          VARCHAR(100) NOT NULL,
  credits        SMALLINT     NOT NULL,
  level          TINYINT      NOT NULL,
  academic_year  CHAR(9)      NOT NULL,
  semester       TINYINT      NOT NULL,
  programme_id   INT UNSIGNED NOT NULL,
  department_id  INT UNSIGNED NOT NULL,
  is_core        TINYINT(1)   NOT NULL DEFAULT 1,     -- failures in core modules are counted separately
  is_compulsory  TINYINT(1)   NOT NULL DEFAULT 1,     -- part of the approved curriculum
  lecturer_id    INT UNSIGNED NOT NULL,                -- HoD-assigned lecturer (module ownership)
  created_by     INT UNSIGNED NOT NULL,                -- the HoD who created it
  created_at     DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_module_code_year (code, academic_year),
  CONSTRAINT ck_module_credits CHECK (credits > 0 AND credits <= 60),
  CONSTRAINT ck_module_level CHECK (level BETWEEN 5 AND 7),
  CONSTRAINT ck_module_semester CHECK (semester IN (1, 2)),
  CONSTRAINT fk_module_prog FOREIGN KEY (programme_id) REFERENCES programmes(id),
  CONSTRAINT fk_module_dept FOREIGN KEY (department_id) REFERENCES departments(id),
  CONSTRAINT fk_module_lecturer FOREIGN KEY (lecturer_id) REFERENCES users(id),
  CONSTRAINT fk_module_creator FOREIGN KEY (created_by) REFERENCES users(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS enrollments (
  id             INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  student_id     INT UNSIGNED NOT NULL,
  module_id      INT UNSIGNED NOT NULL,
  registered_at  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_enrollment (student_id, module_id),     -- register once per module
  CONSTRAINT fk_enr_student FOREIGN KEY (student_id) REFERENCES students(id),
  CONSTRAINT fk_enr_module FOREIGN KEY (module_id) REFERENCES modules(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS results (
  id             INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  enrollment_id  INT UNSIGNED NOT NULL UNIQUE,          -- result references the registered student-module pair
  cat_score      DECIMAL(4,1) NULL,
  exam_score     DECIMAL(4,1) NULL,                     -- Summative Assessment (SA)
  final_score    DECIMAL(5,1) AS (cat_score + exam_score) STORED,
  status         ENUM('DRAFT','SUBMITTED','RETURNED','FORWARDED') NOT NULL DEFAULT 'DRAFT',
  entered_by     INT UNSIGNED NOT NULL,
  submitted_at   DATETIME NULL,
  forwarded_by   INT UNSIGNED NULL,
  forwarded_at   DATETIME NULL,
  returned_by    INT UNSIGNED NULL,
  returned_at    DATETIME NULL,
  return_reason  VARCHAR(255) NULL,
  updated_at     DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  CONSTRAINT ck_cat CHECK (cat_score IS NULL OR cat_score BETWEEN 0 AND 40),
  CONSTRAINT ck_exam CHECK (exam_score IS NULL OR exam_score BETWEEN 0 AND 60),
  CONSTRAINT ck_complete_when_sent CHECK (status IN ('DRAFT','RETURNED')
                                          OR (cat_score IS NOT NULL AND exam_score IS NOT NULL)),
  CONSTRAINT fk_res_enr FOREIGN KEY (enrollment_id) REFERENCES enrollments(id),
  CONSTRAINT fk_res_entered FOREIGN KEY (entered_by) REFERENCES users(id),
  CONSTRAINT fk_res_fwd FOREIGN KEY (forwarded_by) REFERENCES users(id),
  CONSTRAINT fk_res_ret FOREIGN KEY (returned_by) REFERENCES users(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS result_changes (               -- every mark/status change is logged
  id             BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  result_id      INT UNSIGNED NOT NULL,
  changed_by     INT UNSIGNED NOT NULL,
  old_cat        DECIMAL(4,1) NULL,  new_cat  DECIMAL(4,1) NULL,
  old_exam       DECIMAL(4,1) NULL,  new_exam DECIMAL(4,1) NULL,
  old_status     VARCHAR(10)  NULL,  new_status VARCHAR(10) NOT NULL,
  note           VARCHAR(255) NULL,
  changed_at     DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_rc_result FOREIGN KEY (result_id) REFERENCES results(id),
  CONSTRAINT fk_rc_user FOREIGN KEY (changed_by) REFERENCES users(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS year_summaries (               -- Registrar-validated non-mark inputs
  id                   INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  student_id           INT UNSIGNED NOT NULL,
  academic_year        CHAR(9)      NOT NULL,
  attendance           DECIMAL(5,2) NOT NULL,
  reassessment_modules SMALLINT     NOT NULL,
  previous_repeats     SMALLINT     NOT NULL,
  evidence_note        VARCHAR(255) NOT NULL,
  verified_by          INT UNSIGNED NOT NULL,
  verified_at          DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_summary (student_id, academic_year),
  CONSTRAINT ck_sum_att CHECK (attendance BETWEEN 0 AND 100),
  CONSTRAINT ck_sum_counts CHECK (reassessment_modules >= 0 AND previous_repeats >= 0),
  CONSTRAINT fk_sum_student FOREIGN KEY (student_id) REFERENCES students(id),
  CONSTRAINT fk_sum_user FOREIGN KEY (verified_by) REFERENCES users(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS predictions (                  -- ADVISORY model output, never a decision
  id               INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  student_id       INT UNSIGNED NOT NULL,
  academic_year    CHAR(9)      NOT NULL,
  model_version    VARCHAR(20)  NOT NULL,
  model_algorithm  VARCHAR(40)  NOT NULL,
  model_sha256     CHAR(64)     NOT NULL,
  input_snapshot   JSON         NOT NULL,              -- exact inputs + engineered features used
  input_hash       CHAR(64)     NOT NULL,              -- SHA-256 of the snapshot (staleness check)
  predicted_label  ENUM('PROMOTED','REPEAT','REVIEW') NOT NULL,
  score_promoted   DECIMAL(5,4) NOT NULL,
  score_repeat     DECIMAL(5,4) NOT NULL,
  score_review     DECIMAL(5,4) NOT NULL,
  status           ENUM('PENDING_CONFIRMATION','CONFIRMED','RETURNED','APPROVED','STALE') NOT NULL
                   DEFAULT 'PENDING_CONFIRMATION',
  run_by           INT UNSIGNED NOT NULL,
  run_at           DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  confirmed_by     INT UNSIGNED NULL,
  confirmed_at     DATETIME     NULL,
  stale_reason     VARCHAR(255) NULL,
  stale_at         DATETIME     NULL,
  KEY ix_pred_student (student_id, academic_year, status),
  CONSTRAINT fk_pred_student FOREIGN KEY (student_id) REFERENCES students(id),
  CONSTRAINT fk_pred_runner FOREIGN KEY (run_by) REFERENCES users(id),
  CONSTRAINT fk_pred_conf FOREIGN KEY (confirmed_by) REFERENCES users(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS reviews (                      -- every human review step on a prediction
  id              INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  prediction_id   INT UNSIGNED NOT NULL,
  reviewer_id     INT UNSIGNED NOT NULL,
  reviewer_role   ENUM('REGISTRAR','ADMIN') NOT NULL,
  action          ENUM('CONFIRM','RETURN','APPROVE','RETURN_TO_REGISTRAR') NOT NULL,
  note            VARCHAR(500) NOT NULL,                -- verification evidence / reason / justification
  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_rev_pred FOREIGN KEY (prediction_id) REFERENCES predictions(id),
  CONSTRAINT fk_rev_user FOREIGN KEY (reviewer_id) REFERENCES users(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS decisions (                    -- OFFICIAL, human-approved outcome
  id               INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  student_id       INT UNSIGNED NOT NULL,
  academic_year    CHAR(9)      NOT NULL,
  prediction_id    INT UNSIGNED NOT NULL UNIQUE,
  official_outcome ENUM('PROMOTED','REPEAT','REVIEW') NOT NULL,
  justification    VARCHAR(500) NOT NULL,              -- regulation / decision justification
  approved_by      INT UNSIGNED NOT NULL,
  approved_at      DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  is_published     TINYINT(1)   NOT NULL DEFAULT 1,
  UNIQUE KEY uq_decision_student_year (student_id, academic_year),
  CONSTRAINT fk_dec_student FOREIGN KEY (student_id) REFERENCES students(id),
  CONSTRAINT fk_dec_pred FOREIGN KEY (prediction_id) REFERENCES predictions(id),
  CONSTRAINT fk_dec_user FOREIGN KEY (approved_by) REFERENCES users(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS audit_logs (
  id           BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  user_id      INT UNSIGNED NULL,
  username     VARCHAR(40)  NULL,
  role         VARCHAR(10)  NULL,
  action       VARCHAR(60)  NOT NULL,
  entity       VARCHAR(30)  NULL,
  entity_id    VARCHAR(40)  NULL,
  details      JSON         NULL,
  ip_address   VARCHAR(45)  NULL,
  created_at   DATETIME(3)  NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  KEY ix_audit_time (created_at),
  KEY ix_audit_action (action)
) ENGINE=InnoDB;

INSERT IGNORE INTO schema_migrations (version) VALUES ('001_initial_schema');

-- Least-privilege application account (replace the password; the init script does this automatically)
-- CREATE USER IF NOT EXISTS 'sp_app'@'localhost' IDENTIFIED BY '<generated>';
-- GRANT SELECT, INSERT, UPDATE ON student_promotion_deployment.<each operational table> TO 'sp_app'@'localhost';
-- GRANT SELECT, INSERT ON student_promotion_deployment.audit_logs     TO 'sp_app'@'localhost';  -- append-only
-- GRANT SELECT, INSERT ON student_promotion_deployment.result_changes TO 'sp_app'@'localhost';  -- append-only
-- GRANT SELECT, INSERT ON student_promotion_deployment.reviews        TO 'sp_app'@'localhost';  -- append-only
-- (no privileges at all on student_promotion_lo2_lab)
