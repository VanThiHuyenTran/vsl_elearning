-- Auto-generated schema from SQLAlchemy ORM (src/models.py)
PRAGMA foreign_keys = ON;

CREATE TABLE ai_models (
	id INTEGER NOT NULL, 
	version_name VARCHAR(100) NOT NULL, 
	model_type VARCHAR(20) NOT NULL, 
	algorithm VARCHAR(60) NOT NULL, 
	file_path VARCHAR(500) NOT NULL, 
	classes_json TEXT NOT NULL, 
	accuracy FLOAT NOT NULL, 
	precision_score FLOAT NOT NULL, 
	recall_score FLOAT NOT NULL, 
	f1_score FLOAT NOT NULL, 
	confusion_matrix_json TEXT NOT NULL, 
	sample_count INTEGER NOT NULL, 
	is_active BOOLEAN NOT NULL, 
	created_by INTEGER, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT ck_models_type CHECK (model_type IN ('static', 'dynamic')), 
	FOREIGN KEY(created_by) REFERENCES users (id)
);

CREATE TABLE categories (
	id INTEGER NOT NULL, 
	name VARCHAR(100) NOT NULL, 
	description TEXT, 
	is_deleted BOOLEAN NOT NULL, 
	created_at DATETIME NOT NULL, 
	updated_at DATETIME NOT NULL, 
	PRIMARY KEY (id)
);

CREATE TABLE learning_progress (
	id INTEGER NOT NULL, 
	user_id INTEGER NOT NULL, 
	lesson_id INTEGER NOT NULL, 
	is_completed BOOLEAN NOT NULL, 
	completed_at DATETIME, 
	updated_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_progress_user_lesson UNIQUE (user_id, lesson_id), 
	FOREIGN KEY(user_id) REFERENCES users (id), 
	FOREIGN KEY(lesson_id) REFERENCES lessons (id)
);

CREATE TABLE lesson_images (
	id INTEGER NOT NULL, 
	lesson_id INTEGER NOT NULL, 
	caption VARCHAR(200), 
	image_path VARCHAR(500) NOT NULL, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(lesson_id) REFERENCES lessons (id)
);

CREATE TABLE lesson_videos (
	id INTEGER NOT NULL, 
	lesson_id INTEGER NOT NULL, 
	title VARCHAR(150) NOT NULL, 
	video_path VARCHAR(500) NOT NULL, 
	start_sec INTEGER NOT NULL, 
	end_sec INTEGER NOT NULL, 
	is_primary BOOLEAN NOT NULL, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(lesson_id) REFERENCES lessons (id)
);

CREATE TABLE lessons (
	id INTEGER NOT NULL, 
	code VARCHAR(50) NOT NULL, 
	title VARCHAR(150) NOT NULL, 
	category_id INTEGER NOT NULL, 
	level VARCHAR(30) NOT NULL, 
	description TEXT NOT NULL, 
	guide_content TEXT, 
	estimated_minutes INTEGER NOT NULL, 
	view_count INTEGER NOT NULL, 
	is_active BOOLEAN NOT NULL, 
	is_deleted BOOLEAN NOT NULL, 
	created_at DATETIME NOT NULL, 
	updated_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT ck_lessons_level CHECK (level IN ('Cơ bản', 'Sơ cấp', 'Trung cấp', 'Nâng cao')), 
	FOREIGN KEY(category_id) REFERENCES categories (id)
);

CREATE TABLE model_training_history (
	id INTEGER NOT NULL, 
	ai_model_id INTEGER, 
	model_type VARCHAR(20) NOT NULL, 
	algorithm VARCHAR(60) NOT NULL, 
	total_samples INTEGER NOT NULL, 
	train_samples INTEGER NOT NULL, 
	val_samples INTEGER NOT NULL, 
	test_samples INTEGER NOT NULL, 
	removed_invalid INTEGER NOT NULL, 
	removed_duplicates INTEGER NOT NULL, 
	status VARCHAR(20) NOT NULL, 
	notes TEXT, 
	trained_by INTEGER, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(ai_model_id) REFERENCES ai_models (id), 
	FOREIGN KEY(trained_by) REFERENCES users (id)
);

CREATE TABLE practice_history (
	id INTEGER NOT NULL, 
	user_id INTEGER NOT NULL, 
	lesson_id INTEGER, 
	sign_id INTEGER, 
	mode VARCHAR(20) NOT NULL, 
	expected_code VARCHAR(50), 
	predicted_code VARCHAR(50) NOT NULL, 
	confidence FLOAT NOT NULL, 
	is_correct BOOLEAN, 
	practiced_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT ck_practice_mode CHECK (mode IN ('free', 'lesson')), 
	FOREIGN KEY(user_id) REFERENCES users (id), 
	FOREIGN KEY(lesson_id) REFERENCES lessons (id), 
	FOREIGN KEY(sign_id) REFERENCES signs (id)
);

CREATE TABLE quiz_details (
	id INTEGER NOT NULL, 
	quiz_result_id INTEGER NOT NULL, 
	sign_id INTEGER NOT NULL, 
	expected_code VARCHAR(50) NOT NULL, 
	predicted_code VARCHAR(50) NOT NULL, 
	confidence FLOAT NOT NULL, 
	is_correct BOOLEAN NOT NULL, 
	response_time_sec FLOAT NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(quiz_result_id) REFERENCES quiz_results (id), 
	FOREIGN KEY(sign_id) REFERENCES signs (id)
);

CREATE TABLE quiz_questions (
	id INTEGER NOT NULL, 
	quiz_id INTEGER NOT NULL, 
	sign_id INTEGER NOT NULL, 
	question_order INTEGER NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(quiz_id) REFERENCES quizzes (id), 
	FOREIGN KEY(sign_id) REFERENCES signs (id)
);

CREATE TABLE quiz_results (
	id INTEGER NOT NULL, 
	quiz_id INTEGER NOT NULL, 
	user_id INTEGER NOT NULL, 
	total_questions INTEGER NOT NULL, 
	correct_count INTEGER NOT NULL, 
	score FLOAT NOT NULL, 
	completed_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(quiz_id) REFERENCES quizzes (id), 
	FOREIGN KEY(user_id) REFERENCES users (id)
);

CREATE TABLE quizzes (
	id INTEGER NOT NULL, 
	title VARCHAR(150) NOT NULL, 
	quiz_mode VARCHAR(30) NOT NULL, 
	level VARCHAR(30), 
	total_questions INTEGER NOT NULL, 
	created_by INTEGER, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT ck_quiz_mode CHECK (quiz_mode IN ('random', 'level')), 
	FOREIGN KEY(created_by) REFERENCES users (id)
);

CREATE TABLE roles (
	id INTEGER NOT NULL, 
	name VARCHAR(30) NOT NULL, 
	description VARCHAR(255), 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id)
);

CREATE TABLE sign_samples (
	id INTEGER NOT NULL, 
	sign_id INTEGER NOT NULL, 
	sample_type VARCHAR(20) NOT NULL, 
	features_json TEXT NOT NULL, 
	source VARCHAR(100) NOT NULL, 
	handedness VARCHAR(20), 
	is_valid BOOLEAN NOT NULL, 
	created_by INTEGER, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT ck_samples_type CHECK (sample_type IN ('static', 'dynamic')), 
	FOREIGN KEY(sign_id) REFERENCES signs (id), 
	FOREIGN KEY(created_by) REFERENCES users (id)
);

CREATE TABLE signs (
	id INTEGER NOT NULL, 
	lesson_id INTEGER, 
	sign_code VARCHAR(50) NOT NULL, 
	name VARCHAR(120) NOT NULL, 
	sign_type VARCHAR(20) NOT NULL, 
	description TEXT, 
	is_deleted BOOLEAN NOT NULL, 
	created_at DATETIME NOT NULL, 
	updated_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT ck_signs_type CHECK (sign_type IN ('static', 'dynamic')), 
	FOREIGN KEY(lesson_id) REFERENCES lessons (id)
);

CREATE TABLE users (
	id INTEGER NOT NULL, 
	role_id INTEGER NOT NULL, 
	username VARCHAR(60) NOT NULL, 
	email VARCHAR(120), 
	password_hash VARCHAR(255) NOT NULL, 
	full_name VARCHAR(120) NOT NULL, 
	is_active BOOLEAN NOT NULL, 
	is_deleted BOOLEAN NOT NULL, 
	created_at DATETIME NOT NULL, 
	updated_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(role_id) REFERENCES roles (id)
);

CREATE INDEX ix_ai_models_is_active ON ai_models (is_active);

CREATE INDEX ix_ai_models_model_type ON ai_models (model_type);

CREATE UNIQUE INDEX ix_ai_models_version_name ON ai_models (version_name);

CREATE INDEX ix_categories_is_deleted ON categories (is_deleted);

CREATE UNIQUE INDEX ix_categories_name ON categories (name);

CREATE INDEX ix_learning_progress_lesson_id ON learning_progress (lesson_id);

CREATE INDEX ix_learning_progress_user_id ON learning_progress (user_id);

CREATE INDEX ix_lesson_images_lesson_id ON lesson_images (lesson_id);

CREATE INDEX ix_lesson_videos_lesson_id ON lesson_videos (lesson_id);

CREATE INDEX ix_lessons_category_id ON lessons (category_id);

CREATE UNIQUE INDEX ix_lessons_code ON lessons (code);

CREATE INDEX ix_lessons_is_deleted ON lessons (is_deleted);

CREATE INDEX ix_lessons_level ON lessons (level);

CREATE INDEX ix_lessons_title ON lessons (title);

CREATE INDEX ix_model_training_history_ai_model_id ON model_training_history (ai_model_id);

CREATE INDEX ix_model_training_history_created_at ON model_training_history (created_at);

CREATE INDEX ix_practice_history_lesson_id ON practice_history (lesson_id);

CREATE INDEX ix_practice_history_practiced_at ON practice_history (practiced_at);

CREATE INDEX ix_practice_history_sign_id ON practice_history (sign_id);

CREATE INDEX ix_practice_history_user_id ON practice_history (user_id);

CREATE INDEX ix_quiz_details_quiz_result_id ON quiz_details (quiz_result_id);

CREATE INDEX ix_quiz_details_sign_id ON quiz_details (sign_id);

CREATE INDEX ix_quiz_questions_quiz_id ON quiz_questions (quiz_id);

CREATE INDEX ix_quiz_questions_sign_id ON quiz_questions (sign_id);

CREATE INDEX ix_quiz_results_completed_at ON quiz_results (completed_at);

CREATE INDEX ix_quiz_results_quiz_id ON quiz_results (quiz_id);

CREATE INDEX ix_quiz_results_user_id ON quiz_results (user_id);

CREATE UNIQUE INDEX ix_roles_name ON roles (name);

CREATE INDEX ix_sign_samples_is_valid ON sign_samples (is_valid);

CREATE INDEX ix_sign_samples_sample_type ON sign_samples (sample_type);

CREATE INDEX ix_sign_samples_sign_id ON sign_samples (sign_id);

CREATE INDEX ix_signs_is_deleted ON signs (is_deleted);

CREATE INDEX ix_signs_lesson_id ON signs (lesson_id);

CREATE INDEX ix_signs_name ON signs (name);

CREATE UNIQUE INDEX ix_signs_sign_code ON signs (sign_code);

CREATE INDEX ix_signs_sign_type ON signs (sign_type);

CREATE UNIQUE INDEX ix_users_email ON users (email);

CREATE INDEX ix_users_is_deleted ON users (is_deleted);

CREATE INDEX ix_users_role_id ON users (role_id);

CREATE UNIQUE INDEX ix_users_username ON users (username);
