from datetime import datetime
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


# 1. Roles
class Role(Base):
    __tablename__ = "roles"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(30), unique=True, nullable=False, index=True)  # 'admin' | 'user'
    description = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    users = relationship("User", back_populates="role")


# 2. Users
class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    role_id = Column(Integer, ForeignKey("roles.id"), nullable=False, index=True)
    username = Column(String(60), unique=True, nullable=False, index=True)
    email = Column(String(120), unique=True, nullable=True, index=True)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(120), nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    is_deleted = Column(Boolean, default=False, nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    role = relationship("Role", back_populates="users")
    progress_items = relationship("LearningProgress", back_populates="user")
    practice_logs = relationship("PracticeHistory", back_populates="user")
    quiz_results = relationship("QuizResult", back_populates="user")


# 3. Categories
class Category(Base):
    __tablename__ = "categories"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), unique=True, nullable=False, index=True)
    description = Column(Text, nullable=True)
    is_deleted = Column(Boolean, default=False, nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    lessons = relationship("Lesson", back_populates="category")


# 4. Lessons
class Lesson(Base):
    __tablename__ = "lessons"
    __table_args__ = (
        CheckConstraint(
            "level IN ('Cơ bản', 'Sơ cấp', 'Trung cấp', 'Nâng cao')",
            name="ck_lessons_level",
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    code = Column(String(50), unique=True, nullable=False, index=True)
    title = Column(String(150), nullable=False, index=True)
    category_id = Column(Integer, ForeignKey("categories.id"), nullable=False, index=True)
    level = Column(String(30), nullable=False, default="Cơ bản", index=True)
    description = Column(Text, nullable=False)
    guide_content = Column(Text, nullable=True)
    estimated_minutes = Column(Integer, default=5, nullable=False)
    view_count = Column(Integer, default=0, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    is_deleted = Column(Boolean, default=False, nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    category = relationship("Category", back_populates="lessons")
    videos = relationship("LessonVideo", back_populates="lesson", cascade="all, delete-orphan")
    images = relationship("LessonImage", back_populates="lesson", cascade="all, delete-orphan")
    signs = relationship("Sign", back_populates="lesson")


# 5. LessonVideos
class LessonVideo(Base):
    __tablename__ = "lesson_videos"

    id = Column(Integer, primary_key=True, autoincrement=True)
    lesson_id = Column(Integer, ForeignKey("lessons.id"), nullable=False, index=True)
    title = Column(String(150), nullable=False)
    video_path = Column(String(500), nullable=False)
    start_sec = Column(Integer, default=0, nullable=False)
    end_sec = Column(Integer, default=0, nullable=False)
    is_primary = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    lesson = relationship("Lesson", back_populates="videos")


# 6. LessonImages
class LessonImage(Base):
    __tablename__ = "lesson_images"

    id = Column(Integer, primary_key=True, autoincrement=True)
    lesson_id = Column(Integer, ForeignKey("lessons.id"), nullable=False, index=True)
    caption = Column(String(200), nullable=True)
    image_path = Column(String(500), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    lesson = relationship("Lesson", back_populates="images")


# 7. Signs
class Sign(Base):
    __tablename__ = "signs"
    __table_args__ = (
        CheckConstraint("sign_type IN ('static', 'dynamic')", name="ck_signs_type"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    lesson_id = Column(Integer, ForeignKey("lessons.id"), nullable=True, index=True)
    sign_code = Column(String(50), unique=True, nullable=False, index=True)
    name = Column(String(120), nullable=False, index=True)
    sign_type = Column(String(20), nullable=False, default="static", index=True)
    description = Column(Text, nullable=True)
    is_deleted = Column(Boolean, default=False, nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    lesson = relationship("Lesson", back_populates="signs")
    samples = relationship("SignSample", back_populates="sign")


# 8. SignSamples
class SignSample(Base):
    __tablename__ = "sign_samples"
    __table_args__ = (
        CheckConstraint("sample_type IN ('static', 'dynamic')", name="ck_samples_type"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    sign_id = Column(Integer, ForeignKey("signs.id"), nullable=False, index=True)
    sample_type = Column(String(20), nullable=False, index=True)
    features_json = Column(Text, nullable=False)  # Vector tọa độ đã chuẩn hóa (63 hoặc 40 float)
    source = Column(String(100), nullable=False, default="manual")
    handedness = Column(String(20), nullable=True)
    is_valid = Column(Boolean, default=True, nullable=False, index=True)
    created_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    sign = relationship("Sign", back_populates="samples")


# 9. AIModels
class AIModel(Base):
    __tablename__ = "ai_models"
    __table_args__ = (
        CheckConstraint("model_type IN ('static', 'dynamic')", name="ck_models_type"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    version_name = Column(String(100), unique=True, nullable=False, index=True)
    model_type = Column(String(20), nullable=False, index=True)
    algorithm = Column(String(60), nullable=False)
    file_path = Column(String(500), nullable=False)
    classes_json = Column(Text, nullable=False)
    accuracy = Column(Float, nullable=False)
    precision_score = Column(Float, nullable=False)
    recall_score = Column(Float, nullable=False)
    f1_score = Column(Float, nullable=False)
    confusion_matrix_json = Column(Text, nullable=False)
    sample_count = Column(Integer, nullable=False)
    is_active = Column(Boolean, default=False, nullable=False, index=True)
    created_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


# 10. Quizzes
class Quiz(Base):
    __tablename__ = "quizzes"
    __table_args__ = (
        CheckConstraint("quiz_mode IN ('random', 'level')", name="ck_quiz_mode"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    title = Column(String(150), nullable=False)
    quiz_mode = Column(String(30), nullable=False)
    level = Column(String(30), nullable=True)
    total_questions = Column(Integer, nullable=False)
    created_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    questions = relationship("QuizQuestion", back_populates="quiz", cascade="all, delete-orphan")


# 11. QuizQuestions
class QuizQuestion(Base):
    __tablename__ = "quiz_questions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    quiz_id = Column(Integer, ForeignKey("quizzes.id"), nullable=False, index=True)
    sign_id = Column(Integer, ForeignKey("signs.id"), nullable=False, index=True)
    question_order = Column(Integer, nullable=False)

    quiz = relationship("Quiz", back_populates="questions")


# 12. QuizResults
class QuizResult(Base):
    __tablename__ = "quiz_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    quiz_id = Column(Integer, ForeignKey("quizzes.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    total_questions = Column(Integer, nullable=False)
    correct_count = Column(Integer, nullable=False)
    score = Column(Float, nullable=False)
    completed_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    user = relationship("User", back_populates="quiz_results")
    details = relationship("QuizDetail", back_populates="quiz_result", cascade="all, delete-orphan")


# 13. QuizDetails
class QuizDetail(Base):
    __tablename__ = "quiz_details"

    id = Column(Integer, primary_key=True, autoincrement=True)
    quiz_result_id = Column(Integer, ForeignKey("quiz_results.id"), nullable=False, index=True)
    sign_id = Column(Integer, ForeignKey("signs.id"), nullable=False, index=True)
    expected_code = Column(String(50), nullable=False)
    predicted_code = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)
    is_correct = Column(Boolean, nullable=False)
    response_time_sec = Column(Float, nullable=False)

    quiz_result = relationship("QuizResult", back_populates="details")


# 14. LearningProgress
class LearningProgress(Base):
    __tablename__ = "learning_progress"
    __table_args__ = (
        UniqueConstraint("user_id", "lesson_id", name="uq_progress_user_lesson"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    lesson_id = Column(Integer, ForeignKey("lessons.id"), nullable=False, index=True)
    is_completed = Column(Boolean, default=False, nullable=False)
    completed_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    user = relationship("User", back_populates="progress_items")


# 15. PracticeHistory
class PracticeHistory(Base):
    __tablename__ = "practice_history"
    __table_args__ = (
        CheckConstraint("mode IN ('free', 'lesson')", name="ck_practice_mode"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    lesson_id = Column(Integer, ForeignKey("lessons.id"), nullable=True, index=True)
    sign_id = Column(Integer, ForeignKey("signs.id"), nullable=True, index=True)
    mode = Column(String(20), nullable=False)
    expected_code = Column(String(50), nullable=True)
    predicted_code = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)
    is_correct = Column(Boolean, nullable=True)
    practiced_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    user = relationship("User", back_populates="practice_logs")


# 16. ModelTrainingHistory
class ModelTrainingHistory(Base):
    __tablename__ = "model_training_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ai_model_id = Column(Integer, ForeignKey("ai_models.id"), nullable=True, index=True)
    model_type = Column(String(20), nullable=False)
    algorithm = Column(String(60), nullable=False)
    total_samples = Column(Integer, default=0, nullable=False)
    train_samples = Column(Integer, default=0, nullable=False)
    val_samples = Column(Integer, default=0, nullable=False)
    test_samples = Column(Integer, default=0, nullable=False)
    removed_invalid = Column(Integer, default=0, nullable=False)
    removed_duplicates = Column(Integer, default=0, nullable=False)
    status = Column(String(20), nullable=False)  # 'success' | 'failed'
    notes = Column(Text, nullable=True)
    trained_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)