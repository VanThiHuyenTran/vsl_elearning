import json
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sqlalchemy import func

from config import (
    ASSETS_IMAGES_DIR,
    ASSETS_VIDEOS_DIR,
    BASE_DIR,
    VIDEO_EXTS,
    VIDEOS_DIR,
    VSL_DEFAULT_META,
)
from src.ai_core import extract_samples_from_video
from src.db import get_session
from src.models import (
    AIModel,
    Category,
    LearningProgress,
    Lesson,
    LessonImage,
    LessonVideo,
    ModelTrainingHistory,
    PracticeHistory,
    Quiz,
    QuizDetail,
    QuizQuestion,
    QuizResult,
    Role,
    Sign,
    SignSample,
    User,
)


# ==================== 1. DANH MỤC & BÀI HỌC (CRUD + XÓA MỀM) ====================
def list_categories() -> List[Dict]:
    with get_session() as db:
        cats = db.query(Category).filter_by(is_deleted=False).order_by(Category.id.asc()).all()
        return [{"id": c.id, "name": c.name, "description": c.description or ""} for c in cats]


def create_category(name: str, description: str = "") -> Tuple[bool, str]:
    name = name.strip()
    if len(name) < 2:
        return False, "Tên danh mục tối thiểu 2 ký tự."
    with get_session() as db:
        if db.query(Category).filter(func.lower(Category.name) == name.lower()).first():
            return False, "Danh mục này đã tồn tại."
        db.add(Category(name=name, description=description.strip()))
        db.commit()
        return True, f"Đã tạo danh mục '{name}'."


def list_lessons(
    search: str = "",
    category_id: Optional[int] = None,
    level: str = "Tất cả",
    include_inactive: bool = False,
) -> List[Dict]:
    with get_session() as db:
        q = (
            db.query(Lesson, Category.name.label("category_name"))
            .join(Category, Lesson.category_id == Category.id)
            .filter(Lesson.is_deleted == False)  # noqa: E712
        )
        if not include_inactive:
            q = q.filter(Lesson.is_active == True)  # noqa: E712
        if search.strip():
            kw = f"%{search.strip().lower()}%"
            q = q.filter(
                func.lower(Lesson.title).like(kw)
                | func.lower(Lesson.code).like(kw)
                | func.lower(Lesson.description).like(kw)
            )
        if category_id:
            q = q.filter(Lesson.category_id == int(category_id))
        if level != "Tất cả":
            q = q.filter(Lesson.level == level)

        rows = q.order_by(Lesson.id.asc()).all()
        results = []
        for lesson, cat_name in rows:
            sign_count = (
                db.query(func.count(Sign.id))
                .filter(Sign.lesson_id == lesson.id, Sign.is_deleted == False)  # noqa: E712
                .scalar()
            )
            results.append(
                {
                    "id": lesson.id,
                    "code": lesson.code,
                    "title": lesson.title,
                    "category_id": lesson.category_id,
                    "category_name": cat_name,
                    "level": lesson.level,
                    "description": lesson.description,
                    "guide_content": lesson.guide_content or "",
                    "estimated_minutes": lesson.estimated_minutes,
                    "view_count": lesson.view_count,
                    "is_active": lesson.is_active,
                    "sign_count": int(sign_count or 0),
                    "created_at": lesson.created_at.strftime("%Y-%m-%d"),
                    "updated_at": lesson.updated_at.strftime("%Y-%m-%d"),
                }
            )
        return results


def get_lesson_detail(lesson_id: int, increment_view: bool = False) -> Optional[Dict]:
    with get_session() as db:
        lesson = (
            db.query(Lesson)
            .filter(Lesson.id == int(lesson_id), Lesson.is_deleted == False)  # noqa: E712
            .first()
        )
        if not lesson:
            return None

        if increment_view:
            lesson.view_count += 1
            db.commit()

        cat = db.query(Category).filter_by(id=lesson.category_id).first()
        videos = (
            db.query(LessonVideo)
            .filter_by(lesson_id=lesson.id)
            .order_by(LessonVideo.is_primary.desc(), LessonVideo.id.asc())
            .all()
        )
        images = db.query(LessonImage).filter_by(lesson_id=lesson.id).all()
        signs = (
            db.query(Sign)
            .filter(Sign.lesson_id == lesson.id, Sign.is_deleted == False)  # noqa: E712
            .order_by(Sign.sign_code.asc())
            .all()
        )
        return {
            "id": lesson.id,
            "code": lesson.code,
            "title": lesson.title,
            "category_id": lesson.category_id,
            "category_name": cat.name if cat else "",
            "level": lesson.level,
            "description": lesson.description,
            "guide_content": lesson.guide_content or "",
            "estimated_minutes": lesson.estimated_minutes,
            "view_count": lesson.view_count,
            "is_active": lesson.is_active,
            "videos": [
                {
                    "id": v.id,
                    "title": v.title,
                    "video_path": v.video_path,
                    "start_sec": v.start_sec,
                    "end_sec": v.end_sec,
                    "is_primary": v.is_primary,
                }
                for v in videos
            ],
            "images": [
                {"id": im.id, "caption": im.caption or "", "image_path": im.image_path}
                for im in images
            ],
            "signs": [
                {
                    "id": s.id,
                    "sign_code": s.sign_code,
                    "name": s.name,
                    "sign_type": s.sign_type,
                    "description": s.description or "",
                }
                for s in signs
            ],
        }


def create_lesson(
    code: str,
    title: str,
    category_id: int,
    level: str,
    description: str,
    guide_content: str = "",
    estimated_minutes: int = 5,
    is_active: bool = True,
) -> Tuple[bool, str, Optional[int]]:
    code = code.strip().upper()
    title = title.strip()
    if not code or not title or not description.strip():
        return False, "Mã bài học, tên bài học và mô tả không được để trống.", None

    with get_session() as db:
        if db.query(Lesson).filter_by(code=code).first():
            return False, f"Mã bài học `{code}` đã tồn tại.", None
        lesson = Lesson(
            code=code,
            title=title,
            category_id=int(category_id),
            level=level,
            description=description.strip(),
            guide_content=guide_content.strip(),
            estimated_minutes=int(estimated_minutes),
            is_active=is_active,
        )
        db.add(lesson)
        db.commit()
        return True, f"Đã thêm bài học `{title}`.", lesson.id


def update_lesson(
    lesson_id: int,
    title: str,
    category_id: int,
    level: str,
    description: str,
    guide_content: str,
    estimated_minutes: int,
    is_active: bool,
) -> Tuple[bool, str]:
    with get_session() as db:
        lesson = db.query(Lesson).filter_by(id=int(lesson_id), is_deleted=False).first()
        if not lesson:
            return False, "Không tìm thấy bài học."
        lesson.title = title.strip()
        lesson.category_id = int(category_id)
        lesson.level = level
        lesson.description = description.strip()
        lesson.guide_content = guide_content.strip()
        lesson.estimated_minutes = int(estimated_minutes)
        lesson.is_active = is_active
        db.commit()
        return True, "Đã cập nhật thông tin bài học."


def soft_delete_lesson(lesson_id: int) -> Tuple[bool, str]:
    """Xóa mềm bài học: ẩn khỏi giao diện nhưng giữ nguyên lịch sử thi & tiến độ."""
    with get_session() as db:
        lesson = db.query(Lesson).filter_by(id=int(lesson_id), is_deleted=False).first()
        if not lesson:
            return False, "Không tìm thấy bài học."
        lesson.is_deleted = True
        lesson.is_active = False
        db.commit()
        return True, f"Đã xóa mềm bài học `{lesson.title}` (lịch sử học tập và kiểm tra vẫn được bảo toàn)."


def save_uploaded_media(uploaded_file, media_kind: str) -> str:
    """Lưu file video hoặc ảnh upload từ Admin vào assets/ và trả về đường dẫn tương đối."""
    target_dir = ASSETS_VIDEOS_DIR if media_kind == "video" else ASSETS_IMAGES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{Path(uploaded_file.name).name}"
    dest = target_dir / safe_name
    with open(dest, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest.relative_to(BASE_DIR).as_posix()


def add_lesson_video(
    lesson_id: int, title: str, video_path: str, start_sec: int = 0, end_sec: int = 0
) -> Tuple[bool, str]:
    if not video_path.strip():
        return False, "Đường dẫn video không được để trống."
    with get_session() as db:
        db.add(
            LessonVideo(
                lesson_id=int(lesson_id),
                title=title.strip() or "Video hướng dẫn",
                video_path=video_path.strip(),
                start_sec=int(start_sec),
                end_sec=int(end_sec),
            )
        )
        db.commit()
        return True, "Đã gắn video hướng dẫn cho bài học."


def add_lesson_image(lesson_id: int, caption: str, image_path: str) -> Tuple[bool, str]:
    if not image_path.strip():
        return False, "Đường dẫn hình ảnh không được để trống."
    with get_session() as db:
        db.add(
            LessonImage(
                lesson_id=int(lesson_id),
                caption=caption.strip(),
                image_path=image_path.strip(),
            )
        )
        db.commit()
        return True, "Đã thêm hình ảnh minh họa cho bài học."


# ==================== 2. KÝ HIỆU & DỮ LIỆU MẪU AI ====================
def list_signs(sign_type: str = "Tất cả", lesson_id: Optional[int] = None) -> List[Dict]:
    with get_session() as db:
        q = db.query(Sign).filter(Sign.is_deleted == False)  # noqa: E712
        if sign_type != "Tất cả":
            q = q.filter(Sign.sign_type == sign_type)
        if lesson_id is not None:
            q = q.filter(Sign.lesson_id == int(lesson_id))

        signs = q.order_by(Sign.sign_code.asc()).all()
        out = []
        for s in signs:
            cnt = (
                db.query(func.count(SignSample.id))
                .filter(SignSample.sign_id == s.id, SignSample.is_valid == True)  # noqa: E712
                .scalar()
            )
            lesson = db.query(Lesson).filter_by(id=s.lesson_id).first() if s.lesson_id else None
            out.append(
                {
                    "id": s.id,
                    "sign_code": s.sign_code,
                    "name": s.name,
                    "sign_type": s.sign_type,
                    "lesson_id": s.lesson_id,
                    "lesson_title": lesson.title if lesson else "Chưa gắn bài học",
                    "description": s.description or "",
                    "sample_count": int(cnt or 0),
                }
            )
        return out


def create_sign(
    sign_code: str,
    name: str,
    sign_type: str,
    lesson_id: Optional[int] = None,
    description: str = "",
) -> Tuple[bool, str, Optional[int]]:
    sign_code = sign_code.strip().upper()
    name = name.strip()
    if not sign_code or not name:
        return False, "Mã ký hiệu và tên ký hiệu không được trống.", None
    with get_session() as db:
        if db.query(Sign).filter_by(sign_code=sign_code).first():
            return False, f"Mã ký hiệu `{sign_code}` đã tồn tại.", None
        sign = Sign(
            lesson_id=int(lesson_id) if lesson_id else None,
            sign_code=sign_code,
            name=name,
            sign_type=sign_type,
            description=description.strip(),
        )
        db.add(sign)
        db.commit()
        return True, f"Đã thêm ký hiệu `{sign_code}` ({name}).", sign.id


def soft_delete_sign(sign_id: int) -> Tuple[bool, str]:
    with get_session() as db:
        sign = db.query(Sign).filter_by(id=int(sign_id), is_deleted=False).first()
        if not sign:
            return False, "Không tìm thấy ký hiệu."
        sign.is_deleted = True
        db.commit()
        return True, f"Đã xóa mềm ký hiệu `{sign.sign_code}`."


def save_sign_samples(
    sign_id: int,
    sample_type: str,
    samples: List[Tuple[List[float], Optional[str]]],
    source: str,
    created_by: Optional[int] = None,
) -> int:
    """Bổ sung mẫu dữ liệu AI mới mà không ghi đè hay làm mất dữ liệu cũ."""
    if not samples:
        return 0
    with get_session() as db:
        objects = [
            SignSample(
                sign_id=int(sign_id),
                sample_type=sample_type,
                features_json=json.dumps([round(float(x), 6) for x in vec]),
                source=source,
                handedness=handedness,
                is_valid=True,
                created_by=created_by,
            )
            for vec, handedness in samples
        ]
        db.add_all(objects)
        db.commit()
        return len(objects)


def import_videos_folder_to_db(created_by: Optional[int] = None) -> Dict:
    """
    Quét toàn bộ thư mục data/videos/static và data/videos/dynamic:
    - Tự tạo bài học, gắn video hướng dẫn, tạo ký hiệu (nếu chưa có).
    - Trích xuất landmarks bằng MediaPipe và lưu vào bảng sign_samples.
    """
    summary = {"lessons_created": 0, "signs_created": 0, "samples_added": 0, "invalid_frames": 0, "videos_processed": 0}

    with get_session() as db:
        cat_map = {c.name: c.id for c in db.query(Category).filter_by(is_deleted=False).all()}

        for sign_type in ("static", "dynamic"):
            folder = VIDEOS_DIR / sign_type
            if not folder.exists():
                continue

            entries: List[Tuple[str, Path]] = []
            for item in sorted(folder.iterdir()):
                if item.is_file() and item.suffix.lower() in VIDEO_EXTS:
                    entries.append((item.stem.strip().upper(), item))
                elif item.is_dir():
                    code = item.name.strip().upper()
                    for f in sorted(item.iterdir()):
                        if f.is_file() and f.suffix.lower() in VIDEO_EXTS:
                            entries.append((code, f))

            for sign_code, vid_path in entries:
                default_cat = "Dấu thanh" if sign_type == "dynamic" else "Phụ âm"
                title, cat_name, level, desc = VSL_DEFAULT_META.get(
                    sign_code,
                    (f"Ký hiệu {sign_code}", default_cat, "Cơ bản", f"Hướng dẫn thực hiện ký hiệu {sign_code}."),
                )
                cat_id = cat_map.get(cat_name)
                if not cat_id:
                    new_cat = Category(name=cat_name, description=f"Danh mục {cat_name}")
                    db.add(new_cat)
                    db.flush()
                    cat_id = new_cat.id
                    cat_map[cat_name] = cat_id

                lesson_code = f"VSL_{sign_code}"
                lesson = db.query(Lesson).filter_by(code=lesson_code).first()
                if not lesson:
                    lesson = Lesson(
                        code=lesson_code,
                        title=title,
                        category_id=cat_id,
                        level=level,
                        description=desc,
                        guide_content=desc,
                        estimated_minutes=5,
                        is_active=True,
                    )
                    db.add(lesson)
                    db.flush()
                    summary["lessons_created"] += 1

                rel_vid = vid_path.relative_to(BASE_DIR).as_posix()
                if not db.query(LessonVideo).filter_by(lesson_id=lesson.id, video_path=rel_vid).first():
                    db.add(LessonVideo(lesson_id=lesson.id, title=f"Video chuẩn — {title}", video_path=rel_vid))

                sign = db.query(Sign).filter_by(sign_code=sign_code).first()
                if not sign:
                    sign = Sign(
                        lesson_id=lesson.id,
                        sign_code=sign_code,
                        name=title,
                        sign_type=sign_type,
                        description=desc,
                    )
                    db.add(sign)
                    db.flush()
                    summary["signs_created"] += 1

                db.commit()

                # Trích xuất đặc trưng từ video
                source_tag = f"video:{vid_path.name}"
                already = (
                    db.query(func.count(SignSample.id))
                    .filter_by(sign_id=sign.id, source=source_tag)
                    .scalar()
                )
                if not already:
                    samples, invalid_n = extract_samples_from_video(vid_path, sign_type)
                    summary["invalid_frames"] += invalid_n
                    summary["videos_processed"] += 1
                    if samples:
                        added = save_sign_samples(sign.id, sign_type, samples, source_tag, created_by)
                        summary["samples_added"] += added

    return summary


# ==================== 3. QUẢN LÝ NGƯỜI DÙNG (ADMIN) ====================
def list_all_users() -> List[Dict]:
    with get_session() as db:
        rows = (
            db.query(User, Role.name.label("role_name"))
            .join(Role, User.role_id == Role.id)
            .filter(User.is_deleted == False)  # noqa: E712
            .order_by(User.id.asc())
            .all()
        )
        return [
            {
                "id": u.id,
                "username": u.username,
                "full_name": u.full_name,
                "email": u.email or "",
                "role": r_name,
                "is_active": u.is_active,
                "created_at": u.created_at.strftime("%Y-%m-%d %H:%M"),
            }
            for u, r_name in rows
        ]


def update_user_admin(
    target_user_id: int, new_role_name: str, is_active: bool, acting_admin_id: int
) -> Tuple[bool, str]:
    if int(target_user_id) == int(acting_admin_id) and (not is_active or new_role_name != "admin"):
        return False, "Không thể tự khóa hoặc hạ quyền chính tài khoản quản trị đang đăng nhập."
    with get_session() as db:
        user = db.query(User).filter_by(id=int(target_user_id), is_deleted=False).first()
        role = db.query(Role).filter_by(name=new_role_name).first()
        if not user or not role:
            return False, "Không tìm thấy tài khoản hoặc vai trò."
        user.role_id = role.id
        user.is_active = is_active
        db.commit()
        return True, f"Đã cập nhật tài khoản `{user.username}`."


# ==================== 4. TIẾN ĐỘ, THỰC HÀNH & KIỂM TRA ====================
def toggle_lesson_completion(user_id: int, lesson_id: int, completed: bool) -> None:
    with get_session() as db:
        prog = db.query(LearningProgress).filter_by(user_id=int(user_id), lesson_id=int(lesson_id)).first()
        if not prog:
            prog = LearningProgress(
                user_id=int(user_id),
                lesson_id=int(lesson_id),
                is_completed=completed,
                completed_at=datetime.utcnow() if completed else None,
            )
            db.add(prog)
        else:
            prog.is_completed = completed
            prog.completed_at = datetime.utcnow() if completed else None
        db.commit()


def get_completed_lesson_ids(user_id: int) -> set:
    with get_session() as db:
        rows = (
            db.query(LearningProgress.lesson_id)
            .filter_by(user_id=int(user_id), is_completed=True)
            .all()
        )
        return {r[0] for r in rows}


def log_practice_event(
    user_id: int,
    mode: str,
    predicted_code: str,
    confidence: float,
    lesson_id: Optional[int] = None,
    sign_id: Optional[int] = None,
    expected_code: Optional[str] = None,
    is_correct: Optional[bool] = None,
) -> None:
    with get_session() as db:
        db.add(
            PracticeHistory(
                user_id=int(user_id),
                lesson_id=int(lesson_id) if lesson_id else None,
                sign_id=int(sign_id) if sign_id else None,
                mode=mode,
                expected_code=expected_code,
                predicted_code=predicted_code,
                confidence=round(float(confidence), 4),
                is_correct=is_correct,
            )
        )
        db.commit()


def create_quiz_for_user(
    user_id: int,
    quiz_mode: str,
    num_questions: int,
    level: Optional[str] = None,
    supported_codes: Optional[List[str]] = None,
) -> Tuple[Optional[int], List[Dict], str]:
    """Tạo bài kiểm tra ngẫu nhiên hoặc theo cấp độ từ các ký hiệu thực tế trong CSDL."""
    with get_session() as db:
        q = (
            db.query(Sign, Lesson.title.label("lesson_title"), Lesson.level.label("lesson_level"))
            .outerjoin(Lesson, Sign.lesson_id == Lesson.id)
            .filter(Sign.is_deleted == False)  # noqa: E712
        )
        if quiz_mode == "level" and level:
            q = q.filter(Lesson.level == level, Lesson.is_deleted == False)  # noqa: E712
        if supported_codes:
            q = q.filter(Sign.sign_code.in_(supported_codes))

        pool = q.all()
        if not pool:
            return None, [], "Chưa có ký hiệu nào phù hợp (hoặc mô hình AI chưa được huấn luyện cho cấp độ này)."

        chosen = random.sample(pool, k=min(int(num_questions), len(pool)))
        title = (
            f"Kiểm tra cấp độ {level}"
            if quiz_mode == "level" and level
            else f"Kiểm tra ngẫu nhiên ({len(chosen)} câu)"
        )
        quiz = Quiz(
            title=title,
            quiz_mode=quiz_mode,
            level=level if quiz_mode == "level" else None,
            total_questions=len(chosen),
            created_by=int(user_id),
        )
        db.add(quiz)
        db.flush()

        questions_out = []
        for idx, (sign, l_title, l_level) in enumerate(chosen, start=1):
            db.add(QuizQuestion(quiz_id=quiz.id, sign_id=sign.id, question_order=idx))
            questions_out.append(
                {
                    "order": idx,
                    "sign_id": sign.id,
                    "sign_code": sign.sign_code,
                    "name": sign.name,
                    "sign_type": sign.sign_type,
                    "description": sign.description or "",
                    "lesson_title": l_title or "",
                    "level": l_level or "Cơ bản",
                }
            )
        db.commit()
        return quiz.id, questions_out, "Đã tạo bài kiểm tra."


def submit_quiz_result(user_id: int, quiz_id: int, answers: List[Dict]) -> Dict:
    total = len(answers)
    correct = sum(1 for a in answers if a["is_correct"])
    score = round((correct / total) * 10.0, 2) if total > 0 else 0.0

    with get_session() as db:
        res = QuizResult(
            quiz_id=int(quiz_id),
            user_id=int(user_id),
            total_questions=total,
            correct_count=correct,
            score=score,
        )
        db.add(res)
        db.flush()

        for a in answers:
            db.add(
                QuizDetail(
                    quiz_result_id=res.id,
                    sign_id=int(a["sign_id"]),
                    expected_code=str(a["expected_code"]),
                    predicted_code=str(a["predicted_code"]),
                    confidence=round(float(a["confidence"]), 4),
                    is_correct=bool(a["is_correct"]),
                    response_time_sec=round(float(a["response_time_sec"]), 2),
                )
            )
        db.commit()
        return {"result_id": res.id, "total": total, "correct": correct, "score": score}


# ==================== 5. PHÂN TÍCH & THỐNG KÊ THỰC TẾ (PANDAS) ====================
def get_public_overview() -> Dict:
    with get_session() as db:
        total_lessons = db.query(func.count(Lesson.id)).filter_by(is_deleted=False, is_active=True).scalar()
        total_signs = db.query(func.count(Sign.id)).filter_by(is_deleted=False).scalar()
        total_samples = db.query(func.count(SignSample.id)).filter_by(is_valid=True).scalar()
        active_models = db.query(func.count(AIModel.id)).filter_by(is_active=True).scalar()
        return {
            "total_lessons": int(total_lessons or 0),
            "total_signs": int(total_signs or 0),
            "total_samples": int(total_samples or 0),
            "active_models": int(active_models or 0),
        }


def get_user_analytics(user_id: int) -> Dict:
    """Thống kê thực tế theo từng tài khoản. Không sinh số liệu giả khi chưa có dữ liệu."""
    with get_session() as db:
        total_lessons = int(
            db.query(func.count(Lesson.id)).filter_by(is_deleted=False, is_active=True).scalar() or 0
        )
        completed_lessons = int(
            db.query(func.count(LearningProgress.id))
            .join(Lesson, LearningProgress.lesson_id == Lesson.id)
            .filter(
                LearningProgress.user_id == int(user_id),
                LearningProgress.is_completed == True,  # noqa: E712
                Lesson.is_deleted == False,  # noqa: E712
            )
            .scalar()
            or 0
        )

        practice_rows = (
            db.query(PracticeHistory)
            .filter_by(user_id=int(user_id))
            .order_by(PracticeHistory.practiced_at.asc())
            .all()
        )
        quiz_rows = (
            db.query(QuizResult, Quiz.title.label("quiz_title"), Quiz.quiz_mode)
            .join(Quiz, QuizResult.quiz_id == Quiz.id)
            .filter(QuizResult.user_id == int(user_id))
            .order_by(QuizResult.completed_at.asc())
            .all()
        )
        detail_rows = (
            db.query(QuizDetail, Sign.name.label("sign_name"))
            .join(QuizResult, QuizDetail.quiz_result_id == QuizResult.id)
            .join(Sign, QuizDetail.sign_id == Sign.id)
            .filter(QuizResult.user_id == int(user_id))
            .all()
        )

    practice_df = pd.DataFrame(
        [
            {
                "mode": p.mode,
                "expected_code": p.expected_code,
                "predicted_code": p.predicted_code,
                "confidence": p.confidence,
                "is_correct": p.is_correct,
                "practiced_at": p.practiced_at,
            }
            for p in practice_rows
        ]
    )
    quiz_df = pd.DataFrame(
        [
            {
                "result_id": r.id,
                "quiz_title": q_title,
                "quiz_mode": q_mode,
                "total_questions": r.total_questions,
                "correct_count": r.correct_count,
                "score": r.score,
                "completed_at": r.completed_at,
            }
            for r, q_title, q_mode in quiz_rows
        ]
    )
    details_df = pd.DataFrame(
        [
            {
                "sign_code": d.expected_code,
                "sign_name": s_name,
                "predicted_code": d.predicted_code,
                "confidence": d.confidence,
                "is_correct": int(d.is_correct),
                "response_time_sec": d.response_time_sec,
            }
            for d, s_name in detail_rows
        ]
    )

    if not details_df.empty:
        sign_stats = (
            details_df.groupby(["sign_code", "sign_name"], as_index=False)
            .agg(
                attempts=("is_correct", "count"),
                correct=("is_correct", "sum"),
                avg_conf=("confidence", "mean"),
                avg_time=("response_time_sec", "mean"),
            )
        )
        sign_stats["accuracy_pct"] = (sign_stats["correct"] / sign_stats["attempts"] * 100).round(1)
        review_df = sign_stats[sign_stats["accuracy_pct"] < 80].sort_values(
            by=["accuracy_pct", "attempts"], ascending=[True, False]
        )
        learned_signs = int((sign_stats["accuracy_pct"] >= 80).sum())
        quiz_accuracy = round(float(details_df["is_correct"].mean() * 100), 1)
    else:
        sign_stats = pd.DataFrame()
        review_df = pd.DataFrame()
        learned_signs = 0
        quiz_accuracy = 0.0

    return {
        "total_lessons": total_lessons,
        "completed_lessons": completed_lessons,
        "remaining_lessons": max(0, total_lessons - completed_lessons),
        "learned_signs": learned_signs,
        "total_practices": len(practice_df),
        "total_quizzes": len(quiz_df),
        "avg_score": round(float(quiz_df["score"].mean()), 2) if not quiz_df.empty else 0.0,
        "quiz_accuracy": quiz_accuracy,
        "practice_df": practice_df,
        "quiz_df": quiz_df,
        "sign_stats_df": sign_stats,
        "review_df": review_df,
    }


def get_admin_analytics() -> Dict:
    """Thống kê toàn hệ thống cho Admin bằng Pandas — hoàn toàn từ dữ liệu thực."""
    with get_session() as db:
        total_users = int(db.query(func.count(User.id)).filter_by(is_deleted=False).scalar() or 0)
        total_lessons = int(db.query(func.count(Lesson.id)).filter_by(is_deleted=False).scalar() or 0)
        total_signs = int(db.query(func.count(Sign.id)).filter_by(is_deleted=False).scalar() or 0)
        total_quizzes = int(db.query(func.count(QuizResult.id)).scalar() or 0)
        total_practices = int(db.query(func.count(PracticeHistory.id)).scalar() or 0)

        # Tỷ lệ hoàn thành bài học
        completed_pairs = int(db.query(func.count(LearningProgress.id)).filter_by(is_completed=True).scalar() or 0)
        possible_pairs = max(1, total_users * total_lessons)
        completion_rate = round((completed_pairs / possible_pairs) * 100, 1) if (total_users and total_lessons) else 0.0

        # Top bài học được truy cập nhiều nhất
        lessons_views = (
            db.query(Lesson.code, Lesson.title, Lesson.view_count)
            .filter_by(is_deleted=False)
            .order_by(Lesson.view_count.desc())
            .limit(10)
            .all()
        )

        # Lượt thực hành & kiểm tra theo thời gian
        practice_dates = [r[0] for r in db.query(PracticeHistory.practiced_at).all()]
        quiz_dates = [r[0] for r in db.query(QuizResult.completed_at).all()]

        # Ký hiệu thường bị nhận diện sai
        detail_rows = (
            db.query(QuizDetail.expected_code, Sign.name, QuizDetail.is_correct)
            .join(Sign, QuizDetail.sign_id == Sign.id)
            .all()
        )

        # Số mẫu AI theo từng ký hiệu
        sample_counts = (
            db.query(Sign.sign_code, Sign.name, Sign.sign_type, func.count(SignSample.id))
            .outerjoin(SignSample, (Sign.id == SignSample.sign_id) & (SignSample.is_valid == True))  # noqa: E712
            .filter(Sign.is_deleted == False)  # noqa: E712
            .group_by(Sign.id)
            .order_by(Sign.sign_code.asc())
            .all()
        )

        # So sánh hiệu suất các phiên bản mô hình
        models_rows = db.query(AIModel).order_by(AIModel.created_at.asc()).all()

    top_lessons_df = pd.DataFrame(
        [{"code": c, "title": t, "views": v} for c, t, v in lessons_views]
    )

    activity_records = [{"date": d.date(), "type": "Thực hành"} for d in practice_dates] + [
        {"date": d.date(), "type": "Kiểm tra"} for d in quiz_dates
    ]
    activity_df = (
        pd.DataFrame(activity_records).groupby(["date", "type"], as_index=False).size().rename(columns={"size": "count"})
        if activity_records
        else pd.DataFrame()
    )

    if detail_rows:
        err_df = pd.DataFrame(
            [{"sign_code": c, "name": n, "is_correct": int(ok)} for c, n, ok in detail_rows]
        )
        wrong_signs_df = (
            err_df.groupby(["sign_code", "name"], as_index=False)
            .agg(total=("is_correct", "count"), correct=("is_correct", "sum"))
        )
        wrong_signs_df["wrong_count"] = wrong_signs_df["total"] - wrong_signs_df["correct"]
        wrong_signs_df["error_rate_pct"] = (wrong_signs_df["wrong_count"] / wrong_signs_df["total"] * 100).round(1)
        wrong_signs_df = wrong_signs_df[wrong_signs_df["wrong_count"] > 0].sort_values(
            by=["error_rate_pct", "wrong_count"], ascending=False
        )
    else:
        wrong_signs_df = pd.DataFrame()

    samples_df = pd.DataFrame(
        [{"sign_code": c, "name": n, "sign_type": t, "sample_count": cnt} for c, n, t, cnt in sample_counts]
    )

    models_df = pd.DataFrame(
        [
            {
                "version_name": m.version_name,
                "model_type": m.model_type,
                "algorithm": m.algorithm,
                "accuracy": round(m.accuracy * 100, 1),
                "f1_score": round(m.f1_score * 100, 1),
                "sample_count": m.sample_count,
                "is_active": m.is_active,
                "created_at": m.created_at,
            }
            for m in models_rows
        ]
    )

    return {
        "total_users": total_users,
        "total_lessons": total_lessons,
        "total_signs": total_signs,
        "total_quizzes": total_quizzes,
        "total_practices": total_practices,
        "completion_rate": completion_rate,
        "top_lessons_df": top_lessons_df,
        "activity_df": activity_df,
        "wrong_signs_df": wrong_signs_df,
        "samples_df": samples_df,
        "models_df": models_df,
    }