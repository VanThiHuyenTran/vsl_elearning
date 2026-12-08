import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import (
    CHECKPOINTS_DIR,
    CONFIDENCE_THRESHOLD,
    DYNAMIC_SEQ_LEN,
    MAX_STATIC_FRAMES_PER_VIDEO,
)
from src.db import get_session
from src.models import AIModel, ModelTrainingHistory, Sign, SignSample

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

STATIC_FEATURE_DIM = 63
# 3 mốc dáng tay (189) + quỹ đạo 24 bước Cổ tay & Ngón trỏ (96) + 8 đặc trưng động học = 293
DYNAMIC_FEATURE_DIM = (STATIC_FEATURE_DIM * 3) + (DYNAMIC_SEQ_LEN * 4) + 8


# -------------------- 1. CHUẨN HÓA & CẮT FRAME CHUYỂN ĐỘNG --------------------
def normalize_static_landmarks(landmarks_21x3: np.ndarray) -> np.ndarray:
    """Chuẩn hóa 21 điểm khớp bàn tay theo cổ tay (khớp 0) -> vector 63 chiều."""
    pts = np.asarray(landmarks_21x3, dtype=np.float32).reshape(21, 3)
    relative = pts - pts[0]
    max_dist = float(np.max(np.linalg.norm(relative, axis=1)))
    if max_dist < 1e-6:
        max_dist = 1.0
    return (relative / max_dist).flatten()


def _resample_2d(points_nx2: np.ndarray, target_len: int) -> np.ndarray:
    pts = np.asarray(points_nx2, dtype=np.float32).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros((target_len, 2), dtype=np.float32)
    if len(pts) == target_len:
        return pts.copy()
    old_t = np.linspace(0.0, 1.0, len(pts))
    new_t = np.linspace(0.0, 1.0, target_len)
    xs = np.interp(new_t, old_t, pts[:, 0])
    ys = np.interp(new_t, old_t, pts[:, 1])
    return np.stack([xs, ys], axis=1).astype(np.float32)


def trim_active_motion(seq_nx21x3: np.ndarray) -> np.ndarray:
    """Tự động cắt bỏ đoạn tay đứng yên thừa ở đầu và cuối clip, giữ trọn pha chuyển động chính."""
    seq = np.asarray(seq_nx21x3, dtype=np.float32)
    n = len(seq)
    if n < 8:
        return seq

    key_joints = [0, 4, 8, 12, 16, 20]  # Cổ tay + 5 đầu ngón tay
    hand_scale = float(np.median(np.linalg.norm(seq[:, 9, :2] - seq[:, 0, :2], axis=1)))
    hand_scale = max(hand_scale, 1e-4)

    deltas = np.linalg.norm(
        seq[1:, key_joints, :2] - seq[:-1, key_joints, :2], axis=-1
    ).mean(axis=1)
    speed = deltas / hand_scale

    thr = max(0.015, float(np.percentile(speed, 75)) * 0.22)
    active_idx = np.where(speed >= thr)[0]
    if len(active_idx) < 4:
        return seq

    start = max(0, int(active_idx[0]) - 2)
    end = min(n, int(active_idx[-1]) + 4)
    if (end - start) < 6:
        return seq
    return seq[start:end]


def _mean_shape_around(seq: np.ndarray, center_idx: int) -> np.ndarray:
    lo = max(0, center_idx - 1)
    hi = min(len(seq), center_idx + 2)
    shapes = [normalize_static_landmarks(seq[i]) for i in range(lo, hi)]
    return np.mean(shapes, axis=0).astype(np.float32)


def extract_dynamic_feature(
    landmarks_seq_nx21x3: np.ndarray, target_len: int = DYNAMIC_SEQ_LEN
) -> np.ndarray:
    """
    Trích xuất vector đặc trưng 293 chiều cho ký hiệu động phức tạp:
    - 189 chiều: dáng tay chuẩn hóa tại 3 mốc (Đầu 15%, Giữa 50%, Cuối 85%).
    - 96 chiều: quỹ đạo 24 bước của Cổ tay (#0) và Đầu ngón trỏ (#8) có ngưỡng sàn tỷ lệ bàn tay.
    - 8 chiều: đặc trưng động học tổng hợp (vector dịch chuyển ròng, độ dài đường đi, tỷ lệ ngang/dọc).
    """
    seq = np.asarray(landmarks_seq_nx21x3, dtype=np.float32)
    if seq.ndim != 3 or seq.shape[0] == 0 or seq.shape[1:] != (21, 3):
        return np.zeros(DYNAMIC_FEATURE_DIM, dtype=np.float32)

    seq = trim_active_motion(seq)
    n = len(seq)

    hand_scale = float(np.median(np.linalg.norm(seq[:, 9, :2] - seq[:, 0, :2], axis=1)))
    hand_scale = max(hand_scale, 1e-4)

    # 1. Dáng tay ở 3 mốc thời gian (189 chiều)
    idx_start = int(round((n - 1) * 0.15))
    idx_mid = int(round((n - 1) * 0.50))
    idx_end = int(round((n - 1) * 0.85))
    shape_start = _mean_shape_around(seq, idx_start)
    shape_mid = _mean_shape_around(seq, idx_mid)
    shape_end = _mean_shape_around(seq, idx_end)

    # 2. Quỹ đạo Cổ tay (#0) & Đầu ngón trỏ (#8) nội suy về target_len bước (96 chiều)
    wrist_seq = _resample_2d(seq[:, 0, :2], target_len)
    index_seq = _resample_2d(seq[:, 8, :2], target_len)

    wrist_rel = wrist_seq - wrist_seq[0]
    index_rel = index_seq - index_seq[0]

    w_span = float(np.max(np.linalg.norm(wrist_rel, axis=1)))
    i_span = float(np.max(np.linalg.norm(index_rel, axis=1)))
    # Ngưỡng sàn = 0.5 * kích thước bàn tay để không phóng đại rung tay ở dấu biên độ nhỏ
    norm_denom = max(w_span, i_span, hand_scale * 0.5, 1e-4)

    wrist_traj = (wrist_rel / norm_denom).flatten()
    index_traj = (index_rel / norm_denom).flatten()

    # 3. 8 đặc trưng động học tổng hợp (bất biến khoảng cách camera)
    w_net = (wrist_seq[-1] - wrist_seq[0]) / hand_scale
    i_net = (index_seq[-1] - index_seq[0]) / hand_scale
    w_path = float(np.sum(np.linalg.norm(np.diff(wrist_seq, axis=0), axis=1))) / hand_scale
    i_path = float(np.sum(np.linalg.norm(np.diff(index_seq, axis=0), axis=1))) / hand_scale
    i_span_ratio = i_span / hand_scale
    x_rng = float(np.ptp(index_seq[:, 0]))
    y_rng = float(np.ptp(index_seq[:, 1]))
    hv_ratio = (x_rng - y_rng) / (x_rng + y_rng + 1e-4)

    kinematics = np.array(
        [w_net[0], w_net[1], i_net[0], i_net[1], w_path, i_path, i_span_ratio, hv_ratio],
        dtype=np.float32,
    )

    return np.concatenate(
        [shape_start, shape_mid, shape_end, wrist_traj, index_traj, kinematics], axis=0
    ).astype(np.float32)


# -------------------- 2. TRÍCH XUẤT LANDMARKS TỪ ẢNH & VIDEO --------------------
def extract_static_from_image(
    image_bgr: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[str], np.ndarray]:
    """Phát hiện bàn tay trên 1 ảnh BGR. Trả về (vector_63, handedness, ảnh_đã_vẽ)."""
    annotated = image_bgr.copy()
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5,
    ) as hands:
        res = hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None, None, annotated

        hand_lm = res.multi_hand_landmarks[0]
        handedness = res.multi_handedness[0].classification[0].label
        mp_drawing.draw_landmarks(annotated, hand_lm, mp_hands.HAND_CONNECTIONS)
        coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lm.landmark], dtype=np.float32)
        return normalize_static_landmarks(coords), handedness, annotated


def extract_samples_from_video(
    video_path: Path, sign_type: str
) -> Tuple[List[Tuple[List[float], Optional[str]]], int]:
    """Trích xuất mẫu landmarks chuẩn hóa từ 1 file video."""
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        return [], 1

    valid_samples: List[Tuple[List[float], Optional[str]]] = []
    invalid_count = 0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        if sign_type == "static":
            total = len(frames)
            start_i = int(total * 0.15) if total >= 15 else 0
            end_i = int(total * 0.85) if total >= 15 else total
            mid_frames = frames[start_i:end_i] or frames
            indices = np.linspace(
                0,
                len(mid_frames) - 1,
                min(len(mid_frames), MAX_STATIC_FRAMES_PER_VIDEO),
                dtype=int,
            )
            for idx in indices:
                rgb = cv2.cvtColor(mid_frames[idx], cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)
                if res.multi_hand_landmarks:
                    lm_list = res.multi_hand_landmarks[0].landmark
                    handedness = res.multi_handedness[0].classification[0].label
                    coords = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
                    vec = normalize_static_landmarks(coords).tolist()
                    valid_samples.append((vec, handedness))
                else:
                    invalid_count += 1
        else:
            seq_landmarks = []
            last_hand = None
            for frame in frames:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)
                if res.multi_hand_landmarks:
                    lm_list = res.multi_hand_landmarks[0].landmark
                    coords = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
                    seq_landmarks.append(coords)
                    last_hand = res.multi_handedness[0].classification[0].label
            if len(seq_landmarks) >= 5:
                seq_arr = np.stack(seq_landmarks, axis=0)
                vec = extract_dynamic_feature(seq_arr, target_len=DYNAMIC_SEQ_LEN).tolist()
                valid_samples.append((vec, last_hand))
            else:
                invalid_count += 1

    return valid_samples, invalid_count


# -------------------- 3. LÀM SẠCH & HUẤN LUYỆN MÔ HÌNH --------------------
def _build_classifier(algorithm: str):
    if algorithm == "RandomForest":
        return RandomForestClassifier(
            n_estimators=250, class_weight="balanced", random_state=42, n_jobs=-1
        )
    if algorithm == "MLP":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        alpha=0.01,
                        max_iter=600,
                        random_state=42,
                    ),
                ),
            ]
        )
    if algorithm == "SVM":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=10.0,
                        gamma="scale",
                        class_weight="balanced",
                        probability=True,
                        random_state=42,
                    ),
                ),
            ]
        )
    if algorithm == "Ensemble":
        svm_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=10.0,
                        gamma="scale",
                        class_weight="balanced",
                        probability=True,
                        random_state=42,
                    ),
                ),
            ]
        )
        mlp_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        alpha=0.01,
                        max_iter=600,
                        random_state=42,
                    ),
                ),
            ]
        )
        rf_clf = RandomForestClassifier(
            n_estimators=250, class_weight="balanced", random_state=42, n_jobs=-1
        )
        return VotingClassifier(
            estimators=[("svm", svm_pipe), ("mlp", mlp_pipe), ("rf", rf_clf)],
            voting="soft",
            weights=[2, 2, 1],
        )
    raise ValueError(f"Thuật toán không được hỗ trợ: {algorithm}")


def _augment_training_only(
    X_train: np.ndarray, y_train: np.ndarray, copies: int = 4, noise_std: float = 0.018
) -> Tuple[np.ndarray, np.ndarray]:
    """Tăng cường dữ liệu trên tập Train (tuyệt đối không đụng Validation/Test)."""
    rng = np.random.default_rng(42)
    X_list, y_list = [X_train], [y_train]
    for _ in range(copies):
        scale = rng.uniform(0.95, 1.05, size=(len(X_train), 1))
        noise = rng.normal(0.0, noise_std, size=X_train.shape)
        X_list.append((X_train * scale + noise).astype(np.float32))
        y_list.append(y_train)
    return np.vstack(X_list), np.concatenate(y_list)


def train_and_register_model(
    model_type: str,
    algorithm: str,
    trained_by_user_id: Optional[int],
    use_augmentation: bool = True,
    notes: str = "",
) -> Tuple[bool, str, Optional[Dict]]:
    expected_dim = STATIC_FEATURE_DIM if model_type == "static" else DYNAMIC_FEATURE_DIM

    with get_session() as db:
        rows = (
            db.query(SignSample, Sign.sign_code)
            .join(Sign, SignSample.sign_id == Sign.id)
            .filter(
                SignSample.sample_type == model_type,
                SignSample.is_valid == True,  # noqa: E712
                Sign.is_deleted == False,  # noqa: E712
            )
            .all()
        )

        total_raw = len(rows)
        invalid_removed = 0
        valid_vectors = []
        valid_labels = []

        for sample, sign_code in rows:
            try:
                vec = np.asarray(json.loads(sample.features_json), dtype=np.float32)
                if vec.shape != (expected_dim,) or not np.all(np.isfinite(vec)):
                    invalid_removed += 1
                    continue
                valid_vectors.append(vec)
                valid_labels.append(sign_code)
            except Exception:
                invalid_removed += 1

        if not valid_vectors:
            msg = (
                f"Không có mẫu hợp lệ đúng {expected_dim} chiều. "
                "Nếu bạn vừa nâng cấp chuẩn Dynamic 293 chiều, hãy vào Tab 1 bấm 'Trích xuất lại mẫu Dynamic'."
            )
            db.add(
                ModelTrainingHistory(
                    model_type=model_type,
                    algorithm=algorithm,
                    total_samples=total_raw,
                    removed_invalid=invalid_removed,
                    status="failed",
                    notes=msg,
                    trained_by=trained_by_user_id,
                )
            )
            db.commit()
            return False, msg, None

        df = pd.DataFrame(valid_vectors)
        df["label"] = valid_labels
        dedup_key = df.iloc[:, :-1].round(4)
        dedup_key["label"] = df["label"]
        before_dedup = len(df)
        keep_mask = ~dedup_key.duplicated(keep="first")
        df_clean = df[keep_mask].reset_index(drop=True)
        dup_removed = before_dedup - len(df_clean)

        class_counts = df_clean["label"].value_counts()
        if len(class_counts) < 2:
            msg = f"Cần ít nhất 2 ký hiệu khác nhau để huấn luyện (hiện chỉ có {len(class_counts)})."
            db.add(
                ModelTrainingHistory(
                    model_type=model_type,
                    algorithm=algorithm,
                    total_samples=total_raw,
                    removed_invalid=invalid_removed,
                    removed_duplicates=dup_removed,
                    status="failed",
                    notes=msg,
                    trained_by=trained_by_user_id,
                )
            )
            db.commit()
            return False, msg, None

        min_samples = int(class_counts.min())
        if min_samples < 3:
            low_classes = class_counts[class_counts < 3].to_dict()
            msg = (
                "Không đủ mẫu để chia Train/Validation/Test trung thực. "
                f"Mỗi ký hiệu cần tối thiểu 3 mẫu độc lập (đang thiếu ở: {low_classes})."
            )
            db.add(
                ModelTrainingHistory(
                    model_type=model_type,
                    algorithm=algorithm,
                    total_samples=total_raw,
                    removed_invalid=invalid_removed,
                    removed_duplicates=dup_removed,
                    status="failed",
                    notes=msg,
                    trained_by=trained_by_user_id,
                )
            )
            db.commit()
            return False, msg, None

        X = df_clean.iloc[:, :-1].to_numpy(dtype=np.float32)
        y = df_clean["label"].to_numpy()

        can_stratify_first = min_samples >= 5
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            stratify=y if can_stratify_first else None,
            random_state=42,
        )
        val_min = int(pd.Series(y_train_val).value_counts().min())
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=0.20,
            stratify=y_train_val if val_min >= 2 else None,
            random_state=42,
        )

        aug_copies = 4 if model_type == "dynamic" else 2
        X_fit, y_fit = (
            _augment_training_only(X_train, y_train, copies=aug_copies, noise_std=0.018)
            if use_augmentation
            else (X_train, y_train)
        )

        clf = _build_classifier(algorithm)
        clf.fit(X_fit, y_fit)

        y_val_pred = clf.predict(X_val)
        val_acc = float(accuracy_score(y_val, y_val_pred))

        y_test_pred = clf.predict(X_test)
        test_acc = float(accuracy_score(y_test, y_test_pred))
        test_prec = float(precision_score(y_test, y_test_pred, average="weighted", zero_division=0))
        test_rec = float(recall_score(y_test, y_test_pred, average="weighted", zero_division=0))
        test_f1 = float(f1_score(y_test, y_test_pred, average="weighted", zero_division=0))

        labels = sorted(list(np.unique(y)))
        cm = confusion_matrix(y_test, y_test_pred, labels=labels).tolist()

        CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        version_name = f"{model_type}_{algorithm.lower()}_{stamp}"
        model_file = CHECKPOINTS_DIR / f"{version_name}.joblib"
        joblib.dump(clf, model_file)

        rel_file_path = model_file.relative_to(CHECKPOINTS_DIR.parent.parent).as_posix()

        ai_model = AIModel(
            version_name=version_name,
            model_type=model_type,
            algorithm=algorithm,
            file_path=rel_file_path,
            classes_json=json.dumps(labels, ensure_ascii=False),
            accuracy=round(test_acc, 4),
            precision_score=round(test_prec, 4),
            recall_score=round(test_rec, 4),
            f1_score=round(test_f1, 4),
            confusion_matrix_json=json.dumps(cm),
            sample_count=int(len(df_clean)),
            is_active=False,
            created_by=trained_by_user_id,
        )
        db.add(ai_model)
        db.flush()

        extra_note = f"Dim={expected_dim}. Val Acc: {val_acc:.2%}. Aug: {use_augmentation}. {notes}".strip()
        db.add(
            ModelTrainingHistory(
                ai_model_id=ai_model.id,
                model_type=model_type,
                algorithm=algorithm,
                total_samples=total_raw,
                train_samples=len(X_train),
                val_samples=len(X_val),
                test_samples=len(X_test),
                removed_invalid=invalid_removed,
                removed_duplicates=dup_removed,
                status="success",
                notes=extra_note,
                trained_by=trained_by_user_id,
            )
        )
        db.commit()

        report = {
            "model_id": ai_model.id,
            "version_name": version_name,
            "model_type": model_type,
            "algorithm": algorithm,
            "classes": labels,
            "val_accuracy": round(val_acc, 4),
            "accuracy": round(test_acc, 4),
            "precision": round(test_prec, 4),
            "recall": round(test_rec, 4),
            "f1_score": round(test_f1, 4),
            "confusion_matrix": cm,
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "test_samples": len(X_test),
            "removed_invalid": invalid_removed,
            "removed_duplicates": dup_removed,
        }
        return (
            True,
            f"Huấn luyện thành công `{version_name}` (Test Acc: {test_acc:.2%}). "
            "Hãy kiểm tra chỉ số rồi nhấn Kích hoạt để áp dụng.",
            report,
        )


# -------------------- 4. QUẢN LÝ PHIÊN BẢN & SUY LUẬN --------------------
def activate_model_version(model_id: int) -> Tuple[bool, str]:
    with get_session() as db:
        target = db.query(AIModel).filter_by(id=int(model_id)).first()
        if not target:
            return False, "Không tìm thấy phiên bản mô hình."

        full_path = CHECKPOINTS_DIR.parent.parent / target.file_path
        if not full_path.exists():
            return False, f"Không tìm thấy file trọng số trên đĩa: {target.file_path}"

        db.query(AIModel).filter(AIModel.model_type == target.model_type).update(
            {AIModel.is_active: False}
        )
        target.is_active = True
        db.commit()
        return True, f"Đã kích hoạt phiên bản `{target.version_name}` cho nhóm `{target.model_type}`."


def list_model_versions(model_type: Optional[str] = None) -> List[Dict]:
    with get_session() as db:
        q = db.query(AIModel)
        if model_type:
            q = q.filter(AIModel.model_type == model_type)
        models = q.order_by(AIModel.created_at.desc()).all()
        return [
            {
                "id": m.id,
                "version_name": m.version_name,
                "model_type": m.model_type,
                "algorithm": m.algorithm,
                "file_path": m.file_path,
                "classes": json.loads(m.classes_json),
                "accuracy": m.accuracy,
                "precision": m.precision_score,
                "recall": m.recall_score,
                "f1_score": m.f1_score,
                "confusion_matrix": json.loads(m.confusion_matrix_json),
                "sample_count": m.sample_count,
                "is_active": m.is_active,
                "created_at": m.created_at.strftime("%Y-%m-%d %H:%M"),
            }
            for m in models
        ]


class SignPredictor:
    def __init__(self, confidence_threshold: float = CONFIDENCE_THRESHOLD) -> None:
        self.threshold = confidence_threshold
        self.static_model = None
        self.static_meta: Optional[Dict] = None
        self.dynamic_model = None
        self.dynamic_meta: Optional[Dict] = None
        self.reload_active_models()

    def reload_active_models(self) -> None:
        base_root = CHECKPOINTS_DIR.parent.parent
        with get_session() as db:
            active_models = db.query(AIModel).filter_by(is_active=True).all()
            self.static_model = None
            self.static_meta = None
            self.dynamic_model = None
            self.dynamic_meta = None

            for m in active_models:
                fpath = base_root / m.file_path
                if not fpath.exists():
                    continue
                meta = {
                    "id": m.id,
                    "version_name": m.version_name,
                    "algorithm": m.algorithm,
                    "classes": json.loads(m.classes_json),
                    "accuracy": m.accuracy,
                }
                if m.model_type == "static":
                    self.static_model = joblib.load(fpath)
                    self.static_meta = meta
                elif m.model_type == "dynamic":
                    self.dynamic_model = joblib.load(fpath)
                    self.dynamic_meta = meta

    def predict_static(self, landmarks_21x3: np.ndarray) -> Tuple[Optional[str], float, str]:
        if self.static_model is None:
            return None, 0.0, "NO_MODEL"

        feat = normalize_static_landmarks(landmarks_21x3).reshape(1, -1)
        if hasattr(self.static_model, "predict_proba"):
            probs = self.static_model.predict_proba(feat)[0]
            best_i = int(np.argmax(probs))
            label = str(self.static_model.classes_[best_i])
            conf = float(probs[best_i])
        else:
            label = str(self.static_model.predict(feat)[0])
            conf = 0.0

        if conf < self.threshold:
            return label, conf, "UNCERTAIN"
        return label, conf, "OK"

    def predict_dynamic(self, landmarks_seq_nx21x3: np.ndarray) -> Tuple[Optional[str], float, str]:
        if self.dynamic_model is None:
            return None, 0.0, "NO_MODEL"

        feat = extract_dynamic_feature(landmarks_seq_nx21x3, target_len=DYNAMIC_SEQ_LEN).reshape(1, -1)
        expected = getattr(self.dynamic_model, "n_features_in_", feat.shape[1])
        if feat.shape[1] != expected:
            return None, 0.0, "DIM_MISMATCH"

        if hasattr(self.dynamic_model, "predict_proba"):
            probs = self.dynamic_model.predict_proba(feat)[0]
            best_i = int(np.argmax(probs))
            label = str(self.dynamic_model.classes_[best_i])
            conf = float(probs[best_i])
        else:
            label = str(self.dynamic_model.predict(feat)[0])
            conf = 0.0

        if conf < self.threshold:
            return label, conf, "UNCERTAIN"
        return label, conf, "OK"