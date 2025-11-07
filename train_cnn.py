import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import seaborn as sns
import tensorflow as tf
try:
    import tensorflow_addons as tfa
    HAS_TFA = True
except Exception:
    tfa = None
    HAS_TFA = False
    print("[WARN] tensorflow_addons not found. Falling back to BinaryCrossentropy. To use focal loss install tensorflow-addons compatible with your TensorFlow version.")
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Dropout, Dense, Reshape, multiply, Conv2D
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight
from pathlib import Path

# --- 설정 ---
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10
RESULTS_DIR = "results_224_diverse_data_update_aug"
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")

# --- 데이터 증강 함수 ---
# Use Keras preprocessing layers for stronger, GPU-accelerated augmentation
augmentation_layers = tf.keras.Sequential([
    tf.keras.layers.RandomFlip('horizontal_and_vertical'),
    tf.keras.layers.RandomRotation(0.06),
    tf.keras.layers.RandomZoom(0.06, 0.06),
])


def augment_image(image, label, weight=None):
    """실시간 증강: augmentation layers + photometric transforms + noise
    Returns (image, label) or (image, label, weight) depending on input.
    """
    # augmentation layers expect rank-3 image tensors; ensure dtype
    image = augmentation_layers(image, training=True)
    image = tf.image.random_brightness(image, max_delta=0.12)
    image = tf.image.random_contrast(image, 0.85, 1.15)
    # Add light gaussian noise
    noise = tf.random.normal(shape=tf.shape(image), mean=0.0, stddev=0.03)
    image = tf.clip_by_value(image + noise, 0.0, 1.0)

    if weight is None:
        return image, label
    return image, label, weight

# --- tf.data.Dataset 생성 함수 ---
def create_dataset(true_dir, false_dir, img_size, batch_size, augment=False, class_weights=None):
    """훈련/검증 데이터셋 생성"""
    # 파일 경로 리스트 생성
    true_files = [os.path.join(true_dir, f) for f in os.listdir(true_dir) if f.lower().endswith(IMG_EXTS)]
    false_files = [os.path.join(false_dir, f) for f in os.listdir(false_dir) if f.lower().endswith(IMG_EXTS)]
    files = np.array(true_files + false_files)
    labels = np.array([1] * len(true_files) + [0] * len(false_files))

    # 클래스 가중치 계산 (필요시)
    if class_weights is None:
        class_weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
        class_weights = tf.constant(class_weights, dtype=tf.float32)

    # 파일 경로와 레이블로부터 데이터셋 생성
    ds = tf.data.Dataset.from_tensor_slices((files, labels))

    def _load_img(path, label):
        img = tf.io.read_file(path)
        # PNG, JPG 등 다양한 형식을 처리
        img = tf.image.decode_image(img, channels=1, expand_animations=False)
        img = tf.image.resize(img, [img_size, img_size])
        img = tf.cast(img, tf.float32) / 255.0
        # 클래스 가중치 추가
        weight = tf.gather(class_weights, label)
        return img, label, weight

    # 이미지 로딩 및 전처리 적용
    ds = ds.map(_load_img, num_parallel_calls=tf.data.AUTOTUNE)

    # 데이터 증강 적용 (학습 데이터에만)
    if augment:
        ds = ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)

    # 데이터셋 최적화
    ds = ds.shuffle(buffer_size=len(files)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds, labels

# --- 어텐션(SE Block) 함수 ---
def squeeze_excite_block(input_tensor):
    """SE(Squeeze-and-Excitation) 블록"""
    channels = tf.keras.backend.int_shape(input_tensor)[-1] or input_tensor.shape[-1]
    se = GlobalAveragePooling2D()(input_tensor)
    se = Reshape((1, 1, channels))(se)
    se = Dense(
        channels // 8, activation="relu", kernel_initializer="he_normal", use_bias=False
    )(se)
    se = Dense(
        channels, activation="sigmoid", kernel_initializer="he_normal", use_bias=False
    )(se)
    return multiply([input_tensor, se])

# --- 모델 빌드 함수 ---
def build_model(img_size):
    """ResNet50V2 기반 모델 빌드"""
    inputs = Input(shape=(img_size, img_size, 1))
    # ResNet50V2는 3채널 입력을 기대하므로 1채널 흑백을 3채널로 변환
    x = Conv2D(3, (3, 3), padding="same", activation="relu")(inputs)

    # ImageNet 사전 학습 가중치 사용 (전이 학습)
    base = ResNet50V2(
        include_top=False,
        weights="imagenet",  # 사전 학습 가중치 사용
        input_shape=(img_size, img_size, 3),
    )

    # Freeze the base model to reduce overfitting (fine-tune later if needed)
    base.trainable = False

    x = base(x, training=False)
    x = squeeze_excite_block(x)  # 어텐션 블록 추가
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    outputs = Dense(1, activation="sigmoid", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    model = Model(inputs, outputs)

    loss_fn = tfa.losses.SigmoidFocalCrossEntropy(from_logits=False) if HAS_TFA else tf.keras.losses.BinaryCrossentropy()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),  # 미세 조정용 낮은 학습률
        loss=loss_fn,
        metrics=["accuracy"],
    )
    return model

# --- 메인 함수 ---
def main():
    # 데이터 경로 설정
    train_true_dir = "Data/True_aug"
    train_false_dir = "Data/False_aug"
    val_true_dir = "Data/True/val"
    val_false_dir = "Data/False/val"

    # 데이터셋 생성
    print("훈련 데이터셋을 생성합니다...")
    train_ds, train_labels = create_dataset(
        train_true_dir, train_false_dir, IMG_SIZE, BATCH_SIZE, augment=True
    )
    print("검증 데이터셋을 생성합니다...")
    val_ds, val_labels = create_dataset(
        val_true_dir, val_false_dir, IMG_SIZE, BATCH_SIZE, augment=False
    )

    # 모델 빌드
    print("모델을 빌드합니다...")
    model = build_model(IMG_SIZE)
    model.summary()

    # Smart early stopping: stop when validation metric stops improving and restore best weights
    class SmartEarlyStopping(tf.keras.callbacks.Callback):
        def __init__(self, monitor="val_accuracy", patience=5, min_delta=1e-4, baseline=None):
            super().__init__()
            self.monitor = monitor
            self.patience = patience
            self.min_delta = min_delta
            self.baseline = baseline
            self.wait = 0
            self.best = -np.inf
            self.best_weights = None

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            current = logs.get(self.monitor)
            if current is None:
                return

            # If a baseline is provided and reached, stop immediately
            if self.baseline is not None and current >= self.baseline:
                print(f"[SmartEarlyStopping] baseline {self.baseline} reached ({self.monitor}={current:.4f}). Stopping.")
                self.model.stop_training = True
                return

            # Improvement?
            if current > self.best + self.min_delta:
                self.best = current
                self.wait = 0
                try:
                    self.best_weights = self.model.get_weights()
                except Exception:
                    self.best_weights = None
            else:
                self.wait += 1
                if self.wait >= self.patience:
                    print(f"[SmartEarlyStopping] no improvement in {self.patience} epochs. Restoring best weights and stopping.")
                    if self.best_weights is not None:
                        try:
                            self.model.set_weights(self.best_weights)
                        except Exception:
                            pass
                    self.model.stop_training = True

    smart_es = SmartEarlyStopping(monitor="val_accuracy", patience=5, min_delta=1e-4, baseline=None)
    callbacks = [
        smart_es,
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=4, min_lr=1e-6),
        ModelCheckpoint(
            os.path.join(RESULTS_DIR, "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max"
        )
    ]

    # 모델 훈련
    print("효율적인 파이프라인으로 모델 훈련을 시작합니다...")
    history = model.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=val_ds,
        callbacks=callbacks,
    )

    # --- 훈련 결과 시각화 및 상세 리포트 저장 ---
    print("--- 최종 결과 평가 및 저장 시작 ---")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. 모델 저장
    model_save_path = os.path.join(RESULTS_DIR, "qr_attention_model.keras")
    model.save(model_save_path)
    print(f"모델이 '{model_save_path}'에 저장되었습니다.")

    # 2. 훈련 과정 그래프 저장
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Training & Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Training & Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    history_plot_path = os.path.join(RESULTS_DIR, "training_history.png")
    plt.tight_layout()
    plt.savefig(history_plot_path)
    print(f"훈련 과정 그래프가 '{history_plot_path}'에 저장되었습니다.")
    plt.close()

    # 3. 검증 데이터에 대한 예측 및 평가
    print("검증 데이터로 최종 평가를 수행합니다...")
    
    # 검증 데이터셋 재생성 (소모 방지)
    val_ds_eval, _ = create_dataset(
        val_true_dir, val_false_dir, IMG_SIZE, BATCH_SIZE, augment=False
    )
    
    # 검증 데이터 추출
    X_val = np.concatenate([x for x, _, _ in val_ds_eval], axis=0)
    y_val = np.concatenate([y for _, y, _ in val_ds_eval], axis=0)
    
    # 예측 수행
    y_pred_prob = model.predict(X_val)
    y_pred = (y_pred_prob > 0.5).astype("int32")

    # 4. 분류 리포트 저장
    report = classification_report(
        y_val, y_pred, target_names=["False (위조)", "True (정품)"]
    )
    report_path = os.path.join(RESULTS_DIR, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("--- 분류 리포트 ---\n\n")
        f.write(report)
    print(f"분류 리포트가 '{report_path}'에 저장되었습니다.")
    print(report)

    # 5. 정규화된 혼동 행렬 저장
    cm = confusion_matrix(y_val, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=["False (위조)", "True (정품)"],
        yticklabels=["False (위조)", "True (정품)"],
    )
    plt.title("Normalized Confusion Matrix")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    cm_path = os.path.join(RESULTS_DIR, "normalized_confusion_matrix.png")
    plt.savefig(cm_path)
    print(f"정규화된 혼동 행렬이 '{cm_path}'에 저장되었습니다.")
    plt.close()

    # 6. ROC 커브 저장
    fpr, tpr, _ = roc_curve(y_val, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    roc_path = os.path.join(RESULTS_DIR, "roc_curve.png")
    plt.savefig(roc_path)
    print(f"ROC 커브가 '{roc_path}'에 저장되었습니다.")
    plt.close()

    print("모든 평가가 완료되었습니다!")

if __name__ == "__main__":
    main()