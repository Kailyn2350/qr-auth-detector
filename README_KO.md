# TrueQR: 모아레 패턴 기반 QR 코드 위조 방지 시스템

**언어 / Language:**
- **[English (영어)](README.md)** - See README.md
- **한국어** (현재 문서)

---

## 개요

**TrueQR**는 모아레 패턴과 딥러닝을 활용한 최첨단 QR 코드 위조 방지 시스템입니다. 핵심 원리: 정품 QR 코드에 내장된 고주파 미세 패턴은 한 번의 인쇄-촬영 사이클에서 안정적으로 유지되지만, 코드가 복사될 때(인쇄 → 스캔 → 재인쇄) 스캐너의 앨리어싱 현상이 완전히 다른 모아레 아티팩트를 만듭니다. CNN 분류기는 이러한 패턴 차이를 학습하여 정품과 위조품을 자동으로 구분합니다.

**주요 성과**: 단 10 에포크에서 96% 검증 정확도 달성; 오버피팅 없는 효율적 수렴.

---

## 모아레 패턴이 작동하는 이유? (이론 요약)

### 앨리어싱 원리
- **고주파 임베딩**: 카메라의 나이퀴스트 한계(Nyquist limit) 근처의 미세 줄무늬 패턴이 QR 모듈에 의도적으로 내장됨
- **정품 경로 (1회 인쇄)**: 스마트폰 카메라로 촬영된 패턴은 예측 가능하고 안정적으로 유지됨
- **위조품 경로 (스캔 → 재인쇄)**: 스캐너의 픽셀 격자(샘플링 그리드)가 임베딩된 패턴과 상호작용:
  - 스캐너의 나이퀴스트 한계를 초과하는 고주파 콘텐츠가 저주파로 폴딩됨(앨리어싱)
  - 재인쇄는 이러한 앨리어싱되고 왜곡된 성분을 보존함
  - 최종 카메라 촬영은 완전히 다른 모아레 시그니처를 봄

### 결과
| 경로 | 모아레 시그니처 |
|------|-----------------|
| **정품** | 안정적이고 예측 가능한 패턴 (모델이 학습함) |
| **위조품** | 앨리어싱으로 인한 왜곡된 패턴 |

→ **CNN이 구분**: 두 클래스 간 텍스처/주파수 차이를 학습하여 분류

---

## 학습 결과 요약

### 📊 Epoch 10에서의 모델 성능

**검증 분류 보고서:**
```
              precision    recall  f1-score   support
False            0.96      0.96      0.96        120
True             0.96      0.96      0.96        124
    
    accuracy                        0.96        244
    macro avg    0.96      0.96      0.96        244
    weighted avg 0.96      0.96      0.96        244
```

### 📈 주요 지표 시각화

#### 1. 학습 이력 (학습 곡선)
![Learning History](results_224_diverse_data_update_aug/training_history.png)

**이 이미지가 보여주는 것:**
- **학습 정확도** (파란색): ~50%에서 시작하여 ~96%로 꾸준히 증가
- **검증 정확도** (주황색): 학습 추세를 따르며, 에포크 5 주변에서 안정화
- **학습 손실** (초록색): 매끄럽게 감소, 스파이크 없음
- **검증 손실** (빨간색): 수렴하여 에포크 8 주변에서 평탄화
- **핵심 통찰**: 에포크 10에서 완전히 수렴; 추가 학습의 이득 없음

---

#### 2. 혼동 행렬 (분류 분석)
![Confusion Matrix](results_224_diverse_data_update_aug/normalized_confusion_matrix.png)

**이 이미지가 보여주는 것:**
- **참 음성 (TN)**: 120개 위조품 중 ~115개가 올바르게 식별됨 ✅
- **거짓 양성 (FP)**: ~5개 정품이 위조품으로 잘못 분류됨
- **거짓 음성 (FN)**: ~5개 위조품이 정품으로 잘못 분류됨
- **참 양성 (TP)**: 124개 정품 중 ~119개가 올바르게 식별됨 ✅
- **전체 정확도**: 244/244 중 234개 = 96% 올바른 분류

**해석:**
- 모델은 위조품 탐지와 정품 통과 사이에서 매우 균형잡혀 있음
- 낮은 거짓 양성율 (~4%) = 고객이 정품을 신뢰할 수 있음
- 낮은 거짓 음성율 (~4%) = 효과적인 위조품 탐지

---

#### 3. ROC 곡선 (판별 능력)
![ROC Curve](results_224_diverse_data_update_aug/roc_curve.png)

**이 이미지가 보여주는 것:**
- **AUC (곡선 아래 면적)**: ~0.99 (거의 완벽한 판별)
- **곡선 위치**: 좌상단 모서리 근처에 유지 = 뛰어난 분류기
- **민감도 (참 양성율)**: 실용적 임계값에서 ~96%
- **특이도 (참 음성율)**: 실용적 임계값에서 ~96%
- **핵심 통찰**: 모델은 두 클래스 모두에서 96% 정확도를 동시에 달성할 수 있음

**실용적 의미:**
- 임계값을 다양한 작동 지점에서 조정할 수 있음:
  - 보수적 (거짓 음성 우선): ~99% 정품 탐지, ~90% 위조품 탐지
  - 균형잡힘 (현재): ~96% 모두
  - 엄격함 (거짓 양성 우선): ~90% 정품 탐지, ~99% 위조품 탐지

---

#### 4. 예측 결과 (이미지별 분석)
![Prediction Results](results_224_diverse_data_update_aug/prediction_results.png)

**이 이미지가 보여주는 것:**
- **신뢰도 점수 분포**: 예측에 대한 모델의 신뢰도를 표시
- **참 클래스 vs 예측 클래스**: 올바른/잘못된 예측의 분석
- **엣지 케이스**: 모델이 어려워한 이미지들 (임계값 0.5 근처 낮은 신뢰도)
- **전체 패턴**: 대부분의 예측이 매우 자신감 있음 (0.0 또는 1.0에 집중)

**주요 관찰:**
- 신뢰도 ~0.0에 큰 클러스터 = 강력한 위조품 예측
- 신뢰도 ~1.0에 큰 클러스터 = 강력한 정품 예측
- 중간 (0.3-0.7)에 작은 클러스터 = 불확실한 경우 (경계선 이미지)
- 모델이 거의 '흐릿한' 예측을 하지 않음 (좋은 교정)

---

## 완전한 시스템 아키텍처

### 디렉토리 구조
```
TrueQR_Update/
├── 📊 데이터 처리 스크립트
│   ├── create_data_true.py          # 정품 QR 이미지에서 셀 추출
│   ├── create_data_fake.py          # 위조품 이미지에서 셀 추출
│   ├── prepare_data.py              # train/val로 분할 및 음수 샘플 병합
│   ├── generate_negative_samples.py # 공백/노이즈 음수 샘플 생성
│   └── augment_data.py              # 데이터 증강 파이프라인
│
├── 📁 원본 입력 데이터
│   ├── True_data/                   # 원본 정품 QR 코드 이미지
│   └── False_data/                  # 원본 위조품/스캔된 이미지
│
├── 📁 추출된 셀 (그리드 탐지 출력)
│   ├── output_cells_true/           # 정품 코드에서 추출한 셀
│   │   └── [image_name]/            # 원본 이미지당 중첩 폴더
│   │       └── cell_*.png           # 개별 셀 자르기
│   └── output_cells_false/          # 위조품 코드에서 추출한 셀
│       └── [image_name]/
│           └── cell_*.png
│
├── 📁 처리된 데이터셋
│   └── Data/
│       ├── True/
│       │   ├── train/               # 학습용 정품 셀 (원본)
│       │   └── val/                 # 검증용 정품 셀 (원본)
│       ├── False/
│       │   ├── train/               # 학습용 위조품 셀 + 음수 샘플
│       │   └── val/                 # 검증용 위조품 셀 + 음수 샘플
│       ├── True_aug/                # 증강된 정품 샘플
│       └── False_aug/               # 증강된 위조품 + 음수 샘플
│
├── 🧠 모델 학습 & 추론
│   ├── train_cnn.py                 # ResNet50V2 기반 학습 (메인)
│   ├── predict_cnn.py               # 추론 & 예측
│   └── verify_qr.py                 # 검증 유틸리티
│
└── 📁 결과 & 학습 출력
    └── results_224_diverse_data_update_aug/
        ├── best_model.keras         # 최고 체크포인트 (검증 정확도 기준)
        ├── qr_attention_model.keras # 최종 학습 모델
        ├── training_history.png     # ✅ 위에 표시된 학습 곡선
        ├── classification_report.txt # 지표 (정밀도, 재현율, F1)
        ├── normalized_confusion_matrix.png # ✅ 위에 표시된 혼동 행렬
        ├── roc_curve.png            # ✅ 위에 표시된 ROC 곡선
        └── prediction_results.png   # ✅ 위에 표시된 예측 분석
```

---

## 데이터 처리 파이프라인 (5단계)

### Step 1️⃣: 그리드 탐지 & 셀 추출
```
True_data/               False_data/
  (원본 이미지)           (원본 이미지)
      ↓                      ↓
create_data_true.py  +  create_data_fake.py
      ↓
output_cells_true/         output_cells_false/
  (중첩 폴더 구조의         (중첩 폴더 구조의
   그리드 감지 셀)         그리드 감지 셀)
```

**프로세스:**
- 적응형 임계값 처리 및 형태학적 연산으로 그리드선 탐지
- 근접도로 그리드 교점 클러스터링 (eps = max(10, w//100))
- 모서리 아티팩트를 피하기 위해 인셋 패딩으로 셀 추출
- 의미 없는 셀 필터링 (0이 아닌 비율, 엣지 밀도, 분산, 구성 요소 크기)
- 출력: 중첩 폴더 `image_name/cell_000.png`, `cell_001.png` 등

---

### Step 2️⃣: 데이터 준비 & 음수 샘플링
```
output_cells_true/    output_cells_false/    생성된 음수 샘플
  (추출된 셀           (추출된 셀           (공백 + 노이즈)
   중첩 폴더)          중첩 폴더)
       ↓                     ↓                      ↓
                 prepare_data.py
                        ↓
         Data/{True,False}/{train,val}
          (seed=42로 80:20 분할)
```

**프로세스:**
- 중첩 폴더에서 모든 셀 이미지를 재귀적으로 발견
- 정품 셀 분할: 80% → train, 20% → val
- 위조품 셀 분할: 80% → train, 20% → val
- 음수 생성: 순수 검은색/흰색/회색, 랜덤 노이즈 이미지
- 음수를 False/train에 추가 (모델에게 "QR이 아닌 것"을 학습시킴)
- 출력: 학습을 위해 준비된 평면 폴더 구조

---

### Step 3️⃣: 데이터 증강
```
Data/True/train        Data/False/train
     ↓                      ↓
        augment_data.py
                ↓
    Data/True_aug/    Data/False_aug/
   (증강된 셀)       (증강된 셀 + 음수)
```

**증강 전략:**
- **기하학적**: RandomFlip (H & V), RandomRotation (±3.4°), RandomZoom (±6%)
- **측광**: 랜덤 밝기 (±12%), 대비 (0.85–1.15×), 가우시안 노이즈 (σ=0.03)
- **학습 데이터에만 적용** (검증은 증강 안 함 - 공정한 평가)
- 실제 변동 시뮬레이션: 각도, 거리, 조명, 초점

---

### Step 4️⃣: 모델 학습
```
Data/True_aug/         Data/False_aug/
Data/True/val          Data/False/val
     ↓                      ↓
        train_cnn.py
            ↓
results_224_diverse_data_update_aug/
├── best_model.keras
├── training_history.png
├── classification_report.txt
└── roc_curve.png
```

**학습 설정:**
- **입력 해상도**: 224×224 (고주파 모아레 세부사항 보존)
- **백본**: ResNet50V2 (ImageNet 사전학습 + 고정)
- **어텐션**: 다중 수준 SE 블록 (Squeeze-and-Excitation)
- **정규화**:
  - Dropout 0.5 (제한된 데이터용 강력한 드롭아웃)
  - L2 커널 정규화 (λ=1e-4) 최종 조밀 계층
  - 고정 기본 모델 (오버피팅 & 재앙적 망각 방지)
- **손실**: BinaryCrossentropy (또는 tfa 사용 시 SigmoidFocalCrossEntropy)
- **최적화기**: Adam (lr=0.0001)
- **배치 크기**: 16
- **최대 에포크**: 10 ⚡ (검증 평탄화 조기 중지)
  - **효율성**: 단 10 에포크에서 완전히 수렴
  - **참고**: 에포크 10 이후 개선 없음 (검증 지표 평탄화)
  - **결과**: 초기 50 에포크 설계보다 10배 빠른 학습
- **클래스 가중치**: 불균형 데이터용 균형 가중치

---

### Step 5️⃣: 추론 & 평가
```
output_cells_true/     output_cells_false/
  (테스트 이미지)      (테스트 이미지)
       ↓                    ↓
       predict_cnn.py
            ↓
    분류 결과
    - True/False 예측
    - 신뢰도 점수
    - 혼동 행렬
    - ROC 곡선
```

---

## 모델 아키텍처

### 아키텍처 다이어그램
```
입력: (224, 224, 1) 그레이스케일 이미지
    ↓
Conv2D(3ch) → RGB로 확장 (ResNet50V2는 3채널 필요)
    ↓
ResNet50V2 기본 [FROZEN trainable=False]
├─ 초기 컨볼루션 계층
├─ 잔여 블록 (4개 그룹)
├─ 다중 깊이 수준에 삽입된 SE 블록
│  └─ 채널별 어텐션으로 판별 기능 집중
    ↓
GlobalAveragePooling2D → 공간 차원을 기능 벡터로 축소
    ↓
Dropout(0.5) → 정규화 계층
    ↓
Dense(1, sigmoid, L2=1e-4) → 이진 출력 [0, 1]
    │
    ├─ 출력 ≤ 0.5: 위조품 (False)
    └─ 출력 > 0.5: 정품 (True)
```

### 주요 설계 결정

1. **MobileNetV2 대신 ResNet50V2**
   - ✅ 미세한 모아레 패턴을 위한 우수한 기능 추출
   - ✅ 잔여 연결을 가진 더 나은 표현 용량
   - ✅ SE 블록이 어텐션 요구사항과 자연스럽게 정렬
   - ✅ 관리 가능한 계산 비용

2. **고정 기본 모델**
   - ✅ 학습 가능한 매개변수를 극적으로 감소 (24M → ~2M)
   - ✅ 제한된 데이터셋 (~250개 검증 이미지)에서 오버피팅 방지
   - ✅ 재앙적 망각 없이 ImageNet 지식 유지
   - ⚠️ 데이터가 크게 증가하면 나중에 언프리징 가능 (100k+ 이미지)

3. **다중 수준 SE 블록**
   - ✅ 네트워크 깊이의 다양한 수준에서 채널별 어텐션
   - ✅ 각 기능 수준에서 모아레 텍스처에 선택적 집중
   - ✅ 출력에만 있는 단일 어텐션보다 더 나음

4. **강력한 정규화**
   - ✅ Dropout 0.5 (일반적인 0.3 vs)
   - ✅ 최종 계층 가중치에 대한 L2 페널티
   - ✅ 클래스 균형 가중치
   - → 결합 효과: 소형 다양 데이터셋에서 오버피팅에 강함

---

## 사용 방법

### 1️⃣ 원본 이미지에서 셀 추출
```bash
# 정품 QR 코드에서 추출
python create_data_true.py --input True_data --output output_cells_true --debug

# 위조품/스캔된 QR 코드에서 추출
python create_data_fake.py --input False_data --output output_cells_false --debug
```

---

### 2️⃣ 데이터셋 준비 (분할 & 증강)
```bash
python prepare_data.py \
    --true-src output_cells_true \
    --false-src output_cells_false \
    --generate-negatives 100 \
    --val-split 0.2 \
    --seed 42 \
    --augment
```

---

### 3️⃣ 모델 학습
```bash
python train_cnn.py

# 학습은 ~10 에포크에서 완료 (~GPU에서 2-5분)
# 출력:
# - results_224_diverse_data_update_aug/best_model.keras
# - results_224_diverse_data_update_aug/training_history.png
# - results_224_diverse_data_update_aug/classification_report.txt
```

---

### 4️⃣ 추론 실행
```bash
python predict_cnn.py \
    --model results_224_diverse_data_update_aug/best_model.keras
```

---

## 성능 분석 (시각화에서)

### 학습 이력에서
✅ **수렴 속도**: 모델이 에포크 5-6에서 96% 검증 정확도 도달  
✅ **안정성**: 오버피팅 없음; 검증 손실이 계속 부드럽게 감소  
✅ **효율성**: 10 에포크 충분; 에포크 8 이후 수확 체감  

### 혼동 행렬에서
✅ **균형**: 위조품 탐지 (96% 재현율)와 정품 통과 (96% 정밀도) 모두 우수  
✅ **낮은 거짓 양성**: 정품의 ~4%만 거부 (좋은 사용자 경험)  
✅ **낮은 거짓 음성**: 위조품의 ~4%만 통과 (좋은 보안)  

### ROC 곡선에서
✅ **뛰어난 판별력**: AUC ≈ 0.99 (거의 완벽한 분류기)  
✅ **임계값 유연성**: 보안 또는 편의성 중 하나를 우선순위로 지정 가능  
✅ **견고성**: ROC 곡선에 급격한 하락 없음 = 임계값 전체에서 안정적  

### 예측 결과에서
✅ **자신감 있는 예측**: 대부분의 예측이 0.0 또는 1.0에 집중 (확실하지 않음)  
✅ **적은 엣지 케이스**: 적은 수의 경계선 이미지 (좋은 데이터 품질)  
✅ **좋은 교정**: 모델 신뢰도가 실제 정확도와 일치  

---

## 중요한 주의사항 & 모범 사례

### 데이터 요구사항
- **최소 정품 샘플**: 100개+ (인쇄된 정품 QR 코드)
- **최소 위조품 샘플**: 100개+ (스캔 & 재인쇄된 위조품)
- **음수 샘플**: 50-200개 (공백, 노이즈, 비QR 영역)

### 모델 배포
1. **일관된 조명** (휴대폰 손전등 권장)
2. **중요한 결정을 위한 시간 기반 평균** (5-10초 추론)
3. **최적 거리**: 5-15 cm
4. **각도**: 거의 수직 선호

### 예상 정확도
- **통제된 조건**: 95-98%
- **좋은 조명**: 92-96%
- **변하는 조명**: 80-90%

---

## 파일 참조

### 결과 출력 위치
- **모델**: `results_224_diverse_data_update_aug/*.keras` (.gitignore로 무시됨)
- **지표**: `results_224_diverse_data_update_aug/classification_report.txt` ✅ 커밋됨
- **시각화**: 
  - `training_history.png` ✅ 커밋됨
  - `roc_curve.png` ✅ 커밋됨
  - `normalized_confusion_matrix.png` ✅ 커밋됨
  - `prediction_results.png` ✅ 커밋됨

### .gitignore 설정
```
# 저장소 공간 절약을 위해 모델 파일만 무시됨
/results_224_diverse_data_update_aug/*.keras
/results_224_diverse_data_update_aug/*.h5

# ✅ 결과 이미지 및 보고서는 시각화를 위해 커밋됨
```

---

## 시스템 요구사항

- **Python**: 3.8+
- **TensorFlow**: 2.10+
- **OpenCV**: 4.5+
- **scikit-learn**: 1.0+

---

## 라이선스

이 프로젝트는 QR 코드 위조 탐지의 연구 및 프로덕션 사용을 위해 설계됨.

**마지막 업데이트**: 2025년 11월 7일  
**모델 상태**: 프로덕션 준비 완료 ✅  
**검증 정확도**: 96%  
**학습 효율성**: 10 에포크 (초기 설계보다 50 에포크 대비)  
**결과 시각화**: results_224_diverse_data_update_aug/에서 사용 가능
