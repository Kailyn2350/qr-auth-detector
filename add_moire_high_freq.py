# 운영체제의 파일 및 디렉토리 관련 기능을 사용하기 위해 'os' 모듈을 불러옵니다.
import os

# 이미지 처리 라이브러리인 Pillow에서 이미지 생성/열기(Image)와
# 이미지에 그림 그리기(ImageDraw) 기능을 불러옵니다.
from PIL import Image, ImageDraw

# PDF 생성 라이브러리
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

# --- 디렉토리 설정 ---
# 원본 이미지들이 들어있는 폴더의 이름을 'originals'로 지정합니다.
source_dir = "originals"
# 결과 이미지를 저장할 폴더의 이름을 'moire_images_clean'로 지정합니다.
output_dir = "moire_images_clean"
# PDF를 저장할 폴더
pdf_dir = "moire_pdf"

# --- 주파수 설정 (높을수록 더 촘촘한 패턴) ---
# 픽셀 간격: 작을수록 더 높은 주파수입니다.
# 더 정렬된 깔끔한 패턴: 2픽셀 간격 (매우 높은 주파수)
frequency_spacing = 2  # 픽셀 단위

# 패턴의 불투명도 (0-255, 클수록 더 진함)
alpha_value = 80  # 적절한 불투명도로 간섭 무늬 표현

# --- PDF 격자 설정 ---
# 한 페이지에 배치할 이미지의 행과 열 개수
grid_rows = 5      # 5행
grid_cols = 5      # 5열 (총 25개 이미지가 한 페이지에 들어감)
# grid_rows = 10, grid_cols = 10으로 설정하면 10x10 배치 가능

# --- 출력 폴더 생성 ---
for folder in [output_dir, pdf_dir]:
    if not os.path.exists(folder):
        os.makedirs(folder)

# --- 처리할 이미지 파일 목록 가져오기 ---
# 'originals' 폴더 내의 모든 파일 목록을 가져와서,
# 파일 이름이 '.png'로 끝나는 파일만 골라 리스트로 만듭니다.
image_files = [f for f in os.listdir(source_dir) if f.endswith(".png")]

# --- 처리된 이미지들을 저장할 리스트 ---
processed_images = []

# --- 각 이미지에 대해 패턴 적용 작업 반복 ---
for filename in image_files:
    # --- 원본 이미지 열기 및 준비 ---
    img_path = os.path.join(source_dir, filename)
    original_image = Image.open(img_path).convert("RGBA")
    width, height = original_image.size

    # --- 투명한 캔버스 생성 ---
    # 깔끔한 2개의 직교 패턴만 사용 (정렬된 격자 무늬)
    moire_overlay = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    overlay_draw = ImageDraw.Draw(moire_overlay)

    # --- 패턴 1: 수평선 (0도) ---
    # 깔끔한 수평 줄무늬
    for i in range(0, height, frequency_spacing):
        overlay_draw.line([(0, i), (width, i)], fill=(0, 0, 0, alpha_value), width=1)

    # --- 패턴 2: 수직선 (90도) ---
    # 깔끔한 수직 줄무늬 - 수평선과 수직선이 만나서 정렬된 격자 패턴 형성
    for i in range(0, width, frequency_spacing):
        overlay_draw.line([(i, 0), (i, height)], fill=(0, 0, 0, alpha_value), width=1)

    # --- 원본 이미지와 모아레 패턴 합성 ---
    final_image = Image.alpha_composite(original_image, moire_overlay)

    # --- PNG 이미지 저장 ---
    png_output_path = os.path.join(output_dir, filename)
    final_image.save(png_output_path)

    # --- RGB로 변환하여 리스트에 추가 (PDF 생성용) ---
    rgb_image = final_image.convert("RGB")
    processed_images.append((filename, rgb_image, width, height))

# --- 모든 이미지를 하나의 PDF로 생성 (격자 배치, A4 용지 사이즈) ---
if processed_images:
    # A4 용지 크기 (단위: 포인트, 1 inch = 72 points)
    a4_width, a4_height = A4  # A4: 595 x 842 포인트
    
    # 첫 번째 이미지의 크기 기준
    first_img_name, first_img, first_width, first_height = processed_images[0]
    
    # A4 용지 내 여백
    margin = 20  # 상하좌우 여백
    padding = 5  # 이미지 간 간격
    
    # A4 내에서 사용 가능한 영역
    available_width = a4_width - (margin * 2)
    available_height = a4_height - (margin * 2)
    
    # 격자 크기에 따른 이미지 스케일 계산
    img_width_scaled = (available_width - (padding * (grid_cols + 1))) / grid_cols
    img_height_scaled = (available_height - (padding * (grid_rows + 1))) / grid_rows
    
    # 실제 이미지의 종횡비를 유지하면서 스케일 조정
    aspect_ratio = first_width / first_height
    
    # 높이 기준으로 너비를 결정하거나 너비 기준으로 높이를 결정
    if img_width_scaled / img_height_scaled > aspect_ratio:
        img_height_scaled = img_height_scaled
        img_width_scaled = img_height_scaled * aspect_ratio
    else:
        img_width_scaled = img_width_scaled
        img_height_scaled = img_width_scaled / aspect_ratio
    
    # 한 페이지에 들어갈 이미지 개수
    images_per_page = grid_rows * grid_cols
    
    # PDF 파일 생성 (A4 사이즈)
    pdf_output_path = os.path.join(pdf_dir, "all_moire_patterns.pdf")
    pdf_canvas = canvas.Canvas(pdf_output_path, pagesize=A4)
    
    # 이미지를 페이지에 배치
    for page_idx in range((len(processed_images) - 1) // images_per_page + 1):
        # 현재 페이지에 배치할 이미지들의 인덱스 범위
        start_idx = page_idx * images_per_page
        end_idx = min(start_idx + images_per_page, len(processed_images))
        
        # 현재 페이지에 이미지 배치
        for local_idx, img_idx in enumerate(range(start_idx, end_idx)):
            img_name, img, _, _ = processed_images[img_idx]
            
            # 격자에서의 행과 열 위치 계산
            row = local_idx // grid_cols
            col = local_idx % grid_cols
            
            # x, y 좌표 계산 (여백과 패딩 포함, 위에서부터 정렬)
            x = margin + (col * (img_width_scaled + padding)) + padding
            y = a4_height - margin - ((row + 1) * (img_height_scaled + padding))
            
            # 임시 PNG 파일로 저장
            base_filename = os.path.splitext(img_name)[0]
            temp_img_path = os.path.join(pdf_dir, f"temp_{base_filename}.png")
            img.save(temp_img_path)
            
            # PDF에 이미지 그리기
            pdf_canvas.drawImage(temp_img_path, x, y, width=img_width_scaled, height=img_height_scaled)
            
            # 임시 파일 삭제
            if os.path.exists(temp_img_path):
                os.remove(temp_img_path)
        
        # 마지막 페이지가 아니면 새 페이지 추가
        if page_idx < ((len(processed_images) - 1) // images_per_page):
            pdf_canvas.showPage()
    
    # 최종 PDF 저장
    pdf_canvas.save()

# --- 작업 완료 메시지 출력 ---
print(f"Processed {len(image_files)} images.")
print(f"PNG images saved to '{output_dir}'.")
print(f"PDF with {grid_rows}x{grid_cols} grid layout: '{os.path.join(pdf_dir, 'all_moire_patterns.pdf')}'")
print(f"Pattern frequency spacing: {frequency_spacing} pixels (높은 주파수)")
print(f"Clean grid pattern applied (정렬된 격자 무늬)")
print(f"Total pages in PDF: {(len(image_files) - 1) // (grid_rows * grid_cols) + 1}")
