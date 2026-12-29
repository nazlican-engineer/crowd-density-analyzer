#OpenCV
#-Görüntüyü okur
#-Dikdörtgen çizer
#-Metin ekler
#-Görüntüyü gösterir

#YOLO
#Nesne tespiti yapar
#İnsanların koordinatlarını belirler
#Güven skorlarını hesaplar
#Nesne sınıflarını tahmin eder.

import cv2
from src.reporting import save_density_report
from src.visualization import draw_density_overlay
from pathlib import Path
from src.visualization import draw_density_legend
from src.visualization import draw_grid_counts
from src.visualization import draw_grid
from src.config import GRID_ROWS, GRID_COLS
from src.visualization import draw_people_centers
from src.density import (
    calculate_people_centers,
    calculate_grid_counts
)
from src.config import (
    IMAGE_PATH,
    DISPLAY_WIDTH,
    DISPLAY_HEIGHT
)

from src.detector import load_model, detect_people

from src.visualization import (
    draw_detections,
    draw_people_count
)


def main():

    # Modeli yükle
    model = load_model()

    # Görüntüyü oku
    image = cv2.imread(IMAGE_PATH)

    if image is None:
        print("Görüntü okunamadı!")
        return

    # İnsanları tespit et
    boxes = detect_people(model, image)

    box_coordinates = boxes.xyxy.cpu().numpy()

    centers = calculate_people_centers(box_coordinates)

    grid_counts = calculate_grid_counts(
    image,
    centers,
    GRID_ROWS,
    GRID_COLS
    )

    print("Grid Counts:")
    print(grid_counts)

    print("Total Grid Count:", grid_counts.sum())
    report_path = save_density_report(grid_counts)
    print(f"Density report saved: {report_path}")
    print("Total Centers:", len(centers))
    # İnsan sayısını hesapla
    people_count = len(boxes)

    print("Tespit edilen insan sayısı:", people_count)

    # Tespit sonuçlarını görselleştir


    annotated_image = draw_density_overlay(
    image,
    grid_counts
)

    annotated_image = draw_detections(
    annotated_image,
    boxes
)

    # Merkez noktalarını çiz
    annotated_image = draw_people_centers(
    annotated_image,
    centers
    )

    annotated_image = draw_grid(
    annotated_image,
    GRID_ROWS,
    GRID_COLS
    )

    
    annotated_image = draw_grid_counts(
    annotated_image,
    grid_counts
   )

    # Toplam insan sayısını görüntüye yaz
    annotated_image = draw_people_count(
        annotated_image,
        people_count
    )


    annotated_image = draw_density_legend(
        annotated_image
    )

    output_dir = Path("outputs")

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "crowd_density_result.jpg"

    saved = cv2.imwrite(
    str(output_path),
    annotated_image
)

    if saved:
     print(f"Result saved: {output_path}")
    else:
     print("Result could not be saved.")

    resized_image = cv2.resize(
        annotated_image,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT)
    )

    # Görüntüyü boyutlandır
    display_image = cv2.resize(
        annotated_image,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    # Görüntüyü göster
    cv2.imshow("Crowd Density Analyzer", display_image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()