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

    # İnsan sayısını hesapla
    people_count = len(boxes)

    print("Tespit edilen insan sayısı:", people_count)

    # Tespit sonuçlarını görselleştir
    annotated_image = draw_detections(image, boxes)

    # Toplam insan sayısını görüntüye yaz
    annotated_image = draw_people_count(
        annotated_image,
        people_count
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