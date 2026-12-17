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
from ultralytics import YOLO

# Modeli yükle
model = YOLO("yolo11n.pt")

# Görüntüyü oku
image = cv2.imread("data/sample.jpg")

if image is None:
    print("Görüntü okunamadı!")
else:
    CONFIDENCE_THRESHOLD = 0.03
    # İnsanları tespit ediyoruz
    results = model(
    image,
    classes=[0],
    conf=CONFIDENCE_THRESHOLD
    #iou=0.05 varsayılan IOU değerini kullandığımızda daha fazla insan tespit ediyoruz
    )

    # Tespit edilen kutuları alıyoruz
    boxes = results[0].boxes

    # İnsan sayısını hesaplıyoruz
    people_count = len(boxes)

    print("Tespit edilen insan sayısı:", people_count)

    annotated_image = image.copy()

    for box in boxes:

        # Bounding box koordinatlarını alıyoruz
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        # Güven skorunu al
        confidence = float(box.conf[0])

        # İnsan etrafına kutu çiz
        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Güven skorunu yaz
        cv2.putText(
            annotated_image,
            f"{confidence:.2f}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    # Toplam insan sayısını görüntüye yaz
    cv2.putText(
        annotated_image,
        f"People Count: {people_count}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 0, 255),
        3
    )

    # Görüntüyü ekrana uygun boyuta getir
    display_image = cv2.resize(
        annotated_image,
        (960, 640),
        interpolation=cv2.INTER_AREA
    )

    cv2.imshow("Crowd Density Analyzer", display_image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()