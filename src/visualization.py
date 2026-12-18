import cv2


def draw_detections(image, boxes):

    annotated_image = image.copy()

    for box in boxes:

        # Bounding box koordinatlarını al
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

    return annotated_image


def draw_people_count(image, people_count):

    cv2.putText(
        image,
        f"People Count: {people_count}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 0, 255),
        3
    )

    return image