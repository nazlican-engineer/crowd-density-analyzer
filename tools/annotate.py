import cv2

IMAGE_PATH = "data/evaluation/medium.jpg"
WINDOW_NAME = "Manual Annotation Tool"

image = cv2.imread(IMAGE_PATH)

# Tamamlanan kutuları saklayacağımız liste
boxes = []

# Çizim durumunu kontrol eden değişkenler
drawing = False
start_x, start_y = 0, 0


def mouse_callback(event, x, y, flags, param):

    global drawing, start_x, start_y

    # Fareye basıldığında
    if event == cv2.EVENT_LBUTTONDOWN:

        drawing = True
        start_x, start_y = x, y

    # Fare hareket ettiğinde
    elif event == cv2.EVENT_MOUSEMOVE and drawing:

        preview = draw_annotations()

        cv2.rectangle(
            preview,
            (start_x, start_y),
            (x, y),
            (0, 255, 255),
            2
        )

        cv2.imshow(WINDOW_NAME, preview)

    # Fare bırakıldığında
    elif event == cv2.EVENT_LBUTTONUP and drawing:

        drawing = False

        x1, x2 = sorted([start_x, x])
        y1, y2 = sorted([start_y, y])

        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))

        cv2.imshow(WINDOW_NAME, draw_annotations())

        print("İşaretlenen insan sayısı:", len(boxes))


def draw_annotations():

    annotated_image = image.copy()

    for index, box in enumerate(boxes, start=1):

        x1, y1, x2, y2 = box

        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_image,
            str(index),
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    return annotated_image


if image is None:
    print("Görüntü okunamadı!")

else:
    cv2.imshow(WINDOW_NAME, image)

    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    cv2.waitKey(0)
    cv2.destroyAllWindows()