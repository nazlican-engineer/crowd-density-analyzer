import cv2 #openCV kütüphanesini okuyoruz

# Görüntüyü okuyoruz
image = cv2.imread("data/sample.jpg")

# Görüntünün okunup okunmadığını kontrol ediyoruz
if image is None:
    print("Görüntü okunamadı!")
else:
    print("Görüntü başarıyla okundu.")
    print("Görüntü boyutları:", image.shape)
    print("Veri tipi:", type(image))
    print("Boyut sayısı:", image.ndim)
    print("Piksel veri tipi:", image.dtype)
    print("Toplam kanal elemanı:", image.size)
    print("İlk pikselin BGR değeri:", image[0, 0])
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    print("Gri görüntü boyutları:", gray_image.shape)
    print("Gri görüntü boyut sayısı:", gray_image.ndim)
    print("Gri görüntü ilk pikseli:", gray_image[0, 0])

    cv2.imshow("Grayscale Image", gray_image)
    # Görüntüyü ekranda göster
    cv2.imshow("Original Image", image)
    # Görüntüyü yeniden boyutlandır
    resized_image = cv2.resize(
    image, (960, 640),
    interpolation=cv2.INTER_AREA
    )

    print("Yeni görüntü boyutları:", resized_image.shape)

    cv2.imshow("Resized Image", resized_image)
    # Orijinal görüntünün kopyasını oluşturuyoruz
    annotated_image = resized_image.copy()

     # Görüntü üzerine dikdörtgen çiziyoruz
    cv2.rectangle(
    annotated_image,
    (100, 100),
    (250, 400),
    (0, 255, 0),
    3
    )
    # Görüntü üzerine metin ekliyoruz
    cv2.putText(
    annotated_image,
    "Person",
    (100, 90),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 255, 0),
    2
    )
    cv2.imshow("Annotated Image", annotated_image)





    cv2.waitKey(0)
    cv2.destroyAllWindows()