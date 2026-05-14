import cv2
from ultralytics import YOLO

hazir_model = YOLO('yolov8n.pt') 
kalem_modeli = YOLO('kalem.pt')  
fare_modeli = YOLO('fare.pt')   

kamera = cv2.VideoCapture(0)

print("Sistem hazır! Çıkmak için 'q' tuşuna basın.")

while True:
    basarili_mi, kare = kamera.read()
    if not basarili_mi:
        break

    sonuc_hazir = hazir_model.predict(kare, verbose=False, conf=0.65, classes=list(range(1, 80)))
    kare = sonuc_hazir[0].plot() 

    sonuc_kalem = kalem_modeli.predict(kare, verbose=False, conf=0.20)
    kare = sonuc_kalem[0].plot()

    sonuc_fare = fare_modeli.predict(kare, verbose=False, conf=0.20)
    kare = sonuc_fare[0].plot()

    cv2.imshow("Sistem Analizi - Final Projesi", kare)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

kamera.release()
cv2.destroyAllWindows()