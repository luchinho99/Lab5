from picamera2 import Picamera2
from ultralytics import YOLO
import cv2
import time
     
model = YOLO("yolo11n.pt")
CONFIDENCE_THRESHOLD = 0.3
TARGET_OBJECT = "cell phone"
     
camera = Picamera2()
     
config = camera.create_preview_configuration(
    main={
        "size": (640, 480),
        "format": "RGB888"
    }
)
     
camera.configure(config)
camera.start()
time.sleep(2)
    
while True:
    
     frame = camera.capture_array()
  
     results = model(
         frame,
         conf=CONFIDENCE_THRESHOLD,
          verbose=False
    )

     persons = 0
     for box in results[0].boxes:
         class_id = int(box.cls[0])
         name = model.names[class_id]
         confidence = float(box.conf[0])
         if name == "person" and confidence >= CONFIDENCE_THRESHOLD:
             print("WYKRYTO CZLOWIEKA!")
             persons += 1
         if name == TARGET_OBJECT:
             print("OBJECT DETECTED")
     print(f"Liczba osob: {persons}")
    
     annotated_frame = results[0].plot()
     
     cv2.imshow(
        "YOLO - Raspberry Pi",
        annotated_frame
    )
     
     if cv2.waitKey(1) & 0xFF == ord("q"):
        break
   
camera.stop()
cv2.destroyAllWindows()
