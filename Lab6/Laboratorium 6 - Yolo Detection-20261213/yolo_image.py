from ultralytics import YOLO
    
model = YOLO("yolo11n.pt")
     
results = model("image.jpg")
result = results[0]
persons = 0
for box in result.boxes:
    class_id = int(box.cls[0])
    class_name = model.names[class_id]
    if class_name == "person":
        print("WYKRYTO CZLOWIEKA!")
        persons += 1
print(f"Liczba osob: {persons}")

result.show()
result.save(filename="result.jpg")
