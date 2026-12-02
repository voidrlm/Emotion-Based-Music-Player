import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise SystemExit("Error: could not open webcam.")

while True:
    ok, img = cap.read()
    if not ok:
        print("Error: failed to capture frame.")
        break
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cv2.putText(img, f"Faces: {len(faces)}  (Esc/q to quit)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("Face Detection", img)
    if cv2.waitKey(30) & 0xFF in (27, ord("q")):
        break

cap.release()
cv2.destroyAllWindows()
