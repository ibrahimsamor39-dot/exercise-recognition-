import cv2

for i in range(5):
    cap = cv2.VideoCapture(i)

    if cap.isOpened():
        print(f"Camera index {i} is working")

        ret, frame = cap.read()
        if ret:
            cv2.imshow(f"Camera {i}", frame)
            cv2.waitKey(2000)

        cap.release()
    else:
        print(f"Camera index {i} is not working")

cv2.destroyAllWindows()