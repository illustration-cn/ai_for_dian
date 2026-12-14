import cv2


video_path = "videos/demo.mp4"
capture = cv2.VideoCapture(video_path)

# 当前代码没有先检查 capture.isOpened()，读取失败时也没有解释具体原因。
while True:
    ok, frame = capture.read()
    if not ok:
        break
    cv2.imshow("video", frame)
    if cv2.waitKey(25) & 0xFF == ord("q"):
        break

capture.release()
cv2.destroyAllWindows()
