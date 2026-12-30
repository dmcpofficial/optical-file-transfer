import cv2

def find_cameras():
    print("Checking for cameras...")
    available_cameras = []
    for i in range(5):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) # standard Windows backend
        if cap.isOpened():
            print(f"Camera index {i} is available!")
            ret, frame = cap.read()
            if ret:
                print(f"Successfully read frame of size: {frame.shape}")
            cap.release()
            available_cameras.append(i)
        else:
            # Try without CAP_DSHOW
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                print(f"Camera index {i} is available!")
                ret, frame = cap.read()
                if ret:
                    print(f"Successfully read frame of size: {frame.shape}")
                cap.release()
                available_cameras.append(i)
    print("Available camera indices:", available_cameras)

if __name__ == "__main__":
    find_cameras()
