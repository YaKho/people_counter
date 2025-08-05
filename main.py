import cv2
import pandas as pd
from ultralytics import YOLO
from tracker import Tracker
import cvzone
import numpy as np
import time

# Initialize YOLO model
model = YOLO('yolov8s.pt')
model.to('cuda')

def people_counter(event, x, y, flags, param):
    if event == cv2.EVENT_MOUSEMOVE:
        print([x, y])

def load_class_list(file_path):
    with open(file_path, "r") as file:
        return file.read().split("\n")

def process_frame(frame, model, class_list, tracker, area1, area2, going_out, going_in, counter1, counter2):
    frame = cv2.resize(frame, (1020, 500))

    # inference to GPU
    results = model.predict(frame, device='cuda')
    boxes_data = results[0].boxes.data.cpu() # move boxes to CPU before pandas

    # # to CPU
    # results = model.predict(frame)
    # boxes_data = results[0].boxes.data

    px = pd.DataFrame(boxes_data).astype("float")

    detected_objects = []
    for _, row in px.iterrows():
        x1, y1, x2, y2, _, d = map(int, row)
        if 'person' in class_list[d]:
            detected_objects.append([x1, y1, x2, y2])

    objects_bbs_ids = tracker.update(detected_objects)

    for bbox in objects_bbs_ids:
        x3, y3, x4, y4, obj_id = bbox
        if cv2.pointPolygonTest(np.array(area2, np.int32), (x4, y4), False) >= 0:
            going_out[obj_id] = (x4, y4)
        if obj_id in going_out and cv2.pointPolygonTest(np.array(area1, np.int32), (x4, y4), False) >= 0:
            cv2.circle(frame, (x4, y4), 4, (0, 255, 0), -1)
            cv2.rectangle(frame, (x3, y3), (x4, y4), (255, 255, 255), 2)
            cvzone.putTextRect(frame, f'{obj_id}', (x3, y3), 1, 1)
            if obj_id not in counter1:
                counter1.append(obj_id)

        if cv2.pointPolygonTest(np.array(area1, np.int32), (x4, y4), False) >= 0:
            going_in[obj_id] = (x4, y4)
        if obj_id in going_in and cv2.pointPolygonTest(np.array(area2, np.int32), (x4, y4), False) >= 0:
            cv2.circle(frame, (x4, y4), 4, (0, 255, 0), -1)
            cv2.rectangle(frame, (x3, y3), (x4, y4), (255, 0, 0), 2)
            cvzone.putTextRect(frame, f'{obj_id}', (x3, y3), 1, 1)
            if obj_id not in counter2:
                counter2.append(obj_id)

    return frame, len(counter2), len(counter1)


def main():
    cv2.namedWindow('people_counter')
    cv2.setMouseCallback('people_counter', people_counter)
    # cap = cv2.VideoCapture('C:/work/people_counter/video/video.mp4')
    cap = cv2.VideoCapture('rtsp://admin:Password1!@192.168.243.33:554/cam/realmonitor?channel=1&subtype=0')

    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    class_list = load_class_list("coco.txt")
    tracker = Tracker()

    going_out, going_in = {}, {}
    counter1, counter2 = [], []

    fps = cap.get(cv2.CAP_PROP_FPS)
    # delay = int(1000 / fps)
    delay = 1

    ret, frame = cap.read()
    
    if not ret:
        print("Error: Couldn't read the first frame.")
        return
    
    frame = cv2.resize(frame, (1020, 500))

    frame_height, frame_width = frame.shape[:2]
    y_center = frame_height // 2

    area1 = [(0, y_center - 40), (frame_width, y_center - 40), (frame_width, y_center - 10), (0, y_center - 10)]
    area2 = [(0, y_center + 10), (frame_width, y_center + 10), (frame_width, y_center + 40), (0, y_center + 40)]


    # recorder = cv2.VideoWriter(
    #     'C:/work/people_counter/video/record.mp4',
    #     cv2.VideoWriter_fourcc(*'mp4v'),
    #     fps,
    #     (frame_width, frame_height),
    #     True
    # )

    while True:
        start_time = time.time()
        current_frame = frame.copy()

        # current_frame = cv2.resize(current_frame, (1020, 500))

        current_frame, out_count, in_count = process_frame(
            current_frame, model, class_list, tracker,
            area1, area2, going_out, going_in, counter1, counter2
        )

        cv2.putText(current_frame, f'In: {in_count}', (20, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(current_frame, f'Out: {out_count}', (20, 100), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2)
        cv2.polylines(current_frame, [np.array(area1, np.int32)], True, (0, 255, 0), 2)
        cv2.polylines(current_frame, [np.array(area2, np.int32)], True, (0, 255, 0), 2)

        # recorder.write(current_frame)
        cv2.imshow("people_counter", current_frame)

        # elapsed = int((time.time() - start_time) * 1000)

        # # print(f"elapsed = {elapsed} ms")

        # full_delay = delay - elapsed

        if cv2.waitKey(delay) & 0xFF == 27:
            break

        ret, frame = cap.read()
        if not ret:
            print("Reached the end of the video or encountered an error.")
            break

    # recorder.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()