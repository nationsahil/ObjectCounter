import tkinter as tk
from tkinter import Canvas, Label, Button
import cv2
import supervision as sv
from ultralytics import YOLO
import threading
from PIL import Image, ImageTk

class ObjectDetector:
    def __init__(self):
        self.model = YOLO('yolov8n.pt')
        self.model.fuse()
        self.cap = None
        self.box_annotator = sv.BoxAnnotator()
        self.object_counter = {}
        self.running = False
        self.thread = None
        self.frame = None
        self.lock = threading.Lock()

    def start(self):
        if not self.running:
            self.cap = cv2.VideoCapture(0)
            self.running = True
            self.thread = threading.Thread(target=self.run_detection, daemon=True)
            self.thread.start()

    def stop(self):
        if self.running:
            self.running = False
            if self.thread is not None:
                self.thread.join(timeout=1)
            if self.cap is not None:
                self.cap.release()
            self.cap = None

    def run_detection(self):
        while self.running and self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            results = self.model.track(frame, persist=True)[0]
            detections = sv.Detections.from_ultralytics(results)

            frame_counts = {}
            if detections.class_id is not None:
                for class_id in detections.class_id:
                    class_name = self.model.names[class_id]
                    frame_counts[class_name] = frame_counts.get(class_name, 0) + 1

            with self.lock:
                self.object_counter = frame_counts

            labels = [
                f"{self.model.names.get(class_id, 'Unknown')} {confidence:0.2f}"
                for *_, confidence, class_id, _
                in detections
            ]
            annotated_frame = self.box_annotator.annotate(
                scene=frame.copy(),
                detections=detections,
                labels=labels
            )

            with self.lock:
                self.frame = annotated_frame

    def get_frame(self):
        with self.lock:
            if self.frame is not None:
                return self.frame.copy()
            return None

    def get_counts(self):
        with self.lock:
            return self.object_counter.copy()

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Object Counter")

        self.detector = ObjectDetector()

        self.canvas = Canvas(root, width=640, height=480)
        self.canvas.pack()

        self.count_label = Label(root, text="Counts: ", font=("Helvetica", 14))
        self.count_label.pack()

        self.start_button = Button(root, text="Start", command=self.start)
        self.start_button.pack()

        self.stop_button = Button(root, text="Stop", command=self.stop)
        self.stop_button.pack()

        self.update_frame()

    def start(self):
        print("Start button pressed")
        self.detector.start()

    def stop(self):
        print("Stop button pressed")
        self.detector.stop()

    def on_closing(self):
        self.detector.stop()
        self.root.destroy()

    def update_frame(self):
        frame = self.detector.get_frame()
        counts = self.detector.get_counts()

        if frame is not None:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.photo = ImageTk.PhotoImage(image=Image.fromarray(frame))
            self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)

        count_text = ", ".join([f"{k}: {v}" for k, v in counts.items()])
        self.count_label.config(text=f"Counts: {count_text}")

        self.root.after(30, self.update_frame)


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
