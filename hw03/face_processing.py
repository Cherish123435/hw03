import face_recognition
import cv2
import numpy as np
import os

class FaceProcessor:
    def __init__(self, known_faces_dir="../data/known_faces"):
        self.known_faces_dir = known_faces_dir
        self.known_encodings = []
        self.known_names = []
        self._load_known_faces()

    def _load_known_faces(self):
        if not os.path.exists(self.known_faces_dir):
            os.makedirs(self.known_faces_dir, exist_ok=True)
            return

        for fname in os.listdir(self.known_faces_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                name = os.path.splitext(fname)[0]
                path = os.path.join(self.known_faces_dir, fname)
                img = face_recognition.load_image_file(path)
                encs = face_recognition.face_encodings(img)
                if encs:
                    self.known_encodings.append(encs[0])
                    self.known_names.append(name)

    def detect_faces(self, img_rgb):
        return face_recognition.face_locations(img_rgb)

    def encode_faces(self, img_rgb, face_locations):
        return face_recognition.face_encodings(img_rgb, face_locations)

    def recognize(self, face_encodings):
        names = []
        for enc in face_encodings:
            matches = face_recognition.compare_faces(self.known_encodings, enc)
            name = "Unknown"
            if True in matches:
                dists = face_recognition.face_distance(self.known_encodings, enc)
                best_idx = np.argmin(dists)
                if matches[best_idx]:
                    name = self.known_names[best_idx]
            names.append(name)
        return names

    def draw_boxes(self, img_bgr, locations, names):
        out = img_bgr.copy()
        for (top, right, bottom, left), name in zip(locations, names):
            cv2.rectangle(out, (left, top), (right, bottom), (0, 0, 255), 2)
            cv2.rectangle(out, (left, bottom - 25), (right, bottom), (0, 0, 255), cv2.FILLED)
            cv2.putText(out, name, (left + 4, bottom - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return out