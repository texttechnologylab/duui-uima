import cv2
import numpy as np

from utils.device import OnnxSession


class UltraFaceDetector:
    def __init__(self, model_path):
        self.session = OnnxSession(str(model_path))
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, rgb, threshold):
        height, width = rgb.shape[:2]
        # The RFB-640 model expects RGB at 640x480, normalized with mean 127.
        blob = cv2.dnn.blobFromImage(rgb, 1 / 128.0, (640, 480), (127, 127, 127))
        confidence, predictions = self.session.run(["scores", "boxes"], {self.input_name: blob})
        confidence = confidence[0, :, 1]
        selected = np.flatnonzero(confidence >= threshold)
        corners = predictions[0, selected].copy()
        corners[:, [0, 2]] = np.clip(corners[:, [0, 2]], 0, 1) * width
        corners[:, [1, 3]] = np.clip(corners[:, [1, 3]], 0, 1) * height
        boxes, scores = [], []
        for candidate, score in zip(corners, confidence[selected]):
            left, top, right, bottom = candidate
            if right > left and bottom > top:
                boxes.append([float(left), float(top), float(right - left), float(bottom - top)])
                scores.append(float(score))
        if not boxes:
            return []
        keep = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.3, top_k=200)
        return [boxes[int(index)] for index in np.asarray(keep).reshape(-1)]
