import cv2
import numpy as np

from utils.device import OnnxSession


class SCRFDDetector:
    def __init__(self, model_path):
        self.session = OnnxSession(str(model_path))
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        if len(self.output_names) != 9:
            raise ValueError("Expected the SCRFD-10G model with nine outputs")
        self.input_size = 640
        self.centers = {}
        for stride in (8, 16, 32):
            y, x = np.mgrid[:self.input_size // stride, :self.input_size // stride]
            grid = np.stack([x, y], axis=-1).reshape(-1, 2) * stride
            self.centers[stride] = np.repeat(grid, 2, axis=0).astype(np.float32)

    def detect(self, rgb, threshold):
        height, width = rgb.shape[:2]
        scale = self.input_size / max(height, width)
        resized_width = max(1, int(width * scale))
        resized_height = max(1, int(height * scale))
        resized = cv2.resize(rgb, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        padded = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        padded[:resized_height, :resized_width] = resized
        # PIL supplies RGB, which is the model's channel order.
        blob = cv2.dnn.blobFromImage(padded, 1 / 128.0, mean=(127.5, 127.5, 127.5))
        outputs = self.session.run(self.output_names, {self.input_name: blob})
        boxes, scores = [], []
        for index, stride in enumerate((8, 16, 32)):
            confidence = outputs[index].reshape(-1)
            distances = outputs[index + 3].reshape(-1, 4) * stride
            selected = np.flatnonzero(confidence >= threshold)
            centers = self.centers[stride][selected]
            distances = distances[selected]
            corners = np.concatenate([
                centers - distances[:, :2], centers + distances[:, 2:],
            ], axis=1)
            corners[:, [0, 2]] *= width / resized_width
            corners[:, [1, 3]] *= height / resized_height
            corners[:, [0, 2]] = np.clip(corners[:, [0, 2]], 0, width)
            corners[:, [1, 3]] = np.clip(corners[:, [1, 3]], 0, height)
            for candidate, score in zip(corners, confidence[selected]):
                left, top, right, bottom = candidate
                if right > left and bottom > top:
                    boxes.append([float(left), float(top), float(right - left), float(bottom - top)])
                    scores.append(float(score))
        if not boxes:
            return []
        keep = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.4)
        return [boxes[int(index)] for index in np.asarray(keep).reshape(-1)]
