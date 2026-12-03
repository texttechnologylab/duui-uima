import cv2
import numpy as np

from utils.device import OnnxSession


class RetinaFaceDetector:
    def __init__(self, model_path):
        self.session = OnnxSession(str(model_path))
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, rgb, threshold):
        scale = min(1.0, 1980 / max(rgb.shape[:2]))
        if scale < 1:
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        height, width = rgb.shape[:2]
        outputs = self.session.run(None, {self.input_name: rgb[np.newaxis].astype(np.float32)})
        boxes, scores = [], []
        # The exported ResNet50 model uses two anchors at each of three strides.
        for level, (stride, sizes) in enumerate([(32, [512, 256]), (16, [128, 64]), (8, [32, 16])]):
            confidence = outputs[level * 3][0, :, :, 2:].reshape(-1)
            deltas = outputs[level * 3 + 1][0]
            rows, cols = deltas.shape[:2]
            deltas = deltas.reshape(rows, cols, 2, 4)
            x, y = np.meshgrid(np.arange(cols) * stride + 7.5, np.arange(rows) * stride + 7.5)
            centers = np.stack([x, y], axis=-1)[:, :, np.newaxis, :]
            anchor_sizes = np.array(sizes)[np.newaxis, np.newaxis, :, np.newaxis]
            predicted_center = centers + deltas[..., :2] * anchor_sizes
            predicted_size = np.exp(deltas[..., 2:]) * anchor_sizes
            corners = np.concatenate([
                predicted_center - (predicted_size - 1) / 2,
                predicted_center + (predicted_size - 1) / 2,
            ], axis=-1).reshape(-1, 4)
            corners[:, [0, 2]] = np.clip(corners[:, [0, 2]], 0, width - 1)
            corners[:, [1, 3]] = np.clip(corners[:, [1, 3]], 0, height - 1)
            for index in np.flatnonzero(confidence >= threshold):
                left, top, right, bottom = corners[index] / scale
                if right > left and bottom > top:
                    boxes.append([float(left), float(top), float(right - left), float(bottom - top)])
                    scores.append(float(confidence[index]))
        if not boxes:
            return []
        keep = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.4)
        return [boxes[int(index)] for index in np.asarray(keep).reshape(-1)]
