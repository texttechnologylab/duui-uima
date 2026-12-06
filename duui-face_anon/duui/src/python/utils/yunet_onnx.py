import cv2
import numpy as np
import onnx

from utils.device import OnnxSession


class YuNetDetector:
    def __init__(self, model_path):
        model = onnx.load(str(model_path))
        for dim, name in zip(model.graph.input[0].type.tensor_type.shape.dim[2:], ["height", "width"]):
            dim.ClearField("dim_value")
            dim.dim_param = name
        for output in model.graph.output:
            dim = output.type.tensor_type.shape.dim[1]
            dim.ClearField("dim_value")
            dim.dim_param = "anchors_" + output.name.rsplit("_", 1)[-1]
        self.session = OnnxSession(model.SerializeToString())
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, rgb, threshold):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        pad_height = (height + 31) // 32 * 32
        pad_width = (width + 31) // 32 * 32
        padded = cv2.copyMakeBorder(bgr, 0, pad_height - height, 0, pad_width - width,
                                    cv2.BORDER_CONSTANT, value=0)
        names = [kind + "_" + str(stride) for kind in ["cls", "obj", "bbox"] for stride in [8, 16, 32]]
        outputs = dict(zip(names, self.session.run(names, {self.input_name: cv2.dnn.blobFromImage(padded)})))
        boxes, scores = [], []
        for stride in [8, 16, 32]:
            cls = outputs["cls_" + str(stride)].reshape(-1)
            obj = outputs["obj_" + str(stride)].reshape(-1)
            regression = outputs["bbox_" + str(stride)].reshape(-1, 4)
            confidence = np.sqrt(np.clip(cls, 0, 1) * np.clip(obj, 0, 1))
            indices = np.flatnonzero(confidence >= threshold)
            cols = pad_width // stride
            for index in indices:
                dx, dy, dw, dh = regression[index]
                w, h = np.exp(dw) * stride, np.exp(dh) * stride
                cx = (index % cols + dx) * stride
                cy = (index // cols + dy) * stride
                boxes.append([float(cx - w / 2), float(cy - h / 2), float(w), float(h)])
                scores.append(float(confidence[index]))
        if not boxes:
            return []
        keep = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.3, top_k=5000)
        return [boxes[int(index)] for index in np.asarray(keep).reshape(-1)]
