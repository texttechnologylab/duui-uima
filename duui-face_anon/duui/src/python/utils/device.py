import ctypes
from functools import lru_cache
import logging
from pathlib import Path


logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def cuda_available():
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int()
        return cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except (OSError, AttributeError):
        return False


def graphics_gpu_available():
    return cuda_available() or any(Path("/dev/dri").glob("renderD*"))


@lru_cache(maxsize=1)
def torch_device():
    import torch

    if torch.cuda.is_available():
        try:
            torch.empty(1, device="cuda")
            return "cuda"
        except RuntimeError:
            logger.warning("CUDA initialization failed; using CPU", exc_info=True)
    return "cpu"


class OnnxSession:
    def __init__(self, model):
        import onnxruntime as ort

        self.ort = ort
        self.model = model
        self.options = ort.SessionOptions()
        self.options.intra_op_num_threads = 2
        self.options.inter_op_num_threads = 1
        self.options.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        if cuda_available() and "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                ort.preload_dlls(directory="")
                providers.insert(0, "CUDAExecutionProvider")
            except Exception:
                logger.warning("CUDA libraries could not be loaded; using CPU", exc_info=True)
        try:
            self.session = self._create(providers)
        except Exception:
            if providers == ["CPUExecutionProvider"]:
                raise
            logger.warning("CUDA session initialization failed; using CPU", exc_info=True)
            self.session = self._create(["CPUExecutionProvider"])
        logger.info("ONNX inference uses %s", self.session.get_providers()[0])

    def _create(self, providers):
        return self.ort.InferenceSession(self.model, sess_options=self.options, providers=providers)

    def run(self, output_names, inputs):
        try:
            return self.session.run(output_names, inputs)
        except Exception:
            if "CUDAExecutionProvider" not in self.session.get_providers():
                raise
            logger.warning("CUDA inference failed; retrying on CPU", exc_info=True)
            self.session = self._create(["CPUExecutionProvider"])
            return self.session.run(output_names, inputs)

    def get_inputs(self):
        return self.session.get_inputs()

    def get_outputs(self):
        return self.session.get_outputs()

    def get_providers(self):
        return self.session.get_providers()
