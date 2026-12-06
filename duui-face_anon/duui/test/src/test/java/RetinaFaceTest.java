public class RetinaFaceTest extends FaceRedactionTest {

    @Override
    protected String endpoint() {
        return System.getProperty("duui.retinaface.url",
                System.getenv().getOrDefault("DUUI_RETINAFACE_URL", "http://127.0.0.1:9714"));
    }

    @Override
    protected String modelName() {
        return "retinaface";
    }

    @Override
    protected String modelVersion() {
        return "resnet50-onnx-v1.0";
    }

    @Override
    protected String modelSource() {
        return "https://github.com/serengil/deepface_models/releases/download/v1.0/retinaface.onnx";
    }
}
