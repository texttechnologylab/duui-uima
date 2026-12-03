public class YuNetTest extends FaceRedactionTest {

    @Override
    protected String endpoint() {
        return System.getProperty("duui.yunet.url",
                System.getenv().getOrDefault("DUUI_YUNET_URL", "http://127.0.0.1:9714"));
    }

    @Override
    protected String modelName() {
        return "yunet";
    }

    @Override
    protected String modelVersion() {
        return "2023mar";
    }

    @Override
    protected String modelSource() {
        return "https://github.com/opencv/opencv_zoo/blob/"
                + "f12e12798e8314f7c074a6656816c048dcc95b7a/"
                + "models/face_detection_yunet/face_detection_yunet_2023mar.onnx";
    }
}
