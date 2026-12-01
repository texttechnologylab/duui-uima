public class UltraFaceTest extends FaceRedactionTest {

    @Override
    protected String endpoint() {
        return System.getProperty("duui.ultraface.url",
                System.getenv().getOrDefault("DUUI_ULTRAFACE_URL", "http://127.0.0.1:9714"));
    }

    @Override
    protected String modelName() {
        return "ultraface";
    }

    @Override
    protected String modelVersion() {
        return "rfb-640-dffdddda9794";
    }

    @Override
    protected String modelSource() {
        return "https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/blob/dffdddda9794a50607cba8f318507a28c1c27cab/models/onnx/version-RFB-640.onnx";
    }
}
