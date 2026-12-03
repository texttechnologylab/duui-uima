public class SCRFDTest extends FaceRedactionTest {

    @Override
    protected String endpoint() {
        return System.getProperty("duui.scrfd.url",
                System.getenv().getOrDefault("DUUI_SCRFD_URL", "http://127.0.0.1:9714"));
    }

    @Override
    protected String modelName() {
        return "scrfd";
    }

    @Override
    protected String modelVersion() {
        return "10g-onnx-v0.7";
    }

    @Override
    protected String modelSource() {
        return "https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip";
    }
}
