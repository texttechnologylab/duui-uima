public class DefaceTest extends FaceRedactionTest {

    @Override
    protected String endpoint() {
        return System.getProperty("duui.deface.url",
                System.getenv().getOrDefault("DUUI_DEFACE_URL", "http://127.0.0.1:9714"));
    }

    @Override
    protected String modelName() {
        return "deface";
    }

    @Override
    protected String modelVersion() {
        return "1.5.0";
    }

    @Override
    protected String modelSource() {
        return "https://github.com/ORB-HD/deface";
    }
}
