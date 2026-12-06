import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;

public class SimpleRedactionTest extends FaceRedactionTest {

    @Override
    protected String endpoint() {
        return System.getProperty("duui.simple.url",
                System.getenv().getOrDefault("DUUI_SIMPLE_URL", "http://127.0.0.1:9714"));
    }

    @Override
    protected String modelName() {
        return "face-anon-simple";
    }

    @Override
    protected String modelVersion() {
        return "unversioned";
    }

    @Override
    protected String modelSource() {
        return "https://huggingface.co/hkung/face-anon-simple";
    }

    @Override
    @Test
    @Disabled("Simple defaults to generative anonymization, which requires a Hugging Face token")
    void testDefaultRedaction() {
    }
}
