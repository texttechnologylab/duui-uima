public class MediaPipeTest extends FaceRedactionTest {

    @Override
    protected String endpoint() {
        return System.getProperty("duui.mediapipe.url",
                System.getenv().getOrDefault("DUUI_MEDIAPIPE_URL", "http://127.0.0.1:9714"));
    }

    @Override
    protected String modelName() {
        return "mediapipe";
    }

    @Override
    protected String modelVersion() {
        return "blaze_face_short_range-float16-v1";
    }

    @Override
    protected String modelSource() {
        return "https://storage.googleapis.com/mediapipe-models/face_detector/"
                + "blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
    }
}
