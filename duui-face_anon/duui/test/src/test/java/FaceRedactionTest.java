import org.apache.uima.cas.SerialFormat;
import org.apache.uima.fit.factory.JCasFactory;
import org.apache.uima.fit.util.JCasUtil;
import org.apache.uima.jcas.JCas;
import org.apache.uima.util.CasIOUtils;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.texttechnologylab.DockerUnifiedUIMAInterface.DUUIComposer;
import org.texttechnologylab.DockerUnifiedUIMAInterface.driver.DUUIRemoteDriver;
import org.texttechnologylab.DockerUnifiedUIMAInterface.lua.DUUILuaContext;
import org.texttechnologylab.annotation.AnnotationComment;
import org.texttechnologylab.annotation.model.MetaData;
import org.texttechnologylab.annotation.type.Image;
import org.texttechnologylab.annotation.type.Video;

import javax.imageio.ImageIO;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Base64;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

@TestInstance(TestInstance.Lifecycle.PER_CLASS)
public abstract class FaceRedactionTest {

    protected abstract String endpoint();
    protected abstract String modelName();
    protected abstract String modelVersion();
    protected abstract String modelSource();

    private Path outputDirectory;
    private BufferedImage inputImage;
    private String imageBase64;

    private DUUIComposer composer;
    private JCas cas;

    @BeforeAll
    void prepareImage() throws Exception {
        outputDirectory = Path.of("target/test-output", modelName());
        Files.createDirectories(outputDirectory);
        BufferedImage original = ImageIO.read(Path.of("resources/input/single_person.jpg").toFile());
        assertNotNull(original, "Could not read the test image");
        double scale = Math.min(1.0, 512.0 / Math.max(original.getWidth(), original.getHeight()));
        int width = Math.max(2, (int) (original.getWidth() * scale) / 2 * 2);
        int height = Math.max(2, (int) (original.getHeight() * scale) / 2 * 2);
        inputImage = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D graphics = inputImage.createGraphics();
        graphics.drawImage(original, 0, 0, width, height, null);
        graphics.dispose();
        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        assertTrue(ImageIO.write(inputImage, "png", buffer));
        imageBase64 = Base64.getEncoder().encodeToString(buffer.toByteArray());
        ImageIO.write(inputImage, "png", outputDirectory.resolve("input.png").toFile());
    }

    @BeforeEach
    void setUp() throws Exception {
        composer = new DUUIComposer()
                .withSkipVerification(true)
                .withLuaContext(new DUUILuaContext().withJsonLibrary());
        composer.addDriver(new DUUIRemoteDriver());
        cas = JCasFactory.createJCas();
        cas.setDocumentLanguage("en");
        cas.setDocumentText("face video");
        cas.createView("output").setDocumentText(cas.getDocumentText());
    }

    @AfterEach
    void tearDown() throws Exception {
        if (composer != null) {
            composer.shutdown();
        }
    }

    private void addComponent(String mode, boolean useDefault) throws Exception {
        DUUIRemoteDriver.Component component = new DUUIRemoteDriver.Component(endpoint())
                .withParameter("threshold", "0.2")
                .withParameter("mask_scale", "1.3")
                .withParameter("boxes", "true")
                .withTargetView("output");
        if (!useDefault) {
            component.withParameter("anon_type", "redact")
                    .withParameter("redact_type", mode)
                    .withParameter("pixel", "16");
        }
        composer.add(component.build().withTimeout(120));
    }

    private void addImage() {
        Image image = new Image(cas, 1, 4);
        image.setSrc(imageBase64);
        image.setMimetype("image/png");
        image.setWidth(inputImage.getWidth());
        image.setHeight(inputImage.getHeight());
        image.addToIndexes();
    }

    private JCas outputView() throws Exception {
        JCas output = cas.getView("output");
        for (AnnotationComment comment : JCasUtil.select(output, AnnotationComment.class)) {
            assertNotEquals("error", comment.getKey(), comment.getValue());
        }
        MetaData model = JCasUtil.selectSingle(output, MetaData.class);
        assertEquals(modelName(), model.getModelName());
        assertEquals(modelVersion(), model.getModelVersion());
        assertEquals(modelSource(), model.getSource());
        assertTrue(JCasUtil.select(cas, MetaData.class).isEmpty());
        return output;
    }

    private void assertImageChanged(BufferedImage output, String mode) {
        assertNotNull(output, "Output must be a readable image");
        assertEquals(inputImage.getWidth(), output.getWidth());
        assertEquals(inputImage.getHeight(), output.getHeight());
        int changed = 0;
        int originalBlack = 0;
        int outputBlack = 0;
        for (int y = 0; y < output.getHeight(); y++) {
            for (int x = 0; x < output.getWidth(); x++) {
                int before = inputImage.getRGB(x, y) & 0xffffff;
                int after = output.getRGB(x, y) & 0xffffff;
                if (before != after) changed++;
                if (before == 0) originalBlack++;
                if (after == 0) outputBlack++;
            }
        }
        assertTrue(changed > 0, "The face must be redacted");
        if (mode.equals("black")) {
            assertTrue(outputBlack > originalBlack, "Blackout must add black pixels");
        }
    }

    private void saveCas(String name) throws Exception {
        Path file = outputDirectory.resolve(name + ".xmi");
        try (OutputStream stream = Files.newOutputStream(file)) {
            CasIOUtils.save(cas.getCas(), stream, SerialFormat.XMI);
        }
        JCas restored = JCasFactory.createJCas();
        try (var input = Files.newInputStream(file)) {
            CasIOUtils.load(input, restored.getCas());
        }
        MetaData model = JCasUtil.selectSingle(restored.getView("output"), MetaData.class);
        assertEquals(modelName(), model.getModelName());
        assertEquals(modelVersion(), model.getModelVersion());
        assertEquals(modelSource(), model.getSource());
    }

    private void runImageTest(String mode, boolean useDefault) throws Exception {
        addComponent(mode, useDefault);
        addImage();
        composer.run(cas);

        Image image = JCasUtil.selectSingle(outputView(), Image.class);
        assertEquals(1, image.getBegin());
        assertEquals(4, image.getEnd());
        assertEquals(inputImage.getWidth(), image.getWidth());
        assertEquals(inputImage.getHeight(), image.getHeight());
        assertEquals(imageBase64, JCasUtil.selectSingle(cas, Image.class).getSrc());
        byte[] bytes = Base64.getDecoder().decode(image.getSrc());
        assertImageChanged(ImageIO.read(new ByteArrayInputStream(bytes)), mode);
        String name = useDefault ? "image-default" : "image-" + mode;
        Files.write(outputDirectory.resolve(name + ".png"), bytes);
        saveCas(name);
    }

    @ParameterizedTest(name = "image redaction: {0}")
    @ValueSource(strings = {"blur", "black", "pixel"})
    void testImageRedaction(String mode) throws Exception {
        runImageTest(mode, false);
    }

    @Test
    void testDefaultRedaction() throws Exception {
        runImageTest("blur", true);
    }

    private static String run(String... command) throws Exception {
        Process process = new ProcessBuilder(command).redirectErrorStream(true).start();
        String output = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        assertEquals(0, process.waitFor(), String.join(" ", command) + "\n" + output);
        return output.trim();
    }

    @ParameterizedTest(name = "video redaction: {0}")
    @ValueSource(strings = {"blur", "black", "pixel"})
    void testVideoRedaction(String mode) throws Exception {
        Path input = outputDirectory.resolve("input.mp4");
        run("ffmpeg", "-v", "error", "-loop", "1", "-i", outputDirectory.resolve("input.png").toString(),
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000",
                "-t", "1", "-r", "4", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-y", input.toString());
        String original = Base64.getEncoder().encodeToString(Files.readAllBytes(input));
        Video video = new Video(cas, 5, 10);
        video.setSrc(original);
        video.setFps(4.0);
        video.setLength(1.0);
        video.addToIndexes();
        addComponent(mode, false);
        composer.run(cas);

        Video result = JCasUtil.selectSingle(outputView(), Video.class);
        assertEquals(5, result.getBegin());
        assertEquals(10, result.getEnd());
        assertEquals(4.0, result.getFps(), 0.01);
        assertEquals(1.0, result.getLength(), 0.15);
        assertEquals(original, JCasUtil.selectSingle(cas, Video.class).getSrc());
        Path output = outputDirectory.resolve("video-" + mode + ".mp4");
        Files.write(output, Base64.getDecoder().decode(result.getSrc()));
        assertEquals("audio", run("ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=codec_type", "-of", "default=noprint_wrappers=1:nokey=1",
                output.toString()));
        String rate = run("ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=avg_frame_rate", "-of", "default=noprint_wrappers=1:nokey=1",
                output.toString());
        String[] fraction = rate.split("/");
        assertEquals(4.0, Double.parseDouble(fraction[0]) / Double.parseDouble(fraction[1]), 0.01);
        double duration = Double.parseDouble(run("ffprobe", "-v", "error", "-show_entries",
                "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", output.toString()));
        assertEquals(1.0, duration, 0.15);
        Path frame = outputDirectory.resolve("video-" + mode + ".png");
        run("ffmpeg", "-v", "error", "-i", output.toString(), "-frames:v", "1", "-y", frame.toString());
        assertImageChanged(ImageIO.read(frame.toFile()), mode);
        saveCas("video-" + mode);
    }
}
