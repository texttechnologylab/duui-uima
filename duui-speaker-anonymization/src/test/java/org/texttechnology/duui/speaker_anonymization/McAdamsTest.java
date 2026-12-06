package org.texttechnology.duui.speaker_anonymization;

import org.apache.uima.cas.SerialFormat;
import org.apache.uima.fit.factory.JCasFactory;
import org.apache.uima.fit.util.JCasUtil;
import org.apache.uima.jcas.JCas;
import org.apache.uima.util.CasIOUtils;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.texttechnologylab.DockerUnifiedUIMAInterface.DUUIComposer;
import org.texttechnologylab.DockerUnifiedUIMAInterface.driver.DUUIRemoteDriver;
import org.texttechnologylab.DockerUnifiedUIMAInterface.lua.DUUILuaContext;
import org.texttechnologylab.annotation.model.MetaData;

import javax.sound.sampled.AudioFileFormat;
import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Arrays;
import java.util.Base64;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

public class McAdamsTest {
    private static final String URL = System.getProperty("duui.mcadams.url",
            System.getenv().getOrDefault("DUUI_MCADAMS_URL", "http://127.0.0.1:9714"));
    private static final String SOURCE = "https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/blob/"
            + "0ef5506911ca6dd142b6f713adf328051879336d/anonymization/modules/mcadams/"
            + "anonymise_dir_mcadams_rand_seed.py";
    private static final Path OUTPUT = Path.of("target/test-output/mcadams");

    private record Wave(AudioFormat format, byte[] samples) {}

    private Wave readWave(byte[] bytes) throws Exception {
        try (AudioInputStream stream = AudioSystem.getAudioInputStream(new ByteArrayInputStream(bytes))) {
            assertEquals(AudioFormat.Encoding.PCM_SIGNED, stream.getFormat().getEncoding());
            assertEquals(16, stream.getFormat().getSampleSizeInBits());
            assertFalse(stream.getFormat().isBigEndian());
            return new Wave(stream.getFormat(), stream.readAllBytes());
        }
    }

    private byte[] wave(byte[] pcm, int rate, int channels) throws Exception {
        AudioFormat format = new AudioFormat(rate, 16, channels, true, false);
        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        try (AudioInputStream stream = new AudioInputStream(new ByteArrayInputStream(pcm), format,
                pcm.length / format.getFrameSize())) {
            AudioSystem.write(stream, AudioFileFormat.Type.WAVE, buffer);
        }
        return buffer.toByteArray();
    }

    private byte[] signal(int frames, int rate, int channels) throws Exception {
        byte[] pcm = new byte[frames * channels * 2];
        Random random = new Random(42);
        for (int frame = 0; frame < frames; frame++) {
            double t = frame / (double) rate;
            short sample = (short) (6000 * Math.sin(2 * Math.PI * 140 * t)
                    + 2500 * Math.sin(2 * Math.PI * 430 * t) + 300 * (random.nextDouble() - 0.5));
            // Additional channels deliberately stay silent.
            int offset = frame * channels * 2;
            pcm[offset] = (byte) sample;
            pcm[offset + 1] = (byte) (sample >> 8);
        }
        return wave(pcm, rate, channels);
    }

    private byte[] shortFixture() throws Exception {
        Wave input = readWave(Files.readAllBytes(Path.of("src/test/resources/Katze.wav")));
        int rate = (int) input.format().getSampleRate();
        byte[] pcm = Arrays.copyOf(input.samples(), rate * input.format().getFrameSize() * 2);
        return wave(pcm, rate, input.format().getChannels());
    }

    private void assertMetadata(JCas cas) {
        MetaData metadata = JCasUtil.selectSingle(cas, MetaData.class);
        assertEquals("mcadams", metadata.getModelName());
        assertEquals("1.0", metadata.getModelVersion());
        assertEquals(SOURCE, metadata.getSource());
    }

    private byte[] run(byte[] input, String coefficient, String name, String language) throws Exception {
        DUUIComposer composer = new DUUIComposer().withSkipVerification(true)
                .withLuaContext(new DUUILuaContext().withJsonLibrary());
        composer.addDriver(new DUUIRemoteDriver());
        JCas cas = JCasFactory.createJCas();
        String original = Base64.getEncoder().encodeToString(input);
        cas.setSofaDataString(original, "audio/wav");
        cas.setDocumentLanguage(language);
        cas.createView("anonymized_audio");
        try {
            DUUIRemoteDriver.Component component = new DUUIRemoteDriver.Component(URL)
                    .withTargetView("anonymized_audio");
            if (coefficient != null) component.withParameter("mcadams_coefficient", coefficient);
            composer.add(component.build().withTimeout(120));
            composer.run(cas);
            JCas output = cas.getView("anonymized_audio");
            assertEquals("audio/wav", output.getSofaMimeType());
            assertEquals(original, cas.getSofaDataString());
            assertTrue(JCasUtil.select(cas, MetaData.class).isEmpty());
            assertMetadata(output);
            byte[] result = Base64.getDecoder().decode(output.getSofaDataString());
            Wave before = readWave(input), after = readWave(result);
            assertEquals(before.format().getSampleRate(), after.format().getSampleRate());
            assertEquals(before.format().getChannels(), after.format().getChannels());
            assertEquals(before.samples().length, after.samples().length, "Duration must be preserved");
            Files.createDirectories(OUTPUT);
            Files.write(OUTPUT.resolve(name + ".wav"), result);
            Path xmi = OUTPUT.resolve(name + ".xmi");
            try (var stream = Files.newOutputStream(xmi)) {
                CasIOUtils.save(cas.getCas(), stream, SerialFormat.XMI);
            }
            JCas restored = JCasFactory.createJCas();
            try (var stream = Files.newInputStream(xmi)) {
                CasIOUtils.load(stream, restored.getCas());
            }
            assertMetadata(restored.getView("anonymized_audio"));
            return result;
        } finally {
            composer.shutdown();
        }
    }

    private double difference(byte[] first, byte[] second) {
        double sum = 0;
        for (int i = 0; i < first.length; i += 2) {
            short a = (short) ((first[i] & 255) | (first[i + 1] << 8));
            short b = (short) ((second[i] & 255) | (second[i + 1] << 8));
            sum += Math.pow((a - b) / 32768.0, 2);
        }
        return Math.sqrt(sum / (first.length / 2));
    }

    @Test
    void germanAudio() throws Exception {
        byte[] input = Files.readAllBytes(Path.of("src/test/resources/Katze.wav"));
        byte[] result = run(input, null, "german-default", "de");
        assertTrue(difference(readWave(input).samples(), readWave(result).samples()) > 0.001);
    }

    @Test
    void englishAudio() throws Exception {
        byte[] input = Files.readAllBytes(Path.of("src/test/resources/zoo.wav"));
        byte[] result = run(input, "0.8", "english", "en");
        assertTrue(difference(readWave(input).samples(), readWave(result).samples()) > 0.001);
    }

    @Test
    void coefficientIsPassedThroughLua() throws Exception {
        byte[] input = shortFixture();
        byte[] first = run(input, "0.5", "coefficient-05", "de");
        byte[] second = run(input, "0.9", "coefficient-09", "de");
        assertTrue(difference(readWave(first).samples(), readWave(second).samples()) > 0.001);
    }

    @Test
    void fixedCoefficientIsRepeatable() throws Exception {
        byte[] input = shortFixture();
        assertArrayEquals(run(input, "0.8", "repeat-1", "de"), run(input, "0.8", "repeat-2", "de"));
    }

    @Test
    void silenceStaysSilent() throws Exception {
        byte[] input = wave(new byte[16000], 8000, 1);
        assertArrayEquals(readWave(input).samples(), readWave(run(input, null, "silence", "de")).samples());
    }

    @Test
    void handlesAudioShorterThanOneFrame() throws Exception {
        byte[] input = signal(16, 16000, 1);
        byte[] output = readWave(run(input, null, "short", "de")).samples();
        assertFalse(Arrays.equals(new byte[output.length], output), "Short speech must not be discarded");
    }

    @Test
    void stereoChannelsStaySeparate() throws Exception {
        byte[] output = readWave(run(signal(16000, 16000, 2), null, "stereo", "de")).samples();
        int active = 0;
        for (int i = 0; i < output.length; i += 4) {
            if (output[i] != 0 || output[i + 1] != 0) active++;
            assertEquals(0, output[i + 2]);
            assertEquals(0, output[i + 3]);
        }
        assertTrue(active > 0);
    }

    private HttpResponse<String> post(String body) throws Exception {
        return HttpClient.newHttpClient().send(HttpRequest.newBuilder(URI.create(URL + "/v1/process"))
                        .timeout(Duration.ofSeconds(30)).header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(body)).build(),
                HttpResponse.BodyHandlers.ofString());
    }

    @Test
    void rejectsInvalidBase64() throws Exception {
        assertEquals(400, post("{\"audio\":\"not base64!\"}").statusCode());
    }

    @Test
    void rejectsInvalidAudio() throws Exception {
        assertEquals(400, post("{\"audio\":\"bm90IGF1ZGlv\"}").statusCode());
    }

    @ParameterizedTest
    @ValueSource(strings = {"0.2", "1.2", "NaN"})
    void rejectsInvalidCoefficient(String value) throws Exception {
        assertEquals(400, post("{\"audio\":\"\",\"options\":{\"mcadams_coefficient\":\""
                + value + "\"}}").statusCode());
    }

    @Test
    void acceptsEmptyAudio() throws Exception {
        HttpResponse<String> response = post("{\"audio\":\"\"}");
        assertEquals(200, response.statusCode());
        assertTrue(response.body().contains("\"anonymized_audio\":\"\""));
        assertTrue(response.body().contains("\"model_name\":\"mcadams\""));
    }
}
