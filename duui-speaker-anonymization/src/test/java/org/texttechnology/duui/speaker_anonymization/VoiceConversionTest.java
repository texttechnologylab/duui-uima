package org.texttechnology.duui.speaker_anonymization;

import org.apache.uima.cas.SerialFormat;
import org.apache.uima.fit.factory.JCasFactory;
import org.apache.uima.fit.util.JCasUtil;
import org.apache.uima.jcas.JCas;
import org.apache.uima.util.CasIOUtils;
import org.junit.jupiter.api.Test;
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
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

public abstract class VoiceConversionTest {
    protected abstract String modelName();
    protected abstract String modelVersion();
    protected abstract String modelSource();

    private String endpoint() {
        return System.getProperty("duui." + modelName() + ".url",
                System.getenv().getOrDefault("DUUI_" + modelName().toUpperCase() + "_URL", "http://127.0.0.1:9714"));
    }

    private record Wave(AudioFormat format, byte[] samples) {}

    private Wave read(byte[] bytes) throws Exception {
        try (AudioInputStream stream = AudioSystem.getAudioInputStream(new ByteArrayInputStream(bytes))) {
            assertEquals(AudioFormat.Encoding.PCM_SIGNED, stream.getFormat().getEncoding());
            assertEquals(16, stream.getFormat().getSampleSizeInBits());
            return new Wave(stream.getFormat(), stream.readAllBytes());
        }
    }

    private byte[] wav(byte[] pcm, AudioFormat format) throws Exception {
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        try (AudioInputStream stream = new AudioInputStream(new ByteArrayInputStream(pcm), format,
                pcm.length / format.getFrameSize())) {
            AudioSystem.write(stream, AudioFileFormat.Type.WAVE, output);
        }
        return output.toByteArray();
    }

    private byte[] fixture(String name, double seconds) throws Exception {
        Wave source = read(Files.readAllBytes(Path.of("src/test/resources", name)));
        int length = Math.min(source.samples().length,
                (int) (seconds * source.format().getSampleRate()) * source.format().getFrameSize());
        return wav(Arrays.copyOf(source.samples(), length), source.format());
    }

    private void metadata(JCas view) {
        MetaData model = JCasUtil.selectSingle(view, MetaData.class);
        assertEquals(modelName(), model.getModelName());
        assertEquals(modelVersion(), model.getModelVersion());
        assertEquals(modelSource(), model.getSource());
    }

    private byte[] run(byte[] input, Map<String, String> options, String name) throws Exception {
        DUUIComposer composer = new DUUIComposer().withSkipVerification(true)
                .withLuaContext(new DUUILuaContext().withJsonLibrary());
        composer.addDriver(new DUUIRemoteDriver());
        JCas cas = JCasFactory.createJCas();
        String original = Base64.getEncoder().encodeToString(input);
        cas.setSofaDataString(original, "audio/wav");
        cas.setDocumentLanguage("de");
        cas.createView("anonymized_audio");
        try {
            DUUIRemoteDriver.Component component = new DUUIRemoteDriver.Component(endpoint())
                    .withTargetView("anonymized_audio");
            for (var option : options.entrySet()) component.withParameter(option.getKey(), option.getValue());
            composer.add(component.build().withTimeout(240));
            composer.run(cas);
            JCas view = cas.getView("anonymized_audio");
            assertEquals("audio/wav", view.getSofaMimeType());
            assertEquals(original, cas.getSofaDataString());
            assertTrue(JCasUtil.select(cas, MetaData.class).isEmpty());
            metadata(view);
            byte[] result = Base64.getDecoder().decode(view.getSofaDataString());
            Wave before = read(input), after = read(result);
            assertEquals(before.format().getSampleRate(), after.format().getSampleRate());
            assertEquals(before.format().getChannels(), after.format().getChannels());
            assertEquals(before.samples().length, after.samples().length, "Duration must be preserved");
            Path output = Path.of("target/test-output", modelName());
            Files.createDirectories(output);
            Files.write(output.resolve(name + ".wav"), result);
            Path xmi = output.resolve(name + ".xmi");
            try (var stream = Files.newOutputStream(xmi)) {
                CasIOUtils.save(cas.getCas(), stream, SerialFormat.XMI);
            }
            JCas restored = JCasFactory.createJCas();
            try (var stream = Files.newInputStream(xmi)) {
                CasIOUtils.load(stream, restored.getCas());
            }
            metadata(restored.getView("anonymized_audio"));
            return result;
        } finally {
            composer.shutdown();
        }
    }

    private void changed(byte[] input, byte[] result) throws Exception {
        byte[] before = read(input).samples(), after = read(result).samples();
        assertFalse(Arrays.equals(before, after), "The voice must change");
        double energy = 0;
        for (int i = 0; i < after.length; i += 2) {
            short sample = (short) ((after[i] & 255) | (after[i + 1] << 8));
            energy += sample * (double) sample;
        }
        assertTrue(Math.sqrt(energy / (after.length / 2)) > 10, "Converted speech must not be silent");
    }

    @Test
    void germanSpeech() throws Exception {
        byte[] input = fixture("Katze.wav", 2);
        changed(input, run(input, Map.of(), "german"));
    }

    @Test
    void englishStereoSpeech() throws Exception {
        byte[] input = fixture("zoo.wav", 2);
        changed(input, run(input, Map.of(), "english-stereo"));
    }

    @Test
    void customReferenceIsPassedThroughLua() throws Exception {
        byte[] input = fixture("Katze.wav", 2);
        byte[] original = run(input, Map.of(), "reference-default");
        String reference = Base64.getEncoder().encodeToString(fixture("zoo.wav", 3));
        byte[] custom = run(input, Map.of("reference_audio", reference), "reference-custom");
        changed(input, custom);
        assertFalse(Arrays.equals(read(original).samples(), read(custom).samples()), "Reference must affect the output");
    }

    @Test
    void seededConversionIsRepeatable() throws Exception {
        byte[] input = fixture("Katze.wav", 1);
        assertArrayEquals(run(input, Map.of("seed", "12"), "seed-1"),
                run(input, Map.of("seed", "12"), "seed-2"));
    }

    @Test
    void longAudioCrossesChunkBoundary() throws Exception {
        byte[] input = fixture("Katze.wav", 9);
        changed(input, run(input, Map.of(), "long"));
    }

    @Test
    void silenceIsPreserved() throws Exception {
        byte[] input = wav(new byte[16000], new AudioFormat(8000, 16, 1, true, false));
        assertArrayEquals(read(input).samples(), read(run(input, Map.of(), "silence")).samples());
    }

    @Test
    void shortAudioPreservesLength() throws Exception {
        byte[] input = fixture("Katze.wav", 0.01);
        run(input, Map.of(), "short");
    }

    private HttpResponse<String> post(String json) throws Exception {
        return HttpClient.newHttpClient().send(HttpRequest.newBuilder(URI.create(endpoint() + "/v1/process"))
                        .timeout(Duration.ofSeconds(30)).header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(json)).build(), HttpResponse.BodyHandlers.ofString());
    }

    @Test
    void invalidBase64IsRejected() throws Exception {
        assertEquals(400, post("{\"audio\":\"invalid!\"}").statusCode());
    }

    @Test
    void invalidAudioIsRejected() throws Exception {
        assertEquals(400, post("{\"audio\":\"bm90IGF1ZGlv\"}").statusCode());
    }

    @Test
    void invalidReferenceIsRejected() throws Exception {
        String audio = Base64.getEncoder().encodeToString(fixture("Katze.wav", 1));
        assertEquals(400, post("{\"audio\":\"" + audio
                + "\",\"options\":{\"reference_audio\":\"invalid!\"}}").statusCode());
    }

    @Test
    void invalidOptionsAreRejected() throws Exception {
        assertEquals(400, post("{\"audio\":\"\",\"options\":{\"knn_topk\":0}}").statusCode());
        assertEquals(400, post("{\"audio\":\"\",\"options\":{\"seed\":-1}}").statusCode());
    }
}
