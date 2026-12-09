package org.hucompute.textimager.uima.easability;

import org.apache.uima.cas.impl.XmiCasDeserializer;
import org.apache.uima.fit.factory.JCasFactory;
import org.apache.uima.jcas.JCas;
import org.apache.uima.resource.metadata.TypeSystemDescription;
import org.apache.uima.util.XMLInputSource;
import org.dkpro.core.io.xmi.XmiWriter;
import org.hucompute.textimager.uima.cohmetrix.CohMetrixComposerComparisonTest;
import org.hucompute.textimager.uima.cohmetrix.CohMetrixUdPipelineTest;
import org.json.JSONObject;
import org.junit.jupiter.api.Test;
import org.texttechnologylab.DockerUnifiedUIMAInterface.DUUIComposer;
import org.texttechnologylab.DockerUnifiedUIMAInterface.driver.DUUIRemoteDriver;
import org.texttechnologylab.DockerUnifiedUIMAInterface.driver.DUUIUIMADriver;
import org.texttechnologylab.DockerUnifiedUIMAInterface.io.DUUIAsynchronousProcessor;
import org.texttechnologylab.DockerUnifiedUIMAInterface.io.DUUICollectionReader;
import org.texttechnologylab.DockerUnifiedUIMAInterface.lua.DUUILuaContext;

import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.stream.Stream;
import java.util.zip.GZIPInputStream;
import org.apache.uima.UIMAFramework;

import static org.apache.uima.fit.factory.AnalysisEngineFactory.createEngineDescription;

/**
 * CLEAR corpus -> the default pipeline of Coh-Metrix -> one gzipped XMI per excerpt, named by the corpus' excerpt ID:
 * the reference corpus of the CLEAR Text Easability models (README, "Text Easability models"). English from the
 * original corpus ({@link DUUIClearCorpusReader}), German from its translation ({@link DUUIClearTranslationReader}).
 *
 * <p>The paragraphs come from the readers (CLEAR's own: one per line; the translation reader skips excerpts whose
 * translation has another number of paragraphs). After them the default pipeline of
 * {@link CohMetrixUdPipelineTest#addAfterParagraphs} (sentences, tokens, Stanza, spaCy vectors, removal of the plain
 * layers, Coh-Metrix), all as remote services: the system properties of {@link CohMetrixUdPipelineTest}
 * ({@code wtpsplit.url}, {@code somajo.url}, {@code stanza.url}, {@code spacy.url}, {@code remove.url},
 * {@code cohmetrix.url}). The Coh-Metrix service must run with GermaNet and the resources supplied by the user mounted
 * (README, "Resources"): they are inputs of the models; without them the inputs are undefined.
 *
 * <p>Output: {@code <CLEAR_DIR>/xmi_en_<version>} and {@code <CLEAR_DIR>/xmi_de_<translation>_<version>}, the version
 * of the Coh-Metrix service (checked against {@link #COH_METRIX_VERSION}); the XMIs of earlier versions stay. Test
 * runs: {@code -Dclear.limit=N} (only the first N excerpts) and {@code -Dclear.target=DIR} (output directory instead).
 *
 * <p>{@code recompute*}: only Coh-Metrix again, on the XMIs of an earlier run ({@link #PREPROCESSED_WITH}): its
 * preprocessing (wtpsplit 1.1.0, SoMaJo 1.0.0, Stanza 1.0.0, spaCy 0.9.0, the versions of the default pipeline since
 * 0.6.0) is reused, its Coh-Metrix output removed first. Needs only {@code cohmetrix.url}; an interrupted run continues
 * (existing output files are skipped).
 */
public class ClearCorpusCohMetrixTest {

    /** The Coh-Metrix version the reference corpus is made with; the service must report it. */
    static final String COH_METRIX_VERSION = "0.8.2";

    /** The run whose XMIs {@code recompute*} reads (the preprocessing of the CLEAR refit of 2026-11-04). */
    static final String PREPROCESSED_WITH = "0.6.0";

    /** Corpus, translations and processed corpora (not in the repository; download_resources.py --clear). */
    static final Path CLEAR_DIR = Paths.get("/storage/projects/CORE/projects2/coh_metrix/clear_corpus");
    private static final Path CLEAR_CSV = CLEAR_DIR.resolve("CLEAR_corpus_final.csv");

    /** Translation directory (one JSON per excerpt), default kolibri-1-q4km. */
    private static final String TRANSLATION_PROPERTY = "clear.translation";
    private static final String DEFAULT_TRANSLATION = CLEAR_DIR.resolve("translation_kolibri-1-q4km").toString();

    // test runs: the first N excerpts only, and another output directory
    private static final int LIMIT = Integer.getInteger("clear.limit", 0);
    private static final String TARGET = System.getProperty("clear.target");

    // Without the PC indices: the reference corpus is the input of the PCA, so it must not depend on an earlier
    // model (easability/pca.py)
    private static final String EXCLUDE_INDICES = "Text Easability Principal Component Scores";

    @Test
    public void runPipeline() throws Exception {
        run(new DUUIClearCorpusReader(CLEAR_CSV, "en", LIMIT), target(CLEAR_DIR.resolve("xmi_en_" + COH_METRIX_VERSION)));
    }

    /** Output: {@code <CLEAR_DIR>/xmi_de_<translation directory without "translation_">_<version>}. */
    @Test
    public void runPipelineGermanTranslation() throws Exception {
        Path translation = translationDirectory();
        run(new DUUIClearTranslationReader(translation, CLEAR_CSV, "de", LIMIT), target(germanXmiLocation(translation)));
    }

    /** Coh-Metrix {@link #COH_METRIX_VERSION} on {@code xmi_en_<PREPROCESSED_WITH>} -> {@code xmi_en_<version>}. */
    @Test
    public void recomputeCohMetrix() throws Exception {
        recompute(CLEAR_DIR.resolve("xmi_en_" + PREPROCESSED_WITH), target(CLEAR_DIR.resolve("xmi_en_" + COH_METRIX_VERSION)));
    }

    /** The same for the German translation ({@value #TRANSLATION_PROPERTY}). */
    @Test
    public void recomputeCohMetrixGermanTranslation() throws Exception {
        Path translation = translationDirectory();
        Path source = germanXmiLocation(translation).resolveSibling(germanXmiLocation(translation).getFileName().toString()
                .replaceFirst("_" + COH_METRIX_VERSION + "$", "_" + PREPROCESSED_WITH));
        recompute(source, target(germanXmiLocation(translation)));
    }

    /** {@value #TRANSLATION_PROPERTY}, default {@value #DEFAULT_TRANSLATION}. */
    static Path translationDirectory() {
        return Paths.get(System.getProperty(TRANSLATION_PROPERTY, DEFAULT_TRANSLATION));
    }

    /** {@code <CLEAR_DIR>/xmi_de_<translation directory without "translation_">_<version>}. */
    static Path germanXmiLocation(Path translation) {
        return CLEAR_DIR.resolve("xmi_de_" + translation.getFileName().toString().replaceFirst("^translation_", "")
                + "_" + COH_METRIX_VERSION);
    }

    private static Path target(Path location) {
        return TARGET != null ? Paths.get(TARGET) : location;
    }

    /** Fails unless the Coh-Metrix service reports {@link #COH_METRIX_VERSION} (it names the output directory). */
    private static void checkCohMetrixVersion() throws Exception {
        String url = System.getProperty("cohmetrix.url", "http://localhost:9802");
        try (HttpClient client = HttpClient.newHttpClient()) {
            String body = client.send(HttpRequest.newBuilder(URI.create(url + "/v1/documentation")).GET().build(),
                    HttpResponse.BodyHandlers.ofString()).body();
            String version = new JSONObject(body).getString("version");
            if (!COH_METRIX_VERSION.equals(version)) {
                throw new IllegalStateException(url + " runs Coh-Metrix " + version + ", expected " + COH_METRIX_VERSION);
            }
        }
    }

    private static void recompute(Path source, Path target) throws Exception {
        checkCohMetrixVersion();
        DUUIComposer composer = new DUUIComposer()
                .withWorkers(1)
                .withSkipVerification(true)
                .withDebugLevel(DUUIComposer.DebugLevel.WARN)
                .withLuaContext(new DUUILuaContext().withJsonLibrary());
        composer.addDriver(new DUUIUIMADriver(), new DUUIRemoteDriver());
        composer.add(CohMetrixUdPipelineTest.cohMetrix().withParameter("exclude_indices", EXCLUDE_INDICES).build()
                .withTimeout(1000L));
        composer.add(new DUUIUIMADriver.Component(createEngineDescription(XmiWriter.class,
                XmiWriter.PARAM_TARGET_LOCATION, target.toString(),
                XmiWriter.PARAM_USE_DOCUMENT_ID, true,
                XmiWriter.PARAM_PRETTY_PRINT, true,
                XmiWriter.PARAM_OVERWRITE, false,
                XmiWriter.PARAM_VERSION, "1.1",
                XmiWriter.PARAM_COMPRESSION, "GZIP"
        )).build());
        composer.instantiate_pipeline();
        // the type system of the earlier run: that of the whole pipeline (Stanza, spaCy, metadata); the Coh-Metrix type
        // system is unchanged since 0.6.0 (merging both fails on unrelated types of the TTLab type system)
        TypeSystemDescription typeSystem;
        try (InputStream in = new GZIPInputStream(Files.newInputStream(source.resolve("TypeSystem.xml.gz")))) {
            typeSystem = UIMAFramework.getXMLParser().parseTypeSystemDescription(new XMLInputSource(in, null));
        }
        List<Path> files;
        try (Stream<Path> list = Files.list(source)) {
            files = list.filter(f -> f.getFileName().toString().endsWith(".xmi.gz")).sorted().toList();
        }
        if (LIMIT > 0) {
            files = files.subList(0, Math.min(LIMIT, files.size()));
        }
        int done = 0, skipped = 0;
        for (Path file : files) {
            if (Files.exists(target.resolve(file.getFileName()))) {
                skipped++;
                continue;
            }
            JCas jCas = JCasFactory.createJCas(typeSystem);
            try (InputStream in = new GZIPInputStream(Files.newInputStream(file))) {
                XmiCasDeserializer.deserialize(in, jCas.getCas(), false);
            }
            CohMetrixComposerComparisonTest.removePreviousOutput(jCas.getCas());
            composer.run(jCas, file.getFileName().toString());
            if (++done % 100 == 0) {
                System.out.printf("%d of %d done (%d skipped)%n", done, files.size(), skipped);
            }
        }
        System.out.printf("%s -> %s: %d processed, %d existed%n", source, target, done, skipped);
        composer.shutdown();
    }

    private static void run(DUUICollectionReader reader, Path target) throws Exception {
        checkCohMetrixVersion();
        DUUIAsynchronousProcessor processor = new DUUIAsynchronousProcessor(reader);

        DUUIComposer composer = new DUUIComposer()
                .withWorkers(1)
                .withSkipVerification(true)
                .withLuaContext(new DUUILuaContext().withJsonLibrary());
        composer.addDriver(new DUUIUIMADriver(), new DUUIRemoteDriver());

        DUUIRemoteDriver.Component cohMetrix = CohMetrixUdPipelineTest.cohMetrix()
                .withParameter("exclude_indices", EXCLUDE_INDICES);
        CohMetrixUdPipelineTest.addAfterParagraphs(composer, cohMetrix);

        composer.add(new DUUIUIMADriver.Component(createEngineDescription(XmiWriter.class,
                XmiWriter.PARAM_TARGET_LOCATION, target.toString(),
                XmiWriter.PARAM_USE_DOCUMENT_ID, true,
                XmiWriter.PARAM_PRETTY_PRINT, true,
                XmiWriter.PARAM_OVERWRITE, false,
                XmiWriter.PARAM_VERSION, "1.1",
                XmiWriter.PARAM_COMPRESSION, "GZIP"
        )).build());

        composer.run(processor, "clear-corpus-cohmetrix");
        composer.shutdown();
    }
}
