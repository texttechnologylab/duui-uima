import de.tudarmstadt.ukp.dkpro.core.api.anomaly.type.Anomaly;
import org.apache.commons.compress.compressors.CompressorException;
import org.apache.uima.UIMAException;
import org.apache.uima.fit.factory.JCasFactory;
import org.apache.uima.fit.util.JCasUtil;
import org.apache.uima.jcas.JCas;
import org.apache.uima.util.XmlCasSerializer;
import org.junit.jupiter.api.*;
import org.texttechnologylab.DockerUnifiedUIMAInterface.DUUIComposer;
import org.texttechnologylab.DockerUnifiedUIMAInterface.driver.DUUIRemoteDriver;
import org.texttechnologylab.DockerUnifiedUIMAInterface.lua.DUUILuaContext;
import org.xml.sax.SAXException;
import org.texttechnologylab.DockerUnifiedUIMAInterface.driver.DUUIUIMADriver;
import org.dkpro.core.io.xmi.XmiWriter;

import static org.apache.uima.fit.factory.AnalysisEngineFactory.createEngineDescription;
import static org.junit.jupiter.api.Assertions.*;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.net.URISyntaxException;
import java.net.UnknownHostException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Collection;

/**
 * Integration tests for the DUUI anonymization annotator.
 *
 * Prerequisites: the Python service must be running on {@value #SERVICE_URL}.
 * Start it with:
 *   uvicorn duui:app --host 0.0.0.0 --port 9714 --workers 1
 *
 * Each test loads English text containing personally identifiable information (PII),
 * sends it through the OPF anonymizer via DUUI, and asserts that
 * {@link Anomaly} annotations are written to the CAS output view.
 */
public class AnonymizeTests {

    static final String SERVICE_URL = "http://127.0.0.1:9714";

    static final String RESULTS_DIR = "src/test/results";

    DUUIComposer composer;
    static JCas cas;

    // -------------------------------------------------------------------
    // JUnit lifecycle
    // -------------------------------------------------------------------

    @BeforeAll
    static void beforeAll() throws IOException, UIMAException {
        Files.createDirectories(Paths.get(RESULTS_DIR));
        cas = JCasFactory.createJCas();
    }

    @BeforeEach
    void beforeEach() throws URISyntaxException, IOException, UIMAException, SAXException, CompressorException {
        composer = new DUUIComposer()
                .withSkipVerification(true)
                .withLuaContext(new DUUILuaContext().withJsonLibrary());

        DUUIUIMADriver uimaDriver = new DUUIUIMADriver().withDebug(false);
        DUUIRemoteDriver remoteDriver = new DUUIRemoteDriver();
        composer.addDriver(remoteDriver, uimaDriver);
    }

    @AfterEach
    void afterEach(TestInfo testInfo) throws IOException, SAXException, UnknownHostException {

        String methodName = testInfo.getTestMethod()
                .map(m -> m.getName())
                .orElseGet(() -> testInfo.getDisplayName().replaceAll("[^a-zA-Z0-9_]", "_"));

        String inputText    = cas.getDocumentText() != null ? cas.getDocumentText() : "";
        String redactedText = extractRedactedText();
        Collection<Anomaly> anomalies = collectAnomalies();

        // Write XMI
        ByteArrayOutputStream xmiBytes = new ByteArrayOutputStream();
        XmlCasSerializer.serialize(cas.getCas(), null, xmiBytes);
        String xmiString = xmiBytes.toString(StandardCharsets.UTF_8);
        Files.writeString(Paths.get(RESULTS_DIR, methodName + ".xmi"), xmiString);

        // Write JSON summary for later comparison
        String json = buildResultJson(methodName, inputText, redactedText, anomalies);
        Files.writeString(Paths.get(RESULTS_DIR, methodName + ".json"), json);

        System.out.println("=== " + methodName + " ===");
        System.out.println(json);

        composer.shutdown();
        cas.reset();
    }

    // -------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------

    /** Populate the CAS with the given text and language code. */
    private static void createCas(String language, String text) throws UIMAException {
        cas.setDocumentLanguage(language);
        cas.setDocumentText(text);
    }

    /**
     * Collect all {@link Anomaly} annotations from the default CAS view.
     * Anomalies are always indexed against the original document text so that
     * their character offsets are valid. The "opf_redacted" view only carries
     * the redacted sofa string and no annotations.
     */
    private static Collection<Anomaly> collectAnomalies() {
        return JCasUtil.select(cas, Anomaly.class);
    }

    /** Returns the sofa string of the opf_redacted view, or the default view's string. */
    private static String extractRedactedText() {
        try {
            JCas view = cas.getView("opf_redacted");
            String s = view.getSofaDataString();
            return s != null ? s : "";
        } catch (Exception ignored) {
            String s = cas.getSofaDataString();
            return s != null ? s : "";
        }
    }

    private static String buildResultJson(
            String testName,
            String inputText,
            String redactedText,
            Collection<Anomaly> anomalies) {

        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"test\": ").append(jsonStr(testName)).append(",\n");
        sb.append("  \"input\": ").append(jsonStr(inputText)).append(",\n");
        sb.append("  \"output\": ").append(jsonStr(redactedText)).append(",\n");
        sb.append("  \"anomaly_count\": ").append(anomalies.size()).append(",\n");
        sb.append("  \"anomalies\": [\n");
        int idx = 0;
        for (Anomaly a : anomalies) {
            String spanText = "";
            try {
                if (a.getBegin() >= 0 && a.getEnd() <= inputText.length()) {
                    spanText = inputText.substring(a.getBegin(), a.getEnd());
                }
            } catch (Exception ignored) {}
            sb.append("    {\n");
            sb.append("      \"begin\": ").append(a.getBegin()).append(",\n");
            sb.append("      \"end\": ").append(a.getEnd()).append(",\n");
            sb.append("      \"category\": ").append(jsonStr(a.getCategory())).append(",\n");
            sb.append("      \"description\": ").append(jsonStr(a.getDescription())).append(",\n");
            sb.append("      \"text\": ").append(jsonStr(spanText)).append("\n");
            sb.append("    }");
            if (++idx < anomalies.size()) sb.append(",");
            sb.append("\n");
        }
        sb.append("  ]\n");
        sb.append("}\n");
        return sb.toString();
    }

    private static String jsonStr(String s) {
        if (s == null) return "null";
        return "\"" + s
                .replace("\\", "\\\\")
                .replace("\"", "\\\"")
                .replace("\n", "\\n")
                .replace("\r", "\\r")
                .replace("\t", "\\t")
                + "\"";
    }

    // -------------------------------------------------------------------
    // Mode tests
    // -------------------------------------------------------------------

    /** Placeholder mode (default): PII replaced with [category] tag in redacted_text and Anomaly description. */
    @Test
    @DisplayName("Placeholder mode: PII replaced with [category] tag")
    void testPlaceholderMode() throws Exception {
        String text = "Send the report to max.mustermann@uni-frankfurt.de by Friday.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "remove"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("Anomaly count: " + anomalies.size());
        anomalies.forEach(a -> System.out.printf("  [%d-%d] category=%s description=%s%n",
                a.getBegin(), a.getEnd(), a.getCategory(), a.getDescription()));

        assertFalse(anomalies.isEmpty(), "Expected at least one Anomaly for the email address");
        assertTrue(anomalies.stream().anyMatch(a -> {
            String d = a.getDescription();
            return d != null && d.startsWith("[") && d.endsWith("]");
        }), "Anomaly description should be a bracketed [category] tag in placeholder mode");

        String redacted = extractRedactedText();
        assertFalse(redacted.contains("max.mustermann@uni-frankfurt.de"),
                "Redacted text should not contain the original email");
        assertTrue(redacted.contains("[private_email]") || redacted.contains("[private_person]"),
                "Redacted text should contain a [category] replacement tag");
    }

    /** Remove mode: PII spans are deleted from redacted_text; Anomaly description is the original word. */
    @Test
    @DisplayName("Remove mode: PII deleted from redacted text")
    void testRemoveMode() throws Exception {
        String text = "Call John Smith at john.smith@company.com or +1-800-555-0199 for help.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "remove"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("Anomaly count: " + anomalies.size());
        anomalies.forEach(a -> System.out.printf("  [%d-%d] category=%s text=%s%n",
                a.getBegin(), a.getEnd(), a.getCategory(), text.substring(a.getBegin(), a.getEnd())));

        assertFalse(anomalies.isEmpty(), "Expected anomalies in remove mode");

        String redacted = extractRedactedText();
        System.out.printf("  original (%d): %s%n", text.length(), text);
        System.out.printf("  redacted (%d): %s%n", redacted.length(), redacted);
        assertTrue(redacted.length() < text.length(),
                "Redacted text should be shorter after PII removal");
        // original PII tokens must be absent from the redacted string
        for (Anomaly a : anomalies) {
            String pii = text.substring(a.getBegin(), a.getEnd());
            assertFalse(redacted.contains(pii),
                    "Removed PII token '" + pii + "' should not appear in redacted text");
        }
    }

    @Test
    @DisplayName("Excluded labels: names and phones preserved while email is anonymized")
    void testExcludeLabels() throws Exception {
        String text = "Call John Smith at john.smith@company.com or +1-800-555-0199 for help.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("model", "openai/privacy-filter")
                .withParameter("mode", "placeholder")
                .withParameter("exclude_labels", "private_person,private_phone"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        assertTrue(anomalies.stream().noneMatch(a ->
                        "private_person".equals(a.getCategory()) || "private_phone".equals(a.getCategory())),
                "Excluded labels should not produce Anomaly annotations");
        assertTrue(anomalies.stream().anyMatch(a -> "private_email".equals(a.getCategory())),
                "The non-excluded email should still produce an Anomaly annotation");

        String redacted = extractRedactedText();
        assertTrue(redacted.contains("John Smith"), "Excluded name should remain unchanged");
        assertTrue(redacted.contains("+1-800-555-0199"), "Excluded phone should remain unchanged");
        assertFalse(redacted.contains("john.smith@company.com"), "Email should still be anonymized");
        assertTrue(redacted.contains("[private_email]"), "Email should be replaced with its placeholder");
    }

    @Test
    @DisplayName("Pseudo mode: replaces names with pseudonyms and emails with placeholders")
    void testPseudoMode() throws Exception {
        String text = "Please contact Alice Johnson at alice.johnson@example.com. Alice Johnson will reply tomorrow.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "pseudo"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        Anomaly person = anomalies.stream()
                .filter(a -> "private_person".equals(a.getCategory()))
                .findFirst().orElseThrow();
        String pseudonym = person.getDescription();
        assertEquals("Alice Johnson", person.getCoveredText().strip());
        assertFalse(pseudonym.equalsIgnoreCase("Alice Johnson"));
        assertNotEquals("[private_person]", pseudonym);
        assertEquals("Please contact " + pseudonym + " at [private_email]. " + pseudonym + " will reply tomorrow.",
                extractRedactedText());
    }

    @Test
    @DisplayName("Pseudo mode: shifts detected dates while keeping their format")
    void testPseudoDate() throws Exception {
        String text = "Jane Doe was born on March 15, 1990 in Chicago.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "pseudo"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        Anomaly dateSpan = anomalies.stream()
                .filter(a -> "private_date".equals(a.getCategory()))
                .findFirst().orElseThrow();
        String original = dateSpan.getCoveredText().strip();
        String shifted = dateSpan.getDescription();
        assertNotEquals(original, shifted, "Shifted date should differ from the original");
        assertNotEquals("[private_date]", shifted, "Parseable date should not fall back to placeholder");

        String redacted = extractRedactedText();
        assertFalse(redacted.contains("March 15, 1990"),
                "Redacted text should not contain the original date");
        assertTrue(redacted.contains(shifted),
                "Redacted text should contain the shifted date replacement");
    }

    // -------------------------------------------------------------------
    // PII type tests  (mode=placeholder so description = [category])
    // -------------------------------------------------------------------

    /** private_person: full name in a simple sentence. */
    @Test
    @DisplayName("Type: private_person")
    void testTypePerson() throws Exception {
        String text = "John Smith called the bank to report a fraud.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = %s%n",
                a.getBegin(), a.getEnd(), a.getCategory(), a.getDescription()));

        assertFalse(anomalies.isEmpty(), "Expected at least one annotation");
        assertTrue(anomalies.stream().anyMatch(a -> "private_person".equals(a.getCategory())),
                "Expected category 'private_person' for 'John Smith'");
    }

    /** private_email: plain email address. */
    @Test
    @DisplayName("Type: private_email")
    void testTypeEmail() throws Exception {
        String text = "Please contact alice@example.com for further assistance.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = %s%n",
                a.getBegin(), a.getEnd(), a.getCategory(), a.getDescription()));

        assertTrue(anomalies.stream().anyMatch(a -> "private_email".equals(a.getCategory())),
                "Expected category 'private_email' for 'alice@example.com'");
    }

    /** private_phone: international phone number. */
    @Test
    @DisplayName("Type: private_phone")
    void testTypePhone() throws Exception {
        String text = "You can reach Dr. Miller at +49 69 1234 5678 during office hours.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = %s%n",
                a.getBegin(), a.getEnd(), a.getCategory(), a.getDescription()));

        assertFalse(anomalies.isEmpty(), "Expected phone or person annotation");
        long phoneCount = anomalies.stream().filter(a -> "private_phone".equals(a.getCategory())).count();
        System.out.println("private_phone spans: " + phoneCount);
        assertTrue(phoneCount > 0, "Expected category 'private_phone' for '+49 69 1234 5678'");
    }

    /** private_address: street address with postcode. */
    @Test
    @DisplayName("Type: private_address")
    void testTypeAddress() throws Exception {
        String text = "She lives at 742 Evergreen Terrace, Springfield, IL 62704.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = %s%n",
                a.getBegin(), a.getEnd(), a.getCategory(), a.getDescription()));

        long addrCount = anomalies.stream().filter(a -> "private_address".equals(a.getCategory())).count();
        System.out.println("private_address spans: " + addrCount);
        assertTrue(addrCount > 0, "Expected category 'private_address' for the street address");
    }

    /** private_url: personal homepage URL. */
    @Test
    @DisplayName("Type: private_url")
    void testTypeUrl() throws Exception {
        String text = "My personal page is at https://janedoe.personal-site.com/about and I post there.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = %s%n",
                a.getBegin(), a.getEnd(), a.getCategory(), a.getDescription()));

        long urlCount = anomalies.stream().filter(a -> "private_url".equals(a.getCategory())).count();
        System.out.println("private_url spans: " + urlCount);
        assertTrue(urlCount > 0, "Expected category 'private_url' for the personal URL");
    }

    /** private_date: personally identifying date (e.g. birth date). */
    @Test
    @DisplayName("Type: private_date")
    void testTypeDate() throws Exception {
        String text = "Jane Doe was born on March 15, 1990 in Chicago.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = %s%n",
                a.getBegin(), a.getEnd(), a.getCategory(), a.getDescription()));

        assertFalse(anomalies.isEmpty(), "Expected at least one annotation (person or date)");
        long dateCount = anomalies.stream().filter(a -> "private_date".equals(a.getCategory())).count();
        System.out.println("private_date spans: " + dateCount);
        assertTrue(dateCount > 0, "Expected category 'private_date' for 'March 15, 1990'");
    }

    /** account_number: credit-card style number string. */
    @Test
    @DisplayName("Type: account_number")
    void testTypeAccountNumber() throws Exception {
        String text = "Please transfer funds to account number 4532-0151-1283-0366 at Deutsche Bank.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = %s%n",
                a.getBegin(), a.getEnd(), a.getCategory(), a.getDescription()));

        long acctCount = anomalies.stream().filter(a -> "account_number".equals(a.getCategory())).count();
        System.out.println("account_number spans: " + acctCount);
        assertTrue(acctCount > 0, "Expected category 'account_number' for the card number");
    }

    /** secret: API key / credential in text. */
    @Test
    @DisplayName("Type: secret")
    void testTypeSecret() throws Exception {
        String text = "The API key is sk-proj-abc123XYZ987 and the password is H@nt3r2secure!.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = %s%n",
                a.getBegin(), a.getEnd(), a.getCategory(), a.getDescription()));

        long secretCount = anomalies.stream().filter(a -> "secret".equals(a.getCategory())).count();
        System.out.println("secret spans: " + secretCount);
        assertTrue(secretCount > 0, "Expected category 'secret' for API key / password");
    }

    // -------------------------------------------------------------------
    // Feature / combination tests
    // -------------------------------------------------------------------

    /** Multiple PII types in one document; verifies distinct categories are detected. */
    @Test
    @DisplayName("Multiple PII types in one document")
    void testMultiplePiiEntities() throws Exception {
        String text =
                "Patient: Jane Doe, DOB: 1985-03-22. " +
                "Contact: jane.doe@hospital.org, Tel: 069-9876-5432. " +
                "Address: 60325 Frankfurt am Main, Goethe-Platz 1.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("Anomaly count: " + anomalies.size());
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = '%s'%n",
                a.getBegin(), a.getEnd(), a.getCategory(), text.substring(a.getBegin(), a.getEnd())));

        assertTrue(anomalies.size() >= 2,
                "Expected at least 2 distinct PII annotations");

        long distinctCategories = anomalies.stream().map(Anomaly::getCategory).distinct().count();
        System.out.println("Distinct categories: " + distinctCategories);
        assertTrue(distinctCategories >= 2,
                "Expected annotations from at least 2 different PII categories");
    }

    /** Smoke test with two PII types in one sentence. */
    @Test
    @DisplayName("Smoke test: person + email in one sentence")
    void testSimplePerson() throws Exception {
        String text = "My name is Harry Potter and my email is harry.potter@hogwarts.edu.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder"));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("Anomaly count: " + anomalies.size());
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = %s%n",
                a.getBegin(), a.getEnd(), a.getCategory(), a.getDescription()));

        assertFalse(anomalies.isEmpty(),
                "Expected at least one Anomaly annotation");
    }

    /** Ambiguous context where person identity is inferred from surrounding detail. */
    @Test
    @DisplayName("Complex context: identity inferred from description")
    void testComplexContext() throws Exception {
        String text = "His name is Harry, he works at the TTLAB in Frankfurt, " +
                      "he's the only Chinese guy in the office.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "remove")); // or remove/placeholder mode, should still detect the same spans 
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("Anomaly count: " + anomalies.size());
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = %s%n",
                a.getBegin(), a.getEnd(), a.getCategory(), a.getDescription()));

        assertFalse(anomalies.isEmpty(), "Expected at least one annotation in complex context");
    }


    /** Ambiguous context where person identity is inferred from surrounding detail. */
    @Test
    @DisplayName("Complex context: identity inferred from description")
    void testComplexContextKnown() throws Exception {
        String text = "His name is Harry, he works at the Microsoft in Frankfurt, " +
                      "he's the only Chinese guy in the office.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "remove")); // or remove/placeholder mode, should still detect the same spans 
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("Anomaly count: " + anomalies.size());
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = %s%n",
                a.getBegin(), a.getEnd(), a.getCategory(), a.getDescription()));

        assertFalse(anomalies.isEmpty(), "Expected at least one annotation in complex context");
    }

    /** Selection window: only span offsets within [selBegin, selEnd] must be annotated. */
    @Test
    @DisplayName("Selection window constrains annotation range")
    void testSelectionWindow() throws Exception {
        // window [9, 30] covers "John Adams at 555-0100"
        String text = "Call Dr. John Adams at 555-0100 today.";
        int selBegin = 9;
        int selEnd   = 30;
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder")
                .withParameter("selection_begin", String.valueOf(selBegin))
                .withParameter("selection_end",   String.valueOf(selEnd)));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("Anomaly count (selection window): " + anomalies.size());
        for (Anomaly a : anomalies) {
            assertTrue(a.getBegin() >= selBegin && a.getEnd() <= selEnd,
                    String.format("Anomaly [%d-%d] outside window [%d-%d]",
                            a.getBegin(), a.getEnd(), selBegin, selEnd));
        }
    }

    /** Empty document must not throw and must return zero annotations. */
    @Test
    @DisplayName("Empty document produces no anomalies")
    void testEmptyDocument() throws Exception {
        createCas("en", "");

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder"));
        composer.run(cas);

        assertTrue(collectAnomalies().isEmpty(),
                "An empty document should produce zero Anomaly annotations");
    }

    /** German text must not throw; detection quality may vary. */
    @Test
    @DisplayName("German text does not cause an exception")
    void testGermanText() throws Exception {
        String text = "Herr Klaus Muller wohnt in der Goethestrasse 12, 60313 Frankfurt am Main.";
        createCas("de", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder"));

        assertDoesNotThrow(() -> composer.run(cas));
        System.out.println("German Anomaly count: " + collectAnomalies().size());
    }

    /** XMI round-trip: annotate and write to src/test/results/ for manual inspection. */
    @Test
    @DisplayName("XMI output is written to src/test/results/")
    void testXmiOutput() throws Exception {
        String text = "Maria Schmidt (m.schmidt@example.de) lives at Berliner Str. 5, 10115 Berlin.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("mode", "placeholder"));

        composer.add(new DUUIUIMADriver.Component(
                createEngineDescription(XmiWriter.class,
                        XmiWriter.PARAM_TARGET_LOCATION, RESULTS_DIR,
                        XmiWriter.PARAM_PRETTY_PRINT,    true,
                        XmiWriter.PARAM_OVERWRITE,       true,
                        XmiWriter.PARAM_VERSION,         "1.1"
                )
        ).build());

        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("XMI test Anomaly count: " + anomalies.size());
        assertFalse(anomalies.isEmpty(),
                "Expected at least one Anomaly annotation for the PII-rich document");
    }

    // -------------------------------------------------------------------
    // OpenMed/privacy-filter-nemotron model tests
    // Requires trust_remote_code=true; returns 55 fine-grained labels
    // (e.g. first_name, last_name, email, phone_number, ssn, street_address)
    // instead of the 8 broad labels from openai/privacy-filter.
    // -------------------------------------------------------------------

    static final String OPENMED_MODEL = "OpenMed/privacy-filter-nemotron";

    /**
     * Smoke test: OpenMed model detects a person name and email with fine-grained labels.
     * Labels expected: first_name / last_name (not private_person) and email (not private_email).
     */
    @Test
    @DisplayName("[OpenMed] Fine-grained labels: person name + email")
    void testOpenMedPersonAndEmail() throws Exception {
        String text = "My name is Alice Johnson and my email is alice.johnson@example.com.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("model", OPENMED_MODEL)
                .withParameter("trust_remote_code", "true")
                .withParameter("mode", "placeholder"));

        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("[OpenMed] Anomaly count: " + anomalies.size());
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = '%s'%n",
                a.getBegin(), a.getEnd(), a.getCategory(),
                text.substring(a.getBegin(), a.getEnd())));

        assertFalse(anomalies.isEmpty(),
                "OpenMed model should detect at least one PII span");
    }

    /**
     * OpenMed model with medical/enterprise PII: SSN, phone, address.
     * Verifies the model returns fine-grained categories for structured PII.
     */
    @Test
    @DisplayName("[OpenMed] Fine-grained: SSN, phone, address")
    void testOpenMedStructuredPii() throws Exception {
        String text =
                "Patient: John Doe, SSN: 123-45-6789. " +
                "Phone: +1-800-555-0199. " +
                "Address: 742 Evergreen Terrace, Springfield, IL 62701.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("model", OPENMED_MODEL)
                .withParameter("trust_remote_code", "true")
                .withParameter("mode", "placeholder"));

        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("[OpenMed] Anomaly count: " + anomalies.size());
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = '%s'%n",
                a.getBegin(), a.getEnd(), a.getCategory(),
                text.substring(a.getBegin(), a.getEnd())));

        assertTrue(anomalies.size() >= 2,
                "Expected at least 2 fine-grained PII spans (SSN, phone, or address)");

        long distinctCategories = anomalies.stream().map(Anomaly::getCategory).distinct().count();
        assertTrue(distinctCategories >= 2,
                "Expected at least 2 distinct fine-grained categories");
    }

    /**
     * OpenMed model with remove mode: PII is deleted from redacted_text.
     */
    @Test
    @DisplayName("[OpenMed] Remove mode deletes detected PII")
    void testOpenMedRemoveMode() throws Exception {
        String text = "Contact Dr. Sarah Connor at sarah.connor@skynet.org for details.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("model", OPENMED_MODEL)
                .withParameter("trust_remote_code", "true")
                .withParameter("mode", "remove"));

        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("[OpenMed] Remove mode anomaly count: " + anomalies.size());

        String redacted = extractRedactedText();
        System.out.println("[OpenMed] Redacted: " + redacted);

        assertFalse(anomalies.isEmpty(), "Expected detected spans even in remove mode");
        assertTrue(redacted.length() < text.length(),
                "Redacted text should be shorter than input when PII is removed");
    }

    /*** 
     * OpenMed model with German text: verifies the model can process non-English input and returns annotations.
     * Note: detection quality may vary and is not asserted here, but the test should not
     * ***/
        @Test
        @DisplayName("[OpenMed] German text produces annotations")
        void testOpenMedGermanText() throws Exception {
            String text = "Herr Klaus Müller wohnt in der Goethestraße 12, 60313 Frankfurt am Main.";
            createCas("de", text);
                composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                        .withParameter("model", OPENMED_MODEL)
                        .withParameter("trust_remote_code", "true")
                        .withParameter("mode", "placeholder"));
                composer.run(cas);
                Collection<Anomaly> anomalies = collectAnomalies();
                System.out.println("[OpenMed] German Anomaly count: " + anomalies.size());
                anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = '%s'%n",
                        a.getBegin(), a.getEnd(), a.getCategory(),
                        text.substring(a.getBegin(), a.getEnd())));
                assertFalse(anomalies.isEmpty(),
                        "OpenMed model should detect some PII spans in German text");   
        }

        /*
        * OpenMed model with Complex context: verifies that the model can detect PII in a complex sentence with multiple entities and relationships.
        * Note: detection quality may vary and is not asserted here, but the test should not throw an exception and should return some annotations.
        */
        @Test
        @DisplayName("[OpenMed] Complex context with multiple entities")
        void testOpenMedComplexContext() throws Exception {
            String text = "Dr. Emily Davis, a cardiologist at City Hospital, lives at 123 Main St, Springfield. Her email is emily.davis@cityhospital.com.";
            createCas("en", text);
            composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                    .withParameter("model", OPENMED_MODEL)
                    .withParameter("trust_remote_code", "true")
                    .withParameter("mode", "placeholder"));
            composer.run(cas);
            Collection<Anomaly> anomalies = collectAnomalies();
            System.out.println("[OpenMed] Complex Context Anomaly count: " + anomalies.size());
            assertFalse(anomalies.isEmpty(),
                    "OpenMed model should detect some PII spans in complex context");   
        }

    // -------------------------------------------------------------------
    // bardsai/eu-pii-anonimization-multilang model tests
    // Multilingual (24 EU languages); 36 GDPR-aligned categories including
    // GDPR Art. 9 special categories (health, biometric, political, etc.).
    // No trust_remote_code required.
    // -------------------------------------------------------------------

    static final String BARDSAI_MODEL = "bardsai/eu-pii-anonimization-multilang";

    /**
     * Smoke test: English text with a person name and phone number.
     * Verifies the multilingual model detects basic PII in English.
     */
    @Test
    @DisplayName("[bardsai] English: person name + phone")
    void testBardsaiEnglishBasic() throws Exception {
        String text = "John Smith, passport AB123456, phone +48 123 456 789";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("model", BARDSAI_MODEL)
                .withParameter("mode", "placeholder"));

        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("[bardsai] English Anomaly count: " + anomalies.size());
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = '%s'%n",
                a.getBegin(), a.getEnd(), a.getCategory(),
                text.substring(a.getBegin(), a.getEnd())));

        assertFalse(anomalies.isEmpty(),
                "bardsai model should detect at least one PII span in English text");
    }

    /**
     * German text: verifies multilingual capability — name and address in German.
     */
    @Test
    @DisplayName("[bardsai] German: name + address (multilingual)")
    void testBardsaiGerman() throws Exception {
        String text = "Herr Klaus Müller wohnt in der Goethestraße 12, 60313 Frankfurt am Main. " +
                      "Erreichbar unter: k.mueller@beispiel.de";
        createCas("de", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("model", BARDSAI_MODEL)
                .withParameter("mode", "placeholder"));

        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("[bardsai] German Anomaly count: " + anomalies.size());
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = '%s'%n",
                a.getBegin(), a.getEnd(), a.getCategory(),
                text.substring(a.getBegin(), a.getEnd())));

        assertFalse(anomalies.isEmpty(),
                "bardsai model should detect PII in German text");
    }

    
    @Test
    @DisplayName("[bardsai] English: name + content + address (multilingual)")
    void testBardsaiEnglishComplex() throws Exception {
        String text = "His name is Harry, he works at the TTLAB in Frankfurt, " +
                      "he's the only Chinese guy in the office.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("model", BARDSAI_MODEL));
                // .withParameter("mode", ""));

        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("[bardsai] English Anomaly count: " + anomalies.size());
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = '%s'%n",
                a.getBegin(), a.getEnd(), a.getCategory(),
                text.substring(a.getBegin(), a.getEnd())));

        assertFalse(anomalies.isEmpty(),
                "bardsai model should detect PII in English text");
    }

    /**
     * GDPR Article 9 special categories: health and political data.
     * Verifies the model detects sensitive special-category PII.
     */
    @Test
    @DisplayName("[bardsai] GDPR Art. 9: health + political data detected")
    void testBardsaiGdprSpecialCategories() throws Exception {
        String text = "Patient Maria Rossi, diagnosed with Type 2 Diabetes, is a registered member " +
                      "of the Green Party and lives at Via Roma 5, 00100 Rome.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("model", BARDSAI_MODEL)
                .withParameter("mode", "placeholder"));

        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("[bardsai] GDPR Art.9 Anomaly count: " + anomalies.size());
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = '%s'%n",
                a.getBegin(), a.getEnd(), a.getCategory(),
                text.substring(a.getBegin(), a.getEnd())));

        assertFalse(anomalies.isEmpty(),
                "Expected at least one annotation for health or political data");
    }

    /**
     * Financial PII: IBAN and credit card number.
     */
    @Test
    @DisplayName("[bardsai] Financial PII: IBAN + credit card")
    void testBardsaiFinancialPii() throws Exception {
        String text = "Please transfer funds to IBAN DE89 3704 0044 0532 0130 00. " +
                      "Card on file: 4111 1111 1111 1111, expiry 12/27.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("model", BARDSAI_MODEL)
                .withParameter("mode", "placeholder"));

        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        System.out.println("[bardsai] Financial Anomaly count: " + anomalies.size());
        anomalies.forEach(a -> System.out.printf("  [%d-%d] %s = '%s'%n",
                a.getBegin(), a.getEnd(), a.getCategory(),
                text.substring(a.getBegin(), a.getEnd())));

        assertFalse(anomalies.isEmpty(),
                "Expected at least one annotation for IBAN or credit card");
    }

    // -------------------------------------------------------------------
    // Model guard tests
    // -------------------------------------------------------------------

    /**
     * Passing an unknown model ID must cause the service to reject the request.
     * The DUUI composer is expected to throw when the service returns HTTP 400.
     */
    @Test
    @DisplayName("[guard] Unsupported model ID is rejected with an error")
    void testUnsupportedModelRejected() throws Exception {
        String text = "Alice lives at 12 Baker Street, London.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL)
                .withParameter("model", "some/unknown-model")
                .withParameter("mode", "placeholder"));

        assertThrows(Exception.class, () -> composer.run(cas),
                "Service should reject an unsupported model ID");
    }

    /**
     * Passing the default model explicitly (no model param) must still work.
     * Ensures the guard does not accidentally block the default.
     */
    @Test
    @DisplayName("[guard] Default model accepted when model param is omitted")
    void testDefaultModelAccepted() throws Exception {
        String text = "Contact alice@example.com for details.";
        createCas("en", text);

        composer.add(new DUUIRemoteDriver.Component(SERVICE_URL));
        composer.run(cas);

        Collection<Anomaly> anomalies = collectAnomalies();
        assertFalse(anomalies.isEmpty(),
                "Default model should detect PII without any model parameter");
    }

}
