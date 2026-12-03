package org.hucompute.textimager.uima.cohmetrix;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVRecord;
import org.apache.uima.cas.CAS;
import org.apache.uima.cas.FSIterator;
import org.apache.uima.cas.Feature;
import org.apache.uima.cas.FeatureStructure;
import org.apache.uima.cas.Type;
import org.apache.uima.cas.impl.XmiCasDeserializer;
import org.apache.uima.fit.factory.JCasFactory;
import org.apache.uima.jcas.JCas;
import org.apache.uima.resource.metadata.TypeSystemDescription;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.texttechnologylab.DockerUnifiedUIMAInterface.DUUIComposer;
import org.texttechnologylab.DockerUnifiedUIMAInterface.driver.DUUIRemoteDriver;
import org.texttechnologylab.DockerUnifiedUIMAInterface.lua.DUUILuaContext;

import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;
import java.util.zip.GZIPInputStream;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Runs the frozen CASes of {@code validation-bilingual} through the DUUI composer (Lua communication layer, type system,
 * {@link DUUIRemoteDriver}) against a running Coh-Metrix service and, optionally, against a reference service, and
 * compares every Coh-Metrix index annotation written into the CAS (value, error, labels, description, version).
 *
 * <p>The services are started outside the test, e.g. the image under test with the {@code external} volume (as the owner
 * of the folder, {@code docker run --user}, README "Resources supplied by the user") and the previous version with the
 * same volume:</p>
 * <pre>
 * mvn test -Dtest=CohMetrixComposerComparisonTest -Dcohmetrix.url=http://127.0.0.1:PORT \
 *     [-Dcohmetrix.reference.url=http://127.0.0.1:PORT2] [-Dcohmetrix.limit=N]
 * </pre>
 * <p>Without {@code cohmetrix.url} the test is skipped. Without a reference URL only the run itself is checked (every CAS
 * gets index annotations). The frozen CASes carry spaCy annotations (TIGER / ClearNLP labels), so they take the best-effort
 * path of the component; old Coh-Metrix output in them is removed first.</p>
 */
public class CohMetrixComposerComparisonTest {

    static final String URL_PROPERTY = "cohmetrix.url";
    static final String REFERENCE_URL_PROPERTY = "cohmetrix.reference.url";
    static final String LIMIT_PROPERTY = "cohmetrix.limit";

    static final String INDEX_TYPE = "org.texttechnologylab.uima.type.cohmetrix.Index";
    static final String META_TYPE = "org.texttechnologylab.annotation.AnnotatorMetaData";
    static final String MANIFEST = "/validation-bilingual/manifest.csv";
    /** the string features compared besides the value (the index number too) */
    static final List<String> STRING_FEATURES =
            List.of("typeName", "labelTTLab", "labelV3", "labelV2", "description", "error", "version");
    static final int SHOW = 30;

    @Test
    void composerOutputMatchesReference() throws Exception {
        String url = property(URL_PROPERTY);
        Assumptions.assumeTrue(url != null, "-D" + URL_PROPERTY + "=<service under test> not set");
        String referenceUrl = property(REFERENCE_URL_PROPERTY);
        String limit = property(LIMIT_PROPERTY);

        List<String> cases = readManifest();
        if (limit != null) {
            cases = cases.subList(0, Math.min(cases.size(), Integer.parseInt(limit)));
        }
        assertFalse(cases.isEmpty(), "no validation fixtures found");

        Service tested = new Service(url);
        Service reference = referenceUrl == null ? null : new Service(referenceUrl);
        List<String> differences = new ArrayList<>();
        int indexCount = 0;
        try {
            for (String resource : cases) {
                Map<String, Map<String, Object>> got = tested.run(resource);
                assertFalse(got.isEmpty(), () -> resource + ": no Coh-Metrix index written into the CAS");
                indexCount += got.size();
                if (reference != null) {
                    compare(resource, reference.run(resource), got, differences);
                }
            }
        } finally {
            tested.shutdown();
            if (reference != null) {
                reference.shutdown();
            }
        }

        System.out.printf("%d CASes, %d index annotations from %s%s: %d differences%n", cases.size(), indexCount, url,
                reference == null ? "" : " compared with " + referenceUrl, differences.size());
        differences.stream().limit(SHOW).forEach(d -> System.out.println("  " + d));
        assertTrue(differences.isEmpty(), () -> differences.size() + " differences, first: " + differences.get(0));
    }

    /** one composer per service, each with the type system of its component */
    static final class Service {
        final DUUIComposer composer;
        final TypeSystemDescription typeSystem;

        Service(String url) throws Exception {
            composer = new DUUIComposer()
                    .withSkipVerification(true)
                    .withLuaContext(new DUUILuaContext().withJsonLibrary())
                    .withDebugLevel(DUUIComposer.DebugLevel.WARN);
            composer.addDriver(new DUUIRemoteDriver());
            composer.add(new DUUIRemoteDriver.Component(url));
            typeSystem = composer.instantiate_pipeline();
        }

        /** the index annotations the service writes into the CAS, by labelTTLab (repeated labels numbered) */
        Map<String, Map<String, Object>> run(String resource) throws Exception {
            JCas jCas = JCasFactory.createJCas(typeSystem);
            try (InputStream raw = resource(resource); GZIPInputStream gzip = new GZIPInputStream(raw)) {
                XmiCasDeserializer.deserialize(gzip, jCas.getCas(), true);
            }
            removePreviousOutput(jCas.getCas());
            composer.run(jCas);
            return readIndices(jCas.getCas());
        }

        void shutdown() throws Exception {
            composer.shutdown();
        }
    }

    static void compare(String resource, Map<String, Map<String, Object>> expected, Map<String, Map<String, Object>> got,
                        List<String> differences) {
        Set<String> labels = new TreeSet<>(expected.keySet());
        labels.addAll(got.keySet());
        for (String label : labels) {
            Map<String, Object> e = expected.get(label);
            Map<String, Object> g = got.get(label);
            if (e == null || g == null) {
                differences.add(resource + " " + label + ": " + (e == null ? "only in the service under test" : "missing"));
                continue;
            }
            for (String feature : e.keySet()) {
                Object a = e.get(feature);
                Object b = g.get(feature);
                boolean same = a instanceof Double x && b instanceof Double y
                        ? Double.compare(x, y) == 0      // NaN equals NaN, bit-exact otherwise
                        : Objects.equals(a, b);
                if (!same) {
                    differences.add(resource + " " + label + " " + feature + ": " + a + " -> " + b);
                }
            }
        }
    }

    static Map<String, Map<String, Object>> readIndices(CAS cas) {
        Type type = cas.getTypeSystem().getType(INDEX_TYPE);
        Map<String, Map<String, Object>> result = new LinkedHashMap<>();
        for (FeatureStructure index : indexed(cas, type)) {
            Type concrete = index.getType();
            Map<String, Object> record = new LinkedHashMap<>();
            record.put("type", concrete.getName());
            record.put("index", index.getIntValue(concrete.getFeatureByBaseName("index")));
            record.put("value", index.getDoubleValue(concrete.getFeatureByBaseName("value")));
            for (String name : STRING_FEATURES) {
                Feature feature = concrete.getFeatureByBaseName(name);
                record.put(name, feature == null ? null : index.getStringValue(feature));
            }
            String label = String.valueOf(record.get("labelTTLab"));
            String key = label;
            for (int n = 2; result.containsKey(key); n++) {
                key = label + "#" + n;
            }
            result.put(key, record);
        }
        return result;
    }

    /** the frozen CASes contain the output of an old Coh-Metrix version, and its meta data */
    public static void removePreviousOutput(CAS cas) {
        Type indexType = cas.getTypeSystem().getType(INDEX_TYPE);
        List<FeatureStructure> old = indexed(cas, indexType);
        Set<FeatureStructure> oldSet = new HashSet<>(old);
        Type metaType = cas.getTypeSystem().getType(META_TYPE);
        Feature reference = metaType == null ? null : metaType.getFeatureByBaseName("reference");
        if (reference != null) {
            for (FeatureStructure meta : indexed(cas, metaType)) {
                if (oldSet.contains(meta.getFeatureValue(reference))) {
                    cas.removeFsFromIndexes(meta);
                }
            }
        }
        old.forEach(cas::removeFsFromIndexes);
    }

    public static List<FeatureStructure> indexed(CAS cas, Type type) {
        List<FeatureStructure> result = new ArrayList<>();
        FSIterator<FeatureStructure> iterator = cas.getIndexRepository().getAllIndexedFS(type);
        while (iterator.hasNext()) {
            result.add(iterator.next());
        }
        return result;
    }

    static List<String> readManifest() throws Exception {
        List<String> resources = new ArrayList<>();
        try (InputStreamReader reader = new InputStreamReader(resource(MANIFEST), StandardCharsets.UTF_8)) {
            for (CSVRecord row : CSVFormat.DEFAULT.builder().setHeader().setSkipHeaderRecord(true).build().parse(reader)) {
                resources.add(row.get("xmi_resource"));
            }
        }
        return resources;
    }

    static InputStream resource(String path) {
        InputStream stream = CohMetrixComposerComparisonTest.class.getResourceAsStream(path);
        if (stream == null) {
            throw new IllegalStateException("classpath resource not found: " + path);
        }
        return stream;
    }

    static String property(String name) {
        String value = System.getProperty(name);
        return value == null || value.isBlank() ? null : value.trim();
    }
}
