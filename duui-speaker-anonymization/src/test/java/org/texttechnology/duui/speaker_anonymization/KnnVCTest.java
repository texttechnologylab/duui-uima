package org.texttechnology.duui.speaker_anonymization;

public class KnnVCTest extends VoiceConversionTest {
    protected String modelName() { return "knn_vc"; }
    protected String modelVersion() { return "v0.1-c616845c4e30"; }
    protected String modelSource() { return "https://github.com/bshall/knn-vc"; }
}
