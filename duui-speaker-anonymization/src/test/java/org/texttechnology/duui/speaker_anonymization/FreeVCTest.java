package org.texttechnology.duui.speaker_anonymization;

public class FreeVCTest extends VoiceConversionTest {
    protected String modelName() { return "freevc"; }
    protected String modelVersion() { return "16k-60032a7b1b03"; }
    protected String modelSource() { return "https://github.com/OlaWod/FreeVC"; }
}
