package org.texttechnology.duui.speaker_anonymization;

public class OpenVoiceTest extends VoiceConversionTest {
    protected String modelName() { return "openvoice"; }
    protected String modelVersion() { return "v2-74a1d147b17a"; }
    protected String modelSource() { return "https://github.com/myshell-ai/OpenVoice"; }
}
