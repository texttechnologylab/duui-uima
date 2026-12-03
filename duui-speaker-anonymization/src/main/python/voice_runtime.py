"""Local checkpoint loading and inference for kNN-VC, FreeVC and OpenVoice."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


BACKEND = os.environ["VOICE_BACKEND"]
SAMPLE_RATE = 22050 if BACKEND == "openvoice" else 16000
MODELS = Path(os.environ.get("VOICE_MODELS_DIR", "/opt/voice-models"))
SOURCE = Path(os.environ.get("VOICE_SOURCE_DIR", "/opt/voice-code"))
sys.path.insert(0, str(SOURCE))
torch.set_num_threads(int(os.environ.get("DUUI_VOICE_THREADS", "2")))


def load_model(device):
    if BACKEND == "openvoice":
        from openvoice_runtime import OpenVoiceModel
        return OpenVoiceModel(device, MODELS)

    from wavlm.WavLM import WavLM, WavLMConfig

    checkpoint = torch.load(MODELS / "WavLM-Large.pt", map_location="cpu", weights_only=False)
    encoder = WavLM(WavLMConfig(checkpoint["cfg"]))
    encoder.load_state_dict(checkpoint["model"])
    del checkpoint
    encoder = encoder.eval().to(device)
    if BACKEND == "knn_vc":
        from hifigan.models import Generator
        from hifigan.utils import AttrDict
        from matcher import KNeighborsVC

        config = AttrDict(json.loads((SOURCE / "hifigan/config_v1_wavlm.json").read_text()))
        decoder = Generator(config)
        checkpoint = torch.load(MODELS / "prematch_g_02500000.pt", map_location="cpu", weights_only=False)
        decoder.load_state_dict(checkpoint["generator"])
        del checkpoint
        decoder.eval().remove_weight_norm()
        model = KNeighborsVC(encoder, decoder.to(device), config, device)
        return VoiceModel(device, model)
    if BACKEND == "freevc":
        from models import SynthesizerTrn
        from speaker_encoder.voice_encoder import SpeakerEncoder

        config = json.loads((SOURCE / "configs/freevc.json").read_text())
        decoder = SynthesizerTrn(config["data"]["filter_length"] // 2 + 1,
                                 config["train"]["segment_size"] // config["data"]["hop_length"],
                                 **config["model"])
        checkpoint = torch.load(MODELS / "freevc.pth", map_location="cpu", weights_only=False)
        decoder.load_state_dict(checkpoint["model"])
        del checkpoint
        speaker = SpeakerEncoder(str(MODELS / "speaker_encoder.pt"), device=device).eval()
        return VoiceModel(device, (encoder, decoder.eval().to(device), speaker))
    raise ValueError(f"Unknown backend: {BACKEND}")


class VoiceModel:
    def __init__(self, device, model):
        self.device = device
        self.model = model
        self.reference_id = None
        self.reference = None

    @torch.inference_mode()
    def prepare_reference(self, samples, reference_id):
        if self.reference_id != reference_id:
            if BACKEND == "knn_vc":
                waveform = torch.from_numpy(samples.astype(np.float32)).unsqueeze(0)
                self.reference = self.model.get_matching_set([waveform], vad_trigger_level=0)
            else:
                embedding = self.model[2].embed_utterance(samples.astype(np.float32))
                self.reference = torch.from_numpy(embedding).unsqueeze(0).to(self.device)
            self.reference_id = reference_id

    @torch.inference_mode()
    def convert(self, samples, topk):
        waveform = torch.from_numpy(samples.astype(np.float32)).unsqueeze(0).to(self.device)
        if BACKEND == "knn_vc":
            query = self.model.get_features(waveform, vad_trigger_level=0)
            output = self.model.match(query, self.reference, topk=min(topk, len(self.reference)),
                                      tgt_loudness_db=None)
        else:
            encoder, decoder, _ = self.model
            content = encoder.extract_features(waveform)[0].transpose(1, 2)
            output = decoder.infer(content, g=self.reference)[0, 0]
        return output.detach().cpu().numpy()
