"""OpenVoice V2 tone-colour conversion using local model files."""

import json
from pathlib import Path

import numpy as np
import torch


class OpenVoiceModel:
    def __init__(self, device, models_dir):
        from openvoice.models import SynthesizerTrn

        models_dir = Path(models_dir)
        config = json.loads((models_dir / "openvoice-config.json").read_text())
        if config.get("_version_") != "v2" or config["data"]["sampling_rate"] != 22050:
            raise ValueError("Expected the OpenVoice V2 22050 Hz converter")
        self.config = config["data"]
        self.device = device
        self.model = SynthesizerTrn(0, self.config["filter_length"] // 2 + 1,
                                    n_speakers=self.config["n_speakers"], **config["model"])
        checkpoint = torch.load(models_dir / "openvoice.pth", map_location="cpu", weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval().to(device)
        self.reference_id = None
        self.reference = None

    def spectrogram(self, samples):
        from openvoice.mel_processing import spectrogram_torch

        waveform = torch.from_numpy(samples.astype(np.float32)).unsqueeze(0).to(self.device)
        return spectrogram_torch(waveform, self.config["filter_length"], self.config["sampling_rate"],
                                  self.config["hop_length"], self.config["win_length"], center=False)

    @torch.inference_mode()
    def prepare_reference(self, samples, reference_id):
        if self.reference_id != reference_id:
            self.reference = self.model.ref_enc(self.spectrogram(samples).transpose(1, 2)).unsqueeze(-1)
            self.reference_id = reference_id

    @torch.inference_mode()
    def convert(self, samples, topk):
        spec = self.spectrogram(samples)
        source = self.model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)
        lengths = torch.tensor([spec.size(-1)], dtype=torch.long, device=self.device)
        output = self.model.voice_conversion(spec, lengths, sid_src=source, sid_tgt=self.reference, tau=0.3)[0]
        return output[0, 0].detach().cpu().numpy()
