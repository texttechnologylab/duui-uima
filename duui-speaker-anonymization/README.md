# Speaker Anonymization DUUI

DUUI component for speaker anonymization with selectable methods.
The [IMS pipeline](https://github.com/DigitalPhonetics/speaker-anonymization/)
transcribes an audio document with Whisper large-v3, replaces the
speaker embedding with a GAN-generated artificial embedding, and synthesizes an
anonymized voice with IMS-Toucan.

Supported IMS languages: English (`en`), German (`de`), French (`fr`), Italian
(`it`), Spanish (`es`), Portuguese (`pt`), Dutch (`nl`), Polish (`pl`), and
Russian (`ru`).

## Methods

- `ims`: existing Whisper / GAN / IMS-Toucan pipeline
- `mcadams`: [McAdams / VoicePrivacy B2](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024), CPU signal processing without model weights; works independently of language and does not generate a transcript
- `knn_vc`: [kNN-VC](https://github.com/bshall/knn-vc), WavLM / nearest-neighbour voice conversion / HiFi-GAN
- `freevc`: [FreeVC](https://github.com/OlaWod/FreeVC), WavLM / speaker encoder / voice conversion
- `openvoice`: [OpenVoice V2](https://github.com/myshell-ai/OpenVoice), tone-colour conversion using reference speaker embeddings

# How To Use

Using this component requires the
[Docker Unified UIMA Interface (DUUI)](https://github.com/texttechnologylab/DockerUnifiedUIMAInterface).
A CUDA-capable GPU is recommended, but CPU processing is supported.

## Start the Podman container

```bash
podman run --rm \
  --publish 127.0.0.1:9714:9714 \
  duui-speaker-anonymization:1.0
```

Health endpoint: `http://127.0.0.1:9714/v1/health`

## Run within DUUI

The input CAS sofa must contain a base64-encoded audio file. Configure a target
view for the anonymized audio:

```java
composer.add(
    new DUUIRemoteDriver.Component("http://127.0.0.1:9714")
        .withParameter("language", "de")
        .withTargetView("anonymized_audio")
        .build()
);
```

If `language` is omitted, the component uses the CAS document language and
defaults to English when it is unspecified. The other methods ignore this option.
For McAdams, `mcadams_coefficient` controls the transformation (default `0.8`, range `0.5`–`0.9`).
kNN-VC, FreeVC and OpenVoice use a bundled synthetic reference voice by default. An optional
`reference_audio` parameter accepts a base64-encoded reference recording (0.25–60 seconds).
`seed` defaults to `0`; kNN-VC also supports `knn_topk` (default `4`, range `1`–`16`).
These methods preserve input duration, sample rate and channel count, processing long recordings in overlapping sections.
OpenVoice uses the V2 tone-colour converter at its native 22.05 kHz; no text-to-speech stage is used.
They change the voice and do not generate a transcript. Speaker recognizability still needs separate evaluation.

## Input and Output

| Direction | CAS sofa/view | MIME type | Description |
|---|---|---|---|
| Input | Source sofa | `audio/wav` recommended | Base64-encoded audio file |
| Output | Configured target view | `audio/wav` | Base64-encoded anonymized WAV |

The output view also records the method name, version and source in model metadata, including in saved XMI files.

Malformed audio returns HTTP 400. IMS also rejects unsupported languages. Decoded input is
limited to 100 MiB by default; configure it with
`DUUI_SPEAKER_ANONYMIZATION_MAX_AUDIO_BYTES`.

# Build

Select `MODEL_NAME=ims`, `MODEL_NAME=mcadams`, `MODEL_NAME=knn_vc`, `MODEL_NAME=freevc` or `MODEL_NAME=openvoice` in `docker-build.sh`:

```bash
./docker-build.sh
```

McAdams uses Python 3.12 and runs offline on CPU, including on GPU servers.
kNN-VC, FreeVC and OpenVoice also use Python 3.12; their source revisions and checkpoint checksums
are pinned and downloaded during the build. Start their images with `--gpus all` on
NVIDIA GPU servers; they use CPU when CUDA is unavailable or fails.
Start the selected image, for example OpenVoice:

```bash
docker run --rm -p 127.0.0.1:9714:9714 docker.texttechnologylab.org/duui-speaker-anonymization-openvoice:1.0
```

The existing IMS image can also be built directly:

From the `duui-speaker-anonymization` directory:

```bash
podman build \
  --format docker \
  --tag duui-speaker-anonymization:1.0 \
  --file src/main/docker/Dockerfile .
```

The IMS build downloads and verifies the IMS-Toucan v2.5 checkpoints, Whisper
large-v3, and Silero VAD. Model revisions and SHA-256 digests are pinned, and
the resulting image runs offline as an unprivileged user. Expect an image of
approximately 11 GB.

For direct Python development, create the Conda environment from
`environment.yml` and download the model files with:

```bash
python src/main/python/models/download_models.py \
  --destination src/main/python/models
```

Large model files are intentionally excluded from Git.

# Tests

With the component running on port 9714:

```bash
mvn -Dtest=OpenVoiceTest test  # or KnnVCTest / FreeVCTest / McAdamsTest
```

McAdams tests save WAV and XMI files under `target/test-output/mcadams` and check
sample rate, duration, channels, coefficient handling and XMI method metadata.
Use `DUUI_MCADAMS_URL` or `-Dduui.mcadams.url=...` for another endpoint.

kNN-VC, FreeVC and OpenVoice tests also check custom references, repeatability and chunk boundaries.
Their WAV and XMI files are saved under `target/test-output/<method>`.
Use `-Dduui.knn_vc.url=...` / `DUUI_KNN_VC_URL` or
`-Dduui.freevc.url=...` / `DUUI_FREEVC_URL` or
`-Dduui.openvoice.url=...` / `DUUI_OPENVOICE_URL` for another endpoint.

The existing IMS tests are selected with `-Dtest=SpeakerAnonymizationTests` and
also require WhisperX. Their endpoints use `DUUI_SPEAKER_ANONYMIZATION_URL` and
`DUUI_WHISPERX_URL`.

# Credits and License

The kNN-VC, FreeVC and OpenVoice images retain their upstream licenses under `/opt/voice-code/LICENSE`.
The default reference voice is synthesized with eSpeak NG during the build.

McAdams follows the VoicePrivacy B2 method by Jose Patino, Massimiliano Todisco,
Pramod Bachhav and Nicholas Evans (EURECOM). See
[upstream license](src/main/python/anonymization/modules/LICENSE.McAdams).


This component uses
[IMS speaker-anonymization](https://github.com/DigitalPhonetics/speaker-anonymization/),
[IMS-Toucan](https://github.com/DigitalPhonetics/IMS-Toucan), and
[Whisper large-v3](https://huggingface.co/openai/whisper-large-v3). See the
[Interspeech 2024 paper](https://doi.org/10.21437/Interspeech.2024-1615) for the
underlying anonymization work.

The component is distributed under the repository's
[AGPL-3.0 license](../LICENSE). Bundled IMS-Toucan code retains its
[upstream license](src/main/python/anonymization/modules/tts/IMSToucan/LICENSE).

# Cite

If you use this component, please cite DUUI:

Alexander Leonhardt, Giuseppe Abrami, Daniel Baumartz and Alexander Mehler.
(2023). “Unlocking the Heterogeneous Landscape of Big Data NLP with DUUI.”
Findings of the Association for Computational Linguistics: EMNLP 2023,
385–399. [[LINK](https://aclanthology.org/2023.findings-emnlp.29)]
[[PDF](https://aclanthology.org/2023.findings-emnlp.29.pdf)]

```bibtex
@inproceedings{Leonhardt:et:al:2023,
  title     = {Unlocking the Heterogeneous Landscape of Big Data {NLP} with {DUUI}},
  author    = {Leonhardt, Alexander and Abrami, Giuseppe and Baumartz, Daniel and Mehler, Alexander},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2023},
  year      = {2023},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2023.findings-emnlp.29},
  pages     = {385--399}
}

@misc{wolf2026duuispeakeranonymization,
  author       = {Bagci, Mevlüt, and Wolf, Tim and Abusaleh, Ali and Abrami, Giuseppe and Mehler, Alexander},
  title        = {Speaker Anonymization as {DUUI} Component},
  year         = {2026},
  howpublished = {\url{https://github.com/texttechnologylab/duui-uima/tree/main/duui-speaker-anonymization}}
}
```
