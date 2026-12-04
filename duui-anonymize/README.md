# DUUI Anonymize

PII detection and redaction for [TTLab DUUI](https://github.com/texttechnologylab/DockerUnifiedUIMAInterface) using transformer-based token classification models.

The service runs as a FastAPI server, receives plain text from DUUI via a Lua communication script, detects personally identifiable information (PII) spans, and returns structured annotations written as `Anomaly` types into the UIMA CAS.

---

## Supported Models

| Model | Labels | Languages | Notes |
|---|---|---|---|
| `openai/privacy-filter` **(default)** | 8 broad | English | No special options needed |
| `OpenMed/privacy-filter-nemotron` | 55 fine-grained | English | Requires `trust_remote_code=true` |
| `bardsai/eu-pii-anonimization-multilang` | 36 GDPR categories | 24 EU languages | Multilingual; no special options needed |

### `openai/privacy-filter` — output labels (8)

`private_person`, `private_email`, `private_phone`, `private_address`, `private_url`, `private_date`, `account_number`, `secret`

### `OpenMed/privacy-filter-nemotron` — output labels (55, selected)

`first_name`, `last_name`, `email`, `phone_number`, `ssn`, `tax_id`, `street_address`, `city`, `postcode`, `credit_debit_card`, `account_number`, `password`, `ipv4`, `ipv6`, `mac_address`, `api_key`, `medical_record_number`, `coordinate`, …

Use the OpenMed model when you need fine-grained entity types (e.g. distinguishing `first_name` from `last_name`, or `ssn` from a generic person span).

### `bardsai/eu-pii-anonimization-multilang` — output labels (36, by family)

| Family | Labels |
|---|---|
| Personal identity | `PERSON`, `DATE_OF_BIRTH`, `NATIONAL_ID` |
| Contact & location | `EMAIL`, `PHONE`, `ADDRESS`, `GEOLOCATION` |
| Official documents | `PASSPORT`, `DRIVERS_LICENSE`, `TAX_ID` |
| Financial | `IBAN`, `CREDIT_CARD`, `ACCOUNT_NUMBER` |
| Technical | `IP_ADDRESS`, `MAC_ADDRESS`, `DEVICE_ID`, `USERNAME` |
| Organization | `EMPLOYER`, `AFFILIATION` |
| Health / biometric / genetic | `HEALTH`, `BIOMETRIC`, `GENETIC` |
| GDPR Art. 9 special categories | `RACIAL_ETHNIC`, `POLITICAL`, `RELIGIOUS`, `SEXUAL_ORIENTATION`, `UNION_MEMBERSHIP` |

Use this model for multilingual EU documents or when GDPR Article 9 special-category data (health, biometric, political) must be identified.

---

## Input / Output

**Input:** plain text in the CAS Sofa. Optional selection offsets narrow the window that is analysed.

**Output:** `de.tudarmstadt.ukp.dkpro.core.api.anomaly.type.Anomaly` annotations on the default CAS view, each with:
- `begin` / `end` — character offsets into the original text
- `category` — entity label (e.g. `private_person`, `first_name`)
- `description` — replacement text used (a placeholder or pseudonym)

The redacted text is written to a secondary CAS view named `opf_redacted`.

---

## Options (passed via DUUI parameters)

| Option | Type | Default | Description |
|---|---|---|---|
| `model` | string | `openai/privacy-filter` | HuggingFace model ID — must be one of the three supported models listed above; any other value returns HTTP 400 |
| `trust_remote_code` | bool | `false` | Required for `OpenMed/privacy-filter-nemotron` |
| `device` | string | `auto` | `auto` (CUDA if available, else CPU), `cpu`, `cuda` (or `cuda:N` / `gpu`). `cuda` only works with the CUDA image started with GPU access (`--gpus all`); otherwise the request fails with HTTP 400 |
| `mode` | string | `placeholder` | See modes below |
| `pseudo_types` | string | `all` | In pseudo mode, comma-separated types to pseudonymize (`name`, `date`, or `all`). Unselected types use the `[label]` placeholder |
| `pseudo_use_nationality` | bool | `true` | In pseudo mode, use NameBERT to select the Faker locale. Set to `false` to choose a Faker locale by writing script and skip NameBERT |
| `placeholder` | string | `[{label}]` | Custom replacement text (placeholder mode only) |
| `exclude_labels` | string | — | Comma-separated output labels to leave unchanged, e.g. `private_date,private_url`. Excluded labels produce no annotations. Matching is case-sensitive and model-specific |
| `selection_begin` | int | — | Start offset of the text window to analyse |
| `selection_end` | int | — | End offset of the text window to analyse |

---

## Service settings (environment variables)

| Variable | Default | Description |
|---|---|---|
| `MODEL_TTL_SECONDS` | `1800` | Unload a loaded model after it has not been used for this many seconds (default 30 min). The timer is per model: each model is unloaded independently once it has been idle this long. The service keeps running and reloads the model on the next request. `0` disables unloading |
| `MODEL_CACHE_SIZE` | `2` | Maximum number of models (per model/device combination) kept loaded at once; the least recently used one is unloaded when the limit is exceeded |
| `DEFAULT_MODEL` | `openai/privacy-filter` | Model used when the request does not set `model` |

Example: `docker run -e MODEL_TTL_SECONDS=600 -p 9714:9714 docker.texttechnologylab.org/duui-anonymize`

---

## Modes

| Mode | Effect on `redacted_text` |
|---|---|
| `placeholder` **(default)** | Detected spans replaced with `[label]`, e.g. `[private_person]` |
| `remove` | Detected spans deleted from the text |
| `pseudo` | Detected personal names are replaced with random Faker names (repeated names reuse the same replacement within the document); detected dates are shifted by a random number of whole weeks (same offset for the whole document), keeping their format; year-only dates stay unchanged, unparseable dates use the placeholder. Other detected spans use the same `[label]` replacements as placeholder mode. |

With `pseudo_use_nationality` enabled, pseudo mode prefers a Faker name provider for the predicted country, then tries a name provider in the same language. For example, Jordan falls back to the generic Arabic name provider (`ar_AA`). If neither is available, pseudo mode uses Faker's default locale. With `pseudo_use_nationality` set to `false`, it uses the default Faker locale for Latin-script names and selects a script-compatible provider for supported non-Latin scripts.

Pseudo mode preserves the source name's writing script. When an Arabic locale is selected for a Latin-script name, a custom Faker provider combines given names and surnames from a bundled list of attested Latin spellings. The list comes from the [Bayanat Labs Arabic–Latin Name Variants dataset](https://huggingface.co/datasets/Bayanat-Labs/arabic-latin-name-variants/tree/ceb1906e957768dbd36f21bf53ec8230eaebaaf3) (CC0 1.0, derived from Wikidata). If the provider cannot produce a replacement in the source script, pseudo mode uses the label placeholder.

The first pseudo request containing a name with `pseudo_use_nationality` enabled loads the 712 MB NameBERT checkpoint from the Hugging Face cache or downloads it if needed. NameBERT uses the request's `device` and runs inference locally. Its weights are for noncommercial research use. See the [NameBERT paper](https://proceedings.mlr.press/v318/ming26a.html) and [weight terms and attribution](https://github.com/Ruixin-J-Shi/nameBERT_nationality_classification/blob/main/DATA_TERMS.md).

Date shifting is pseudonymization, not anonymization: because all detected dates in a document share one offset, a date the model misses can reveal the offset when compared with a shifted date.

---

## Running the Service

1. Available ready-to-use image can be found here (it's forced to use `opf_redacted` as output view):

   `docker pull docker.texttechnologylab.org/duui-anonymize`
2. Available ready-to-use image can be found here (no forced target view):

   `docker pull docker.texttechnologylab.org/duui-anonymize-open`



```bash
cd src/main/python
uvicorn duui_anonymize:app --host 0.0.0.0 --port 9714 --workers 1
```

API docs available at `http://localhost:9714/api`.

---

## Docker

CPU image:
```bash
docker build -f src/main/docker/Dockerfile -t duui-anonymize:latest .
docker run -p 9714:9714 duui-anonymize:latest
```

"Open" variant (does not force the `opf_redacted` view; set it with `.withTargetView(...)` instead):
```bash
docker build -f src/main/docker/Dockerfile --build-arg COMMUNICATION_LUA=communication_open.lua -t duui-anonymize-open:latest .
```

GPU (CUDA 13.0) image:
```bash
docker build -f src/main/docker/Dockerfile-cuda -t duui-anonymize:cuda .
docker run --gpus all -p 9714:9714 duui-anonymize:cuda
```

---

## DUUI Usage Example

```java
composer.add(new DUUIRemoteDriver.Component("http://localhost:9714"));
```

With the OpenMed model:
```java
composer.add(new DUUIRemoteDriver.Component("http://localhost:9714")
        .withParameter("model", "OpenMed/privacy-filter-nemotron")
        .withParameter("trust_remote_code", "true")
        .withParameter("mode", "placeholder"));
```

---

## Project Structure

```
src/
  main/
    python/
      duui_anonymize.py     # FastAPI service + business logic
      communication.lua     # DUUI Lua serialization/deserialization
      typesystem.xml        # UIMA type system
    docker/
      Dockerfile            # CPU image (python:3.10)
      Dockerfile-cuda       # GPU image (cuda:13.0)
  test/
    java/
      AnonymizeTests.java   # JUnit 5 integration tests (service must be running)
    results/                # Per-test .json and .xmi output written here
requirements.txt
```

---

## Developer

**Ali Abusaleh**
Text Technology Lab (TTLab), Goethe University Frankfurt
[abusaleh@em.uni-frankfurt.de](mailto:abusaleh@em.uni-frankfurt.de) · [texttechnologylab.org](https://www.texttechnologylab.org)

If you use this component, please cite it together with DUUI:

```bibtex
@misc{Abusaleh:et:al:2026:Anonymize,
  author         = {Abusaleh, Ali and Mehler, Alexander},
  title          = {PII Detection and Redaction as {DUUI} Component},
  year           = {2026},
  howpublished   = {https://github.com/texttechnologylab/duui-uima/tree/main/duui-anonymize}
}

@inproceedings{Leonhardt:et:al:2023,
  title     = {Unlocking the Heterogeneous Landscape of Big Data {NLP} with {DUUI}},
  author    = {Leonhardt, Alexander and Abrami, Giuseppe and Baumartz, Daniel and Mehler, Alexander},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2023},
  year      = {2023},
  address   = {Singapore},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2023.findings-emnlp.29},
  pages     = {385--399},
  pdf       = {https://aclanthology.org/2023.findings-emnlp.29.pdf}
}
```

---

## Citations

If you use this component, please also cite the underlying models.

### openai/privacy-filter (default model)

```bibtex
@misc{openai_privacy_filter_2025,
  author       = {OpenAI},
  title        = {{openai/privacy-filter}},
  year         = {2025},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/openai/privacy-filter}}
}
```

Model card PDF: https://cdn.openai.com/pdf/c66281ed-b638-456a-8ce1-97e9f5264a90/OpenAI-Privacy-Filter-Model-Card.pdf

### bardsai/eu-pii-anonimization-multilang

```bibtex
@misc{bards.ai_2026,
    author    = {bards.ai and Michał Swędrowski and others},
    title     = {eu-pii-anonimization-multilang (Revision 6de9f68)},
    year      = {2026},
    url       = {https://huggingface.co/bardsai/eu-pii-anonimization-multilang},
    doi       = {10.57967/hf/8721},
    publisher = {Hugging Face}
}
```

### OpenMed/privacy-filter-nemotron

```bibtex
@misc{openmed_privacy_filter_nemotron_2026,
  author       = {OpenMed},
  title        = {{OpenMed/privacy-filter-nemotron}: fine-grained PII extraction with 55 categories},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/OpenMed/privacy-filter-nemotron}}
}

@misc{openmed_2026,
  author       = {OpenMed},
  title        = {{OpenMed}: open models and resources for healthcare NLP},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/OpenMed}}
}

@misc{nemotron_pii_2025,
  author       = {NVIDIA},
  title        = {{Nemotron-PII}},
  year         = {2025},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/nvidia/Nemotron-PII}}
}
```

### jxins/nameBERT-nationality-classification

```bibtex
@article{ming2026namebert,
  title  = {NameBERT: Scaling Name-Based Nationality Classification with LLM-Augmented Open Academic Data},
  author = {Ming, Cong and Shi, Ruixin and Hu, Yifan},
  year   = {2026},
  eprint = {2604.10401},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}
```