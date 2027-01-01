<div align="center">

<a href="https://empiriolabs.ai">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/EmpirioLabs-AI/assets/main/logo-white.png" />
    <img src="https://raw.githubusercontent.com/EmpirioLabs-AI/assets/main/logo-dark.png" alt="EmpirioLabs AI" width="280" />
  </picture>
</a>

# Verifiable inference on EmpirioLabs AI

Check which model answered and that EmpirioLabs served it, for the models EmpirioLabs runs on GPU infrastructure it manages, and verify the results of the checks and the prompt privacy test that GitHub runs and signs every day.

<p>
  <a href="https://docs.empiriolabs.ai/verifiable-inference"><img alt="Documentation" src="https://img.shields.io/badge/Docs-Verifiable%20inference-0a66c2?style=flat-square"></a>
  <a href="https://platform.empiriolabs.ai/dashboard/api-keys"><img alt="Get an API key" src="https://img.shields.io/badge/API%20key-Get%20one-0b8a5a?style=flat-square"></a>
  <a href="LICENSE"><img alt="License: MIT-0" src="https://img.shields.io/badge/License-MIT--0-555555?style=flat-square"></a>
</p>

</div>

Two checks that need nothing beyond Python itself (a video check also needs ffmpeg). Run them from a clone of this repository:

- **Check a response.** Successful answers from Native Inference models come with a receipt signed by EmpirioLabs (the exceptions are under [What the checks cover](#what-the-checks-cover)): chat, completions, Responses, Messages and Gemini requests, transcription, decisions, OCR, and image, video, audio, speech and 3D generation. `check_receipt.py` confirms the signature and that the receipt covers the exact request body and response, and any downloaded file whose SHA-256 the answer lists.
- **Check a model.** `check_model.py` sends the live API fixed test requests and compares the answers with the model's fingerprint, made once from its public weights (for three speech and music models, recorded from the model we serve). It usually takes a few minutes, and you don't run any model yourself.

| What you can check | With | Who runs it | Who signs the result |
| --- | --- | --- | --- |
| An answer came from EmpirioLabs, unchanged | Its [receipt](#receipts) | You, for any answer | EmpirioLabs, on every answer |
| A model is the public model it's said to be | Its [fingerprint](#fingerprints) | You, at any time. GitHub, every day, for each chat and decision model | GitHub ([the daily check](#the-daily-check)) |
| An answer you have was written by the public model | Its [public weights](#fingerprints) | You, for text answers of every chat model. GitHub, every day, for new ones | You work it out yourself, from an answer EmpirioLabs signed. GitHub, for the new ones |
| The weights each fingerprint names are public | The SHA-256 of every weight file on Hugging Face | GitHub, every day | GitHub ([the daily check](#the-daily-check)) |
| A fingerprint comes from those weights | Making it again | You, on a computer that can run the model. GitHub, for every chat model and some others | GitHub, for those ([fingerprints](#fingerprints)) |
| Whether anyone opens a link inside a prompt | The [privacy test](#prompt-privacy) | You, with your own link. GitHub, every day | GitHub |
| What EmpirioLabs' own checks found | The [signed results](#signed-results) | EmpirioLabs, every day | EmpirioLabs, with a copy in each daily check |

## Get started

1. Create an API key at https://platform.empiriolabs.ai/dashboard/api-keys and set it: `export EMPIRIOLABS_API_KEY="sk-empiriolabs-..."`.
2. Check a model: `python check_model.py --model qwen3-5-9b`, or every model with a fingerprint: `python check_model.py --all`.
3. Check a response: `python check_receipt.py live --model qwen3-5-9b` sends a request streamed and not streamed and checks both receipts (for an image model it makes one image and checks its file too). To check a response you kept, `python check_receipt.py files --request request.json --response response.bin`, adding `--header` for an answer that carries its receipt in the `X-Receipt` header and `--output` for downloaded files whose SHA-256 the answer lists.

Python 3.9 or later. A chat model check asks each of its 50 questions with one output token (again with up to 8 when an answer shows no token, and four times over for a model whose API returns fewer than 20 alternatives), billed to your account at the model's listed price (https://empiriolabs.ai/pricing). A transcription or decision check sends each clip or request in its file once, an image check asks for each picture in its file once, an OCR check sends each page in its file once, an audio check asks for each clip in its file once, a video check for each clip and a 3D check for each mesh, billed the same way. A video check also needs ffmpeg (https://ffmpeg.org) to read the frames of each clip.

`check_model.py` prints one verdict per model:

- `matches`: the answers agree with the fingerprint within the limits it states, every prompt reached the model as it was sent, and every answer carries a valid receipt naming the model.
- `DOES NOT MATCH`: anything else. The lines below the verdict say which part failed.
- `CANNOT TELL`: the fingerprint's questions are too certain to tell models apart without a limit on the other alternatives, and the file sets none.

## Fingerprints

<!-- fingerprints:start -->
| Model ID | Kind | Public weights | Revision | Mirror | Made |
| --- | --- | --- | --- | --- | --- |
| [`ace-step-1-5-xl`](fingerprints/ace-step-1-5-xl.json) | Audio | [ACE-Step/acestep-v15-xl-turbo-diffusers](https://huggingface.co/ACE-Step/acestep-v15-xl-turbo-diffusers/tree/200ba991ae448051e14b0183157e35c2d27c9fb0) | `200ba991ae44` |  | 2026-11-25 |
| [`aplomb-1`](fingerprints/aplomb-1.json) | Decision | [empiriolabsai/aplomb-1](https://huggingface.co/empiriolabsai/aplomb-1/tree/1225d382f51a29d04c888cdadc8b94f21261c7b2) | `1225d382f51a` |  | 2026-11-24 |
| [`flux-2-klein-4b`](fingerprints/flux-2-klein-4b.json) | Image | [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) | `e7b7dc27f91d` |  | 2026-11-25 |
| [`gemma-4-26b-a4b`](fingerprints/gemma-4-26b-a4b.json) | Chat | [nvidia/Gemma-4-26B-A4B-NVFP4](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4/tree/a19cfe00be84568a6867111c9a68c9c44fdcffe6) | `a19cfe00be84` | [empiriolabsai/Gemma-4-26B-A4B-NVFP4](https://huggingface.co/empiriolabsai/Gemma-4-26B-A4B-NVFP4/tree/7e10d0aec91f2f8e0675dcb0d98a0e145ed5a06f) `7e10d0aec91f` | 2026-12-31 |
| [`glm-tts`](fingerprints/glm-tts.json) | Audio | [zai-org/GLM-TTS](https://huggingface.co/zai-org/GLM-TTS/tree/b3feb691fa4cf590eec4418f6275f95220e58844) | `b3feb691fa4c` |  | 2026-11-25 |
| [`hunyuan-video-1-5`](fingerprints/hunyuan-video-1-5.json) | Video | [tencent/HunyuanVideo-1.5](https://huggingface.co/tencent/HunyuanVideo-1.5/tree/9b49404b3f5df2a8f0b31df27a0c7ab872e7b038) | `9b49404b3f5d` |  | 2026-11-25 |
| [`lightonocr-3-4b`](fingerprints/lightonocr-3-4b.json) | OCR | [lightonai/LightOnOCR-3-4B](https://huggingface.co/lightonai/LightOnOCR-3-4B/tree/b71010f095dc3735de7ee6b9969bff8f8f50b39a) | `b71010f095dc` |  | 2026-11-25 |
| [`minimax-music-3`](fingerprints/minimax-music-3.json) | Audio | [MiniMaxAI/MiniMax-Music3](https://huggingface.co/MiniMaxAI/MiniMax-Music3/tree/9c47cc42eb579455170bd868a600ac7096d7e5e0) | `9c47cc42eb57` |  | 2026-11-25 |
| [`moss-image-turbo`](fingerprints/moss-image-turbo.json) | Image | [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/tree/f972bd4b4b9e3852133cc5da954d87bc32cd8fb9) | `f972bd4b4b9e` |  | 2026-11-25 |
| [`moss-video-and-audio`](fingerprints/moss-video-and-audio.json) | Video | [OpenMOSS-Team/MOVA-360p](https://huggingface.co/OpenMOSS-Team/MOVA-360p/tree/eab4aa91d6d5eb515e259a0c8533c90062b117a5) | `eab4aa91d6d5` |  | 2026-11-25 |
| [`muse-glimmer-1-5-30b`](fingerprints/muse-glimmer-1-5-30b.json) | Chat | [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/tree/10be8b0abc62ea899ac715f7d9ad29517b203604) | `10be8b0abc62` | [empiriolabsai/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/empiriolabsai/Muse-Glimmer-1.5-30B-NVFP4/tree/06cd0356f07608e084fb6203bb57071f9f4fedee) `06cd0356f076` | 2026-12-31 |
| [`muse-glimmer-30b`](fingerprints/muse-glimmer-30b.json) | Chat | [RadixArk/Muse-Glimmer-NVFP4](https://huggingface.co/RadixArk/Muse-Glimmer-NVFP4/tree/3f7428bda949d17f478e89b920374d622a4b9bb0) | `3f7428bda949` | [empiriolabsai/Muse-Glimmer-NVFP4](https://huggingface.co/empiriolabsai/Muse-Glimmer-NVFP4/tree/c665a0b9ed92e2a0926233fac306a90984a0a83d) `c665a0b9ed92` | 2026-12-31 |
| [`qwen3-5-4b`](fingerprints/qwen3-5-4b.json) | Chat | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | `851bf6e806ef` | [empiriolabsai/Qwen3.5-4B](https://huggingface.co/empiriolabsai/Qwen3.5-4B/tree/19967cc93c89dd7f3b5d5f0e600da3315a8719ea) `19967cc93c89` | 2026-12-31 |
| [`qwen3-5-9b`](fingerprints/qwen3-5-9b.json) | Chat | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) | `c20223623576` | [empiriolabsai/Qwen3.5-9B](https://huggingface.co/empiriolabsai/Qwen3.5-9B/tree/adf1c060280170614c4543b4998480d42023a496) `adf1c0602801` | 2026-12-31 |
| [`qwen3-6-35b-a3b`](fingerprints/qwen3-6-35b-a3b.json) | Chat | [EschaLabs/Qwen3.6-35B-A3B-Escha-W2](https://huggingface.co/EschaLabs/Qwen3.6-35B-A3B-Escha-W2/tree/6072a54913552616b64599c30f5e8a3c8fecad9c) | `6072a5491355` | [empiriolabsai/Qwen3.6-35B-A3B-Escha-W2](https://huggingface.co/empiriolabsai/Qwen3.6-35B-A3B-Escha-W2/tree/e3a41aa3f2d20279d470fcdb9c13c8fe775463d5) `e3a41aa3f2d2` | 2026-12-31 |
| [`qwen3-8-27b`](fingerprints/qwen3-8-27b.json) | Chat | [Inferact/Qwen3.8-27B-NVFP4](https://huggingface.co/Inferact/Qwen3.8-27B-NVFP4/tree/6128240ebaf4eaa7bad2b3d1c72c37d677c5f462) | `6128240ebaf4` | [empiriolabsai/Qwen3.8-27B-NVFP4](https://huggingface.co/empiriolabsai/Qwen3.8-27B-NVFP4/tree/983ef811b47bd9dc3405b1d372b9332e9371dd48) `983ef811b47b` | 2026-12-31 |
| [`qwen4-35b-a3b`](fingerprints/qwen4-35b-a3b.json) | Chat | [local-inference-lab/Qwen4-35B-A3B-NVFP4](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/tree/42496ec4a707b56858943534cf3cd5b5aab93f15) | `42496ec4a707` | [empiriolabsai/Qwen4-35B-A3B-NVFP4](https://huggingface.co/empiriolabsai/Qwen4-35B-A3B-NVFP4/tree/49daaa4ab7e31807baa687a7656ae2ee88c3a361) `49daaa4ab7e3` | 2026-12-31 |
| [`soulx-podcast`](fingerprints/soulx-podcast.json) | Audio | [Soul-AILab/SoulX-Podcast-1.7B](https://huggingface.co/Soul-AILab/SoulX-Podcast-1.7B/tree/7d381e3aa4f2ac9e23201b57957fd0499f8f2fd1) | `7d381e3aa4f2` |  | 2026-11-25 |
| [`stable-audio-3-medium`](fingerprints/stable-audio-3-medium.json) | Audio | [stabilityai/stable-audio-3-medium](https://huggingface.co/stabilityai/stable-audio-3-medium/tree/d4d3579395a8ac0df4ab13b5b1d7138ce7290f81) | `d4d3579395a8` |  | 2026-11-25 |
| [`svi-2-0-pro`](fingerprints/svi-2-0-pro.json) | Video | [epfl-vita/svi-model](https://huggingface.co/epfl-vita/svi-model/tree/f9bdd50c57e4c28f0d088b6bad8afa3fdc3bc1ac) | `f9bdd50c57e4` |  | 2026-11-25 |
| [`trellis-2-4b`](fingerprints/trellis-2-4b.json) | 3D | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B/tree/af44b45f2e35a493886929c6d786e563ec68364d) | `af44b45f2e35` |  | 2026-11-25 |
| [`whisper-large-v3-turbo`](fingerprints/whisper-large-v3-turbo.json) | Transcription | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) | `41f01f3fe87f` |  | 2026-11-24 |
<!-- fingerprints:end -->

Each file names the public repository, the exact revision and the SHA-256 of the model's weight files, and the settings a check needs to reproduce the answers.

**Chat.** A chat file holds 50 questions and, for each, the 20 tokens the public weights find most likely to begin the answer, with their log-probabilities. Every question gives four people to choose from and has no right answer, so each model has its own, even within one family. The check asks for one token per question and says `matches` when the most likely token is the same on the share of questions the file states, and the average gap between the log-probabilities and the typical gap among the less likely tokens are within its limits. The published questions are the same for everyone. `python make_fingerprint.py new --model qwen3-5-9b --out new.json` makes a file with questions nobody has seen, or with yours, and `python check_model.py --model qwen3-5-9b --fingerprint new.json` checks the API with it. `make_fingerprint.py compare` reports how far apart two files are.

`muse-glimmer-1-5-30b`, `muse-glimmer-30b` and `qwen4-35b-a3b` begin nearly every answer with the same word. Their questions tell them from the other models, but not from a program that just knows that word. What they write after it does: check an answer of theirs, as below.

The prompt of `muse-glimmer-1-5-30b` always holds the day, and how close the live model comes to the public weights changes a little with it, for all questions of a day together. So its limits come from 29 dates, not from one.

**Made again by GitHub.** GitHub makes every chat fingerprint again from the public weights on its own servers and signs that it matches the file here. It does the same for `ace-step-1-5-xl`, `flux-2-klein-4b`, `lightonocr-3-4b`, `moss-image-turbo` and `whisper-large-v3-turbo`, and whenever one of these files is added or changed. For a chat model it also makes a cheaper copy, with the weights of its layers rounded to 4 bits, or to 3 where 4 are published, and signs only if that copy does not match. This command checks the signature, and with `--format json` it also prints the commit that ran and what it compared:

```bash
gh attestation verify fingerprints/qwen3-5-9b.json --repo EmpirioLabs-AI/verifiable-inference \
  --cert-identity "https://github.com/EmpirioLabs-AI/verifiable-inference/.github/workflows/made-again.yml@refs/heads/main" \
  --predicate-type "https://github.com/EmpirioLabs-AI/verifiable-inference/made-again/v1" \
  --deny-self-hosted-runners
```

`python make_fingerprint.py again --model qwen3-5-9b` does the same on your own computer, with Python 3.11 or later and after `pip install torch transformers huggingface_hub safetensors` (for `whisper-large-v3-turbo` also `numpy soundfile`, for the other four `diffusers pillow torchvision`). `--fewer-bits` tries the cheaper copy too. It needs 16 GB of memory for any of them, room on the disk for the weights, and no graphics card.

GitHub doesn't make the other files again. The weights of `aplomb-1` and `stable-audio-3-medium` need a Hugging Face account that has accepted their owner's terms. The files of `glm-tts`, `minimax-music-3` and `soulx-podcast` were made from the models as we serve them. One clip of `hunyuan-video-1-5`, `moss-video-and-audio` or `svi-2-0-pro` takes hours without a graphics card, and `trellis-2-4b` doesn't run without one.

**Any answer you have.** A fingerprint's questions are public, and a check's requests don't look like everyday ones. So you can also check everyday answers of every chat model, after you got them. Ask what you like, with `"logprobs": true` for the strictest check, and keep both bodies as they were sent and received:

```bash
curl https://api.empiriolabs.ai/v1/chat/completions -H "Authorization: Bearer $EMPIRIOLABS_API_KEY" \
  -H "Content-Type: application/json" --data-binary @request.json -o response.json

pip install -U torch transformers huggingface_hub safetensors
python check_answer.py --request request.json --response response.json
```

The program checks the receipt and rebuilds every token the model read and wrote, its reasoning included. Then it runs the model's public weights over them. Three numbers say how well the answer fits these weights, and each is close to 0 when they wrote it:

- **The average gap** compares how likely the token was that was written with how likely a token is that the weights would write there themselves, in log-probabilities.
- **Foreign tokens** are those the weights had practically ruled out: the tokens they find more likely already hold 97% of the chances. What chance allows of them is taken off.
- **The API's own probabilities.** With `"logprobs": true` the answer says how likely every token was. This number is how far that is from what the public weights give, on average, in points of 100. Nobody can know these probabilities without running the model, and they change when its weights are rounded. So it also tells the model from a cheaper copy.

This is what they were for answers at temperature 0:

| Model | Gap and foreign tokens | From the closest other chat model | The API's probabilities | From the cheaper copy |
| --- | --- | --- | --- | --- |
| `gemma-4-26b-a4b` | 0.06, 0.4% | 2.12, 35.9% | 6.9 | 31.0 |
| `muse-glimmer-1-5-30b` | 0.14, 1.3% | 0.94, 19.5% | 11.1 | 21.3 |
| `muse-glimmer-30b` | 0.07, 0.3% | 1.03, 20.3% | 8.0 | 23.8 |
| `qwen3-5-4b` | 0.01, 0.0% | 0.36, 4.6% | 2.4 | 8.2 |
| `qwen3-5-9b` | 0.01, 0.0% | 0.46, 8.2% | 3.7 | 9.2 |
| `qwen3-6-35b-a3b` | 0.00, 0.0% | 0.76, 14.9% | 1.4 | 7.1 |
| `qwen3-8-27b` | 0.03, 0.0% | 0.77, 14.4% | 5.2 | 14.9 |
| `qwen4-35b-a3b` | 0.16, 1.7% | 1.01, 19.4% | 11.1 | 46.8 |

- With `--fewer-bits` the program holds your answer against the cheaper copy itself, so you can see that it doesn't match.
- The request needs a system message and nothing but text: no pictures, tools, structured output, stop sequences or penalties. It can be a conversation, it can be streamed, the model can reason, and any temperature will do. If you want to check the answer long after, name `temperature`, `top_p` and `top_k` in the request, because the program looks up today's defaults for those you leave out.
- System and developer messages reach the model first, as one, without the spaces at their ends. All other messages reach it as you sent them. The number of tokens read and written has to be the one the API counted. A few answers in a hundred can't be split into tokens from their text alone, because the model wrote a word in two parts or ended its reasoning with spaces. With `"logprobs": true` the API names every token, so nearly all of those can be checked too.
- Only places where the weights leave a choice count, and the program needs 100 of them. At temperature 0, which is the strictest test, an everyday answer of 200 words usually has that many. Above it chance plays a part, so give the program several answers at once (`--request a.json b.json --response c.json d.json`), about 1,000 words together. When it can't tell, it says so.
- It downloads the weights (9 GB for `qwen3-5-4b`, 46 GB for `qwen4-35b-a3b`) and checks their SHA-256. It needs Python 3.11 or later, no graphics card, and 16 GB of memory for conversations of up to about 10,000 tokens. Once the weights are downloaded, an answer of 1,000 tokens takes 1 to 11 minutes on GitHub's servers, and with `--fewer-bits` 7 minutes to about an hour.

**Mirrors.** A file may also name a `mirror`: a public copy of the same weight files under [empiriolabsai](https://huggingface.co/empiriolabsai), at its own exact revision. Every weight file the fingerprint lists has the same SHA-256 in the mirror as in the public repository it credits, so the fingerprint holds for both, and the mirror still has the files where the original no longer serves that revision. The table lists each mirror beside the weights it copies. `make_fingerprint.py make` with `--mirror empiriolabsai/<name>@<commit>` makes a chat fingerprint from the mirror's files and records both.

**Transcription.** A transcription file holds short public-domain clips, kept in the folder of the same name beside it with each clip's source and license, and for each clip the ten languages the public weights find most likely with their log-probabilities, the transcript's tokens and their average log-probability. The check sends each clip to `POST /v1/audio/transcriptions` with the settings the file states and says `matches` when the language and every transcript token are the same on the share of clips the file states, and the typical gaps between the language log-probabilities and between the average log-probabilities are within its limits. `check_transcription.py make` makes the file again from the same public weights.

**Decision.** A decision file holds fixed decision requests and the probabilities the public weights, run with the reference code published with them, give for every question. The check sends each request to `POST /v1/decisions` and says `matches` when the same answer comes back on the share of questions the file states and the typical largest difference between the probabilities is within its limit. `check_decision.py make` makes the file again from the same public weights.

**Image.** An image file holds a list of prompts, each with its own seed, and a 32 × 32 thumbnail of the picture the public weights draw for it with the settings the file states. The seed fixes the starting noise, so the same request gives the same picture on any computer, up to small rounding differences between graphics cards. The check asks `POST /v1/images/generations` for the same pictures as PNG and says `matches` when the share of pictures the file states are within its distance of their thumbnails and the typical distance is within its limit. The distance is one minus the correlation of the two thumbnails' colors, so a picture that is only a little lighter or darker still counts as the same picture. A picture from another model, or from the same model with another seed, is laid out differently and is far from it. `check_image.py make` makes the file again from the same public weights and takes any prompts and seeds you choose, so you can make a fingerprint of your own that we have never seen and check the API with it. `check_image.py replay` draws a picture you received again from the public weights and tells you whether it's the same picture.

**OCR.** An OCR file holds document pages kept as PNG in the folder of the same name beside it, and for each page the text the public weights write in their model card's grounding mode, decoded greedily: every block of the page with its kind and its box. The pages were written for this repository (CC0 1.0) and rendered by `scripts/document_pages.py`, so no model has read them before: display mathematics, dense tables, columns with footnotes, accented and non-Latin scripts, a form and chemistry. The check sends each page to `POST /v1/ocr` and says `matches` when, on the share of pages the file states, the character error rate of the text (with whitespace normalized) is within the file's page limit, the blocks are of the same kinds in the same order and their boxes are within its box limit, and the typical (median) error rate and box gap are within their own limits. `check_ocr.py make` makes the file again from the same public weights.

**Audio.** An audio file holds a list of probes (a prompt and a seed, with lyrics for a model that sings, or a text and a voice for speech) and a compact signature of the clip the public weights make for each: the energy of 30 frequency bands in every quarter second. The seed's noise is drawn as float32 numbers on the CPU, so the same request gives the same clip on any computer, up to small rounding differences between graphics cards. The check asks for the same clips as WAV, computes the same signature with nothing but Python, and says `matches` when the share of clips the file states are within its distance (the mean difference in dB) and the typical distance is within its limit. `check_audio.py make` makes the file again from the same public weights and takes any prompts and seeds you choose, and `check_audio.py signature` prints the signature of a clip you have.

The files of `glm-tts`, `minimax-music-3` and `soulx-podcast` hold signatures of clips recorded from the models EmpirioLabs serves, several for each probe, and the check compares a live clip with the closest of them. It confirms the model is still the one that was recorded.

**Video.** A video file holds a list of probes, each a prompt and a seed, with a starting image for a model that animates a picture, kept in the folder of the same name beside the file with its source and license. For each probe it holds 32 × 32 thumbnails of a few frames of the clip the public weights make with the settings the file states. The seed fixes the starting noise, so the same request gives the same clip on any computer, up to small rounding differences between graphics cards. The check asks `POST /v1/videos/generations` for the same clips, reads the same frames with ffmpeg and says `matches` when the share of clips the file states have the length it records and are within its distance of their thumbnails, and the typical distance is within its limit. A clip's distance is the mean over its frames, each measured as for an image. `check_video.py make` makes the file again from the same public weights and takes any prompts, seeds and starting images you choose. `check_video.py compare` tells you how far two clips you have are.

**3D.** A 3D file holds a list of probes, each a picture of an object on a transparent background, kept in the folder of the same name beside the file with its source and license, and a seed. For each probe it holds a coarse signature of the GLB the public weights make: the share of the mesh's surface in each cell of a 16 × 16 × 16 grid over its bounding box, the box's proportions, and the average color of the surface in coarser cells. Remeshing, simplification and another texture layout move vertices but hardly any surface between cells, so a mesh keeps its signature, while another model shapes the object's hidden sides and depth differently. The check asks `POST /v1/3d/generations` for the same meshes, reads each GLB with nothing but Python and says `matches` when the share of meshes the file states are within its limits and the typical shape distance is within its limit. `check_mesh.py make` makes the file again from the same public weights and takes any pictures and seeds you choose. `check_mesh.py compare` tells you how far two GLB files you have are.

## Receipts

A receipt is a JSON object signed with Ed25519:

```json
{"version": 1, "issuer": "api.empiriolabs.ai", "key_id": "...", "served_by": "empiriolabs-native",
 "model": "qwen3-5-9b", "issued_at": 1795651200, "request_sha256": "...", "response_sha256": "...", "signature": "..."}
```

- **JSON:** the last field of the response body, `...,"receipt":{...}}`. It covers the body without that field.
- **Streams:** a final SSE comment after the stream's last event, `: receipt {...}`. It covers every byte before it.
- **Raw bytes:** audio returned as a file, and transcripts returned as text or subtitles, carry it in the `X-Receipt` response header. It covers the whole body.
- **Jobs:** a request that runs as a job (images, video, audio, 3D, OCR, transcription) gets its receipt on the answer that returns the result, the response to the original request or `GET /v1/jobs/{id}`. It covers that original request, so check it against the body you first sent. Each generated file lists its SHA-256 in `sha256`, which the receipt covers too.
- **Signature:** over the receipt without `signature`, written as JSON with sorted keys and no spaces, encoded as base64url without padding.
- **Keys:** [`keys/receipt-keys.json`](keys/receipt-keys.json) lists every key that has signed receipts, and https://api.empiriolabs.ai/v1/receipts/keys publishes the same list. A key is never removed from this file; a key that no longer signs is marked `retired`.

To check a receipt you need the request body exactly as you sent it and the response exactly as you received it.

## The daily check

GitHub runs [`daily_check.py`](daily_check.py) on its own servers once a day and signs the result. The signed result is a [GitHub artifact attestation](https://docs.github.com/en/actions/concepts/security/artifact-attestations): it holds everything the check found and names the exact commit that ran. The program checks that:

- every chat and decision model matches its fingerprint, with a valid receipt on every answer and not one token added to a prompt;
- the chat models match their public weights on new requests too. Each of them gets the same 50 questions and five requests for longer texts, made up as they are sent. When all have answered, a GitHub server for each model works out from its public weights what they answer to the questions and whether they wrote the texts, and holds the probabilities the API gave for two of them against its own. It isn't told what the live model answered to the questions;
- no model's answers to the new questions fit the public weights of another chat model;
- GitHub has made every fingerprint it can [again](#fingerprints) and signed that it matches;
- Hugging Face holds the weight files of every fingerprint with the same SHA-256, and the parts some models take from other repositories, and the API names the same repository and revision for the model;
- the receipt keys the API publishes are the ones in this repository;
- EmpirioLabs' [own results](#signed-results) are signed and current. Each daily result keeps a full copy of them.

Every daily result is signed for one small file of this repository, `daily-check.txt`, so a single command finds them all and checks their signatures. It needs the [GitHub CLI](https://cli.github.com), signed in to any GitHub account:

```bash
gh attestation verify daily-check.txt --repo EmpirioLabs-AI/verifiable-inference \
  --cert-identity "https://github.com/EmpirioLabs-AI/verifiable-inference/.github/workflows/daily-check.yml@refs/heads/main" \
  --predicate-type "https://github.com/EmpirioLabs-AI/verifiable-inference/daily-check/v1" \
  --deny-self-hosted-runners --limit 1000 --format json > daily.json
python daily_check.py report daily.json
```

`report` says what each day found, whether the code that ran is the code in your clone (`git diff <commit>` shows any change), and which days have no result. After a week it also says how far each chat model is from its public weights on average, over all days and over the last seven, so that a change too small for one day shows.

The result keeps what every chat model answered. So you can work out any of them again, for any day, on your own computer: `python daily_check.py again daily.json --model qwen4-35b-a3b`. It needs the same packages as [checking an answer](#fingerprints).

**From your own account.** The daily check asks the models with an account of ours. To have GitHub ask with yours, fork this repository, add an API key of your own as the repository secret `EMPIRIOLABS_API_KEY`, and start the workflow "Daily check" in the fork's Actions tab, as often as you like. It does the same as here, except that nothing is signed, because the run is yours. One run costs less than $0.02 in requests, and GitHub's servers are free for a public fork. The workflow "Fingerprint made again" runs there too, without a key.

Every run is also signed when it starts, before anything is known of its result, and [Sigstore's public log](https://docs.sigstore.dev/logging/overview/) keeps every signature, where nobody can delete it. So `report` also names each run that has no result: one that was stopped, one whose result was deleted, or one that is still running.

## Prompt privacy

Every day, EmpirioLabs sends test requests to its Native Inference chat and decision models. Each one carries links only we know, so if anyone who handles a request opens one, we'd see it. The result is in the signed results below.

**The public test.** [`privacy_test.py`](privacy_test.py) is a second test whose code is public. GitHub runs it once a day and signs the result, as for the daily check. It sends each of those models a request with a link used nowhere else, checks the receipt on every answer and reads which of its links were ever opened, that day's and those of every day before. Check every result:

```bash
gh attestation verify privacy-test.txt --repo EmpirioLabs-AI/verifiable-inference \
  --cert-identity "https://github.com/EmpirioLabs-AI/verifiable-inference/.github/workflows/privacy-test.yml@refs/heads/main" \
  --predicate-type "https://github.com/EmpirioLabs-AI/verifiable-inference/prompt-privacy/v1" \
  --deny-self-hosted-runners --limit 1000 --format json > results.json
python privacy_test.py report results.json
```

`report` says the same things as for the daily check. An opened link stays in every later result, and `report` says so if one leaves it out. What is known about an opened link is published in `privacy-test-opened.json`.

**Its links and texts.** The ones in use are secret, and every result holds their SHA-256. When new ones replace them, the old ones are published in `privacy-test-settings/`, and `report` compares what was published with what was signed. The test goes on looking for the old links. Because anyone can make those links once they are published, one that is first opened after that is counted separately. With the published file you can print every request a run sent:

```bash
python privacy_test.py requests results.json --run 5
```

The names of the links' hosts are not published, and `{host1}` stands in their place. The record of opened links isn't published either.

**Your own test.** This one needs no trust in ours. Take a canary token, a link that alerts only you when it's opened. Save a request of your own to a Native Inference chat or decision model as JSON, with `{link}` where the link belongs, and send it with web search off:

```bash
python privacy_test.py send request.json --link https://...
```

If the link is ever opened, you'll see it. `send` also checks the receipt on the answer, and nothing in the request says that it's a test. A canary token works just as well in a request from your own application, to any Native Inference chat, image, speech or decision model.

## Signed results

EmpirioLabs publishes the latest results of its own checks of every Native Inference model at https://api.empiriolabs.ai/v1/verification (no API key needed), signed with the current receipt key. For each model: the result of its latest conclusive check against its fingerprint (`matches` or `does not match`, or `not checked` when there is none or a model checked daily has had none for 50 hours), the date of the check shown, whether every answer of that check was signed, and whether the model is checked daily or on request. Chat models are also checked at random times with questions that are not published. For the privacy test: the models it covers, whether it is running, how many of its test links have been recorded as opened, and whether that count is a minimum.

`python check_receipt.py statement` fetches the results, checks the signature and says when they were issued; `--file statement.json` checks results you saved, and `--max-age 26` fails results that were not issued in the last 26 hours. The signature covers the statement without `signature`, written as JSON with sorted keys and no spaces, as for a receipt.

## What the checks cover

- Receipts cover every Native Inference model. Third-party models don't carry one.
- Every kind of answer that carries no receipt is listed on [the docs page](https://docs.empiriolabs.ai/verifiable-inference).
- Text-to-video requests to `moss-video-and-audio` and `svi-2-0-pro` don't carry a receipt; send a starting image to get one. Streams from the Gemini endpoint `streamGenerateContent` don't either; use `generateContent` when you need one.
- Fingerprints cover the models in the table above, at the settings each fingerprint was made with; `moss-video-and-audio` at 720p and `soulx-podcast` in dialect mode aren't covered yet. Every model check also checks the receipt on every answer.
- The daily check asks the chat and decision models and compares the weights of every model with a fingerprint. `check_model.py` checks any of those models.
- A few repositories on Hugging Face ask for an account and the owner's terms before a download. `report` names them.
- A model check speaks for the answers it got, and a fingerprint's questions are fixed and public. The daily check also sends the chat models requests nobody has seen, and you can check [any answer of theirs that you have](#fingerprints), if the request held nothing but text. For every other request, the receipt is EmpirioLabs' signed statement of which model answered. For image, video and 3D models and for `ace-step-1-5-xl` and `stable-audio-3-medium` you can also choose your own prompts, seeds and pictures, and for OCR models your own pages, so a check can use requests we have never seen.
- The fingerprints of `glm-tts`, `minimax-music-3` and `soulx-podcast` were recorded from the models we serve, so their checks confirm that the model hasn't changed since.
- A check confirms the model, not where it runs or its exact numeric precision. For a chat model it also keeps out a cheaper copy, with the weights of its layers rounded to 4 bits, or to 3 where 4 are published. The strictest test is an answer with the API's own probabilities: it also keeps out the three 4-bit copies of `qwen3-5-4b` and `qwen3-5-9b` that others publish and we tried, one of which gets past the questions alone. An answer without them shows which model wrote it, not that its weights weren't rounded.
- A receipt shows what EmpirioLabs returned for a request. It doesn't encrypt anything, and it doesn't show whether an answer is correct.
- A privacy test shows whether a link in a request was opened. It can't show that nothing was read or stored.
- GitHub's signature on a daily result shows which code ran, when, and what it reported. The test account, the privacy test's links and the record of opened links are EmpirioLabs' own, and anyone can see on GitHub when a run starts. A check with your own key, in [a fork](#the-daily-check) too, and a test with your own link rely on none of that.
- The signed results are EmpirioLabs' statement of its own checks. The model checks above let you confirm them yourself.

## Report a problem

Email support@empiriolabs.ai with "Security" in the subject line. A check that says `DOES NOT MATCH` or `NOT VERIFIED` is worth reporting: include the model ID, the time and the script's output.
