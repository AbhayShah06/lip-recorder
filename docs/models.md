# Pretrained models

The app uses Auto-AVSR (visual speech recognition, `LRS3_V_WER19.1`) through a community int8 ONNX export. This page records why, what the licence allows, and what else was looked at. The numbers are the authors' claims, not measured here.

## Recommendation

**Use Auto-AVSR VSR `LRS3_V_WER19.1` via the community int8 ONNX export (Candidate 1).** It is the only candidate that already runs under ONNX Runtime with no fairseq/PyTorch install, fits in 203 MB, ran at about 20x realtime on a laptop CPU (timing only), and has a clean place to tap features (768-d encoder output, 25 fps). The weights are research and non-commercial use only. That is fine for personal use, but it means this app must not be sold or bundled into a commercial product.

## 1. Auto-AVSR VSR, LRS3_V_WER19.1 (CHOSEN)

| Item | Detail |
|---|---|
| Source | Code https://github.com/mpc001/auto_avsr (Apache-2.0). ONNX int8: https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx (community export, not by the authors) |
| Architecture | ResNet-18 3D-conv front end -> 12-layer Conformer encoder (768-d), hybrid CTC/attention; the ONNX holds encoder + CTC head only, SentencePiece unigram-5000 tokens (5049 outputs) |
| Reported WER | 19.1% on LRS3 test (authors, with beam search + RNN LM; trained on ~3,448 h: LRW, LRS2, LRS3, VoxCeleb2, AVSpeech). Zero-shot greedy on the ONNX: 28.6% fp32 / 28.5% int8 on first 100 LRS3 test clips; 25.4% on 20 raw face videos (from the model card). LRS3 is TED talks, frontal, high quality: expect it to be a lot worse on a webcam |
| Size | 203.4 MB int8 ONNX (original fp32 export 775 MB; PyTorch ckpt ~891 MB per the mpc001 page, 250 M params for the base model) |
| License | Code Apache-2.0. Weights: LRS3 (BBC/TED) data terms, research / non-commercial only. The ONNX card labels it "lrs3-research-non-commercial" |
| Download | `python export_onnx.py --download` (sha256 `da02d72e...f195b` checked). Files: `lipread_ctc.int8.onnx`, `tokens.json` |
| ONNX | Done by the community: opset 17, MatMulInteger int8, convs fp16. int8-vs-fp32 frame argmax agreement 0.993 (card). Max 500 frames (20 s) per call; we chunk |
| Speed | Measured: 250 frames (10 s) in 0.49 s on CPU ONNX Runtime (20x realtime), 3-run average. GPU providers were not tested. Only CPU and Azure providers are in the pip `onnxruntime`; try `onnxruntime-directml` or `onnxruntime-openvino` (int8 `MatMulInteger`/`DynamicQuantizeLinear` support on those is not checked). CPU is already fast enough |
| Cache this | Output of the final encoder LayerNorm `/encoder/after_norm/LayerNormalization_output_0`, shape [T, 768] at 25 fps. `export_onnx.py` exposes it as output `features`. The CTC head and SentencePiece vocab are only used for the zero-shot benchmark |
| Input | 88x88 grayscale mouth crop (center crop of 96x96), (x/255 - 0.421)/0.165, 25 fps |

Known limits: frozen encoder cannot adapt to low-res webcam mouths; fp32 or LoRA (tier B) would need the PyTorch checkpoint from the mpc001 repo (Google Drive links, not downloaded; 891 MB, over our 600 MB cap).

## 2. AV-HuBERT (Meta) visual encoder

| Item | Detail |
|---|---|
| Source | https://github.com/facebookresearch/av_hubert (archived 2024-09-01); checkpoints via https://facebookresearch.github.io/av_hubert |
| Architecture | Self-supervised masked multimodal cluster prediction; ResNet front end + Transformer (Base ~103 M / Large ~325 M params, not checked). Loaded through fairseq |
| WER | LRS3 VSR about 28-34% (Base, 30 h fine-tune), about 26-28% (Large, 433 h) from the paper, not checked |
| Size | Base/Large checkpoints from hundreds of MB to over 1 GB, not checked |
| License | "AV-HuBERT LICENSE AGREEMENT" with Meta; terms not read in full, assume non-commercial. Checkpoint license not stated separately. not checked |
| ONNX | Feasible in principle (torch.onnx on the visual branch) but fairseq 2022-era code on Python 3.12/Windows is painful. Not attempted |
| Why second | Self-supervised features are the better base for few-shot fine-tuning on a new speaker. If tier B LoRA is needed on free Kaggle/Colab, this is the candidate to try (generic cloud-safe takes only) |

## 3. Other recent options (not evaluated further)

- **mpc001 Visual_Speech_Recognition_for_Multiple_Languages** (https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages): LRS3 32.3%, LRS2 26.1% with 186 MB checkpoints (Google Drive); code "comparative or benchmarking purposes", non-commercial. Older, weaker than the Auto-AVSR checkpoint above. Its crop pipeline (RetinaFace or MediaPipe) is the reference for our `mouth.py`.
- **VALLR** (arXiv 2503.21408, code github.com/MarshallT-99/VALLR): claims 18.7% LRS3 WER with a phoneme-first design. Whether weights are published is not checked.
- **LLM-decoder hybrids** (VSP-LLM, AV-HuBERT + LLM, Sept 2025 study: 26.7-28.6% LRS3): heavy (multi-GB), too heavy for a typical laptop. LiteVSR (arXiv 2312.09727) is the lightweight line of work; checkpoint availability not checked.

## Caveats that apply to all

- Public WER is on frontal, well-lit, studio/TED video of spoken words. Silent mouthing on a laptop webcam is out of distribution: the number from `benchmark.py` on your own clips is the real baseline.
- Face crop scale in `mouth.py` (`--scale`) is relative to eye distance; the default of 1.2 was picked by testing (see [experiments.md](experiments.md)). Verify with `python mouth.py clip.mp4 --out preview` and compare with LRS3-style crops before trusting any zero-shot number.

## Integrity (checked by `python ml/doctor.py`, recorded in `ml/models/checksums.json`)

Verified 2026-12-03 against the official pages and matching the files on disk:

| File | Size | Upstream hash (source) |
|---|---|---|
| `lipread_ctc.int8.onnx` | 203357712 | sha256 `da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b` (Hugging Face LFS metadata) |
| `face_landmarker.task` | 3758596 | md5 `b0e7274907a1644404fef66b28dd6d85` (Google storage `x-goog-hash`; no SHA-256 published) |
| `tokens.json` | 78452 | git blob sha1 `d8b1a791d149559afe4b8bb5ccb68947539bbd6f` (Hugging Face) |
| `quantization.json` | 1183 | git blob sha1 `466e44066304a1d2bd1dba1b4c67fd48a3d6c076` (Hugging Face) |
| `lipread_enc.onnx` | 203357834 | none: derived locally by `export_onnx.py patch()`; SHA-256 is trust-on-first-use |

