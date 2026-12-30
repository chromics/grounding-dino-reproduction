# Grounding DINO — Swin-B reproduction

Detect objects by describing them in text, then evaluate the same model on all 80 COCO categories. This reproduction uses the official pretrained Swin-B checkpoint and a local PyTorch implementation of its inference path.

**54.4 box AP on COCO val2017** across 5,000 images, with no additional training in this project. The checkpoint includes COCO training data, so this score measures reproduction on COCO and does not establish transfer to unseen categories.

| AP @ IoU 0.50–0.95 | AP50 | AP75 | Small | Medium | Large |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 54.4 | 71.4 | 59.7 | 37.5 | 58.9 | 69.7 |

The table comes from rescoring 570,726 saved detections against the original validation annotations with pycocotools. The full prediction dump is excluded.

## Try a prompt

Use a fresh Python 3.10–3.12 environment. Install a matching PyTorch and torchvision pair for your hardware, then run

```bash
python -m pip install -r requirements.txt
```

Download the [official Swin-B checkpoint](https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth) to `pretrained_weights/groundingdino_swinb_cogcoor.pth`. Only load trusted checkpoints. The first run fetches the BERT configuration and tokenizer from Hugging Face. For offline use, set `BERT_PATH` to a local bert-base-uncased directory.

```bash
python visualize.py --image photo.jpg --text "chair . television . person ." --threshold 0.25 --output detections.jpg
```

Replace `photo.jpg` with your image. Separate phrases with periods. The script draws scored boxes when predictions exceed the threshold. Add `--device cpu` to run without CUDA.

## Evaluate on COCO

Download the [2017 validation images and annotations](https://cocodataset.org/#download) and extract them into this layout.

```text
data/coco/
├── annotations/instances_val2017.json
└── val2017/
    ├── 000000000139.jpg
    └── ...
```

Run a small check first, then the full benchmark from the repository root. A GPU is recommended for the full run.

```bash
python -m tools.eval_coco --max-images 5
python -m tools.eval_coco --threshold 0.05 --output tools/coco_results_full.json
```

The evaluator converts normalized center coordinates to pixel boxes, maps token positions to COCO category IDs and scores only the requested image IDs. Short runs check the pipeline and are too small for a benchmark comparison.

## Debugging checkpoint compatibility

An early build loaded weights but returned near-zero AP. Matching parameter names left several differences in the forward pass undetected.

```mermaid
flowchart LR
    I[Image] --> S[Swin-B]
    P[Text phrases] --> B[BERT with phrase masks]
    S --> F[Cross-modal fusion]
    B --> F
    F --> Q[Language-guided queries]
    Q --> D[Transformer decoder]
    D --> O[Boxes and token scores]
```

- [Model assembly](grounding_dino_v2.py) follows the release's phrase attention masks, position IDs and prediction-head sharing settings.
- [Checkpoint loading](tools/load_checkpoint_v2.py) remaps backbone keys and reports missing and unused tensors. The Swin-B check matched all 1,106 model keys.
- [Deformable attention](core/official_compat/ms_deform_attn.py) falls back to PyTorch grid sampling when the compiled extension is unavailable.
- [Evaluation](tools/eval_coco.py) explicitly maps the 80 prompt positions to nonconsecutive category IDs. Overlapping phrases can still produce ambiguous token matches.

## Sources

Based on [Grounding DINO](https://arxiv.org/abs/2303.05499) by Liu et al. The transformer, fusion layers, deformable attention, Swin backbone and positional encoding use code from [IDEA Research's v0.1.0-alpha2 release](https://github.com/IDEA-Research/GroundingDINO/tree/v0.1.0-alpha2), adapted for local imports and checkpoint integration. See the [Apache 2.0 license](LICENSE) and source headers. Model weights and COCO data are distributed separately by their providers.
