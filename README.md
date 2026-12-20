# Object Detection Using YOLOv8: Baseline vs Fine-Tuned

Does fine-tuning YOLOv8n on drone images improve detection of small objects? This project compares the pretrained COCO YOLOv8n model (baseline) with the same architecture fine-tuned on the **VisDrone2019-DET** dataset, evaluated on the same 1,610 test images.

Course project for AI 375 Computer Vision (Assignment 2).

## Results

Evaluated on the VisDrone test-dev split (1,610 images, 75,102 objects), image size 640, same settings for both models.

| Metric | Baseline YOLOv8n | Fine-Tuned YOLOv8n |
|---|---|---|
| Precision | 0.4156 | **0.7051** |
| Recall | 0.1639 | **0.4344** |
| mAP@0.5 | 0.1595 | **0.4836** |
| mAP@0.5:0.95 | 0.0794 | **0.2598** |
| Inference time (ms) | 2.761 | 2.748 |
| FPS (model forward pass, T4 GPU) | 362.2 | 363.9 |

Fine-tuning raised precision by about 29 points and increased recall about 2.7 times and mAP@0.5 about 3 times, with the same inference speed.

**Important note on the evaluation:** the COCO baseline predicts 80 COCO classes, while VisDrone has 10 classes. A normal 10-class evaluation gave the baseline almost no credit (mAP@0.5 of 0.0106), so both models were evaluated **class-agnostic** (`single_cls=True`, `max_det=500`). The numbers above measure how well objects are found and localised, not whether the class name is correct.

## Sample detections

Ground truth (left), baseline (middle) and fine-tuned model (right) on the same five test images:

![Ground truth vs baseline vs fine-tuned](five_image_comparison.png)

The baseline misses most small and distant objects, while the fine-tuned model finds many more of them. In crowded scenes it still misses a large share of the tiny objects.

## Demo video

[`demo_output.mp4`](demo_output.mp4) (18 seconds) shows the fine-tuned model running frame by frame on an aerial traffic video, with boxes, class labels, confidence scores and an FPS counter. The FPS in the video (about 5) was measured on a Colab CPU for the whole pipeline including drawing, so it is lower than the GPU forward-pass FPS in the table above.

## Dataset

- **VisDrone2019-DET**, Kaggle version: `banuprasadb/visdrone-dataset` (YOLO format)
- 10 classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor

| Split | Images | Use |
|---|---|---|
| Train | 6,471 | Fine-tuning |
| Validation | 548 | Monitoring and best-model selection |
| Test-dev | 1,610 | Final evaluation only (never used for training) |

The test-challenge split has no labels and was not used.

## Training configuration

| Parameter | Value |
|---|---|
| Model / weights | YOLOv8n, initialised from `yolov8n.pt` |
| Epochs | 30 (early-stopping patience 10, all epochs completed) |
| Batch size | 16 |
| Image size | 640 x 640 |
| Optimizer | SGD (momentum 0.937), initial learning rate 0.01 |
| Random seed | 42 (deterministic) |
| Hardware | Google Colab, NVIDIA Tesla T4 |
| Training time | about 1.06 hours |

The full configuration is in [`args.yaml`](args.yaml) and the epoch-by-epoch history in [`results.csv`](results.csv).

## Repository contents

| File | Description |
|---|---|
| `Small_Object_Detection_YOLOv8.ipynb` | Complete notebook with all outputs |
| `best.pt` | Best fine-tuned weights (selected on the validation set) |
| `args.yaml` | Training configuration |
| `results.csv` | Training and validation metrics per epoch |
| `five_image_comparison.png` | Ground truth vs baseline vs fine-tuned on five test images |
| `demo_output.mp4` | Real-time detection demo video |
| `README.txt` | Dataset details, preprocessing, environment and reproduction notes |

## How to reproduce

1. Open the notebook in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Create a Kaggle API token and enter it when the notebook asks for it (the token is not stored in the notebook).
3. Run all cells from top to bottom. The notebook downloads the dataset, evaluates the baseline, fine-tunes the model, evaluates it on the test split and creates the comparison figures.

**Environment used:** Python 3.13, Ultralytics 8.4.250, PyTorch 2.14.1 (CUDA), OpenCV, Matplotlib, Pandas, PyYAML.

To run the fine-tuned model on your own image:

```python
from ultralytics import YOLO

model = YOLO("best.pt")
results = model.predict("your_image.jpg", imgsz=640, conf=0.25, save=True)
```

## Limitations

- The comparison is class-agnostic, so it does not measure 10-class classification accuracy.
- Small classes remain weak. On the validation set, bicycle has mAP@0.5 of 0.063 and awning-tricycle 0.110, against 0.725 for car.
- YOLOv8n is the smallest YOLOv8 model, and 640 px input loses detail for tiny objects. Larger models, higher resolution or longer training would likely help.
- The baseline was trained on COCO and the fine-tuned model on VisDrone, so the comparison shows the benefit of domain adaptation, not a better architecture. Results come from a single training run with one seed.

## Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [VisDrone dataset](https://github.com/VisDrone/VisDrone-Dataset)

## Author

Manahil Aslam
