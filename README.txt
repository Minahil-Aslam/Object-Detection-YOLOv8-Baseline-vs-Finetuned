
SMALL OBJECT DETECTION USING YOLOv8
Baseline vs Fine-Tuned Model

1. PROJECT DESCRIPTION
This project compares a pretrained YOLOv8n model with a fine-tuned
YOLOv8n model for small object detection using the VisDrone dataset.

2. DATASET
Dataset: VisDrone2019-DET
Source: Kaggle - banuprasadb/visdrone-dataset

Training images: 6471
Validation images: 548
Test-dev images: 1610
Number of classes: 10

Classes:
pedestrian, people, bicycle, car, van, truck, tricycle,
awning-tricycle, bus, motor.

3. PREPROCESSING
- Images resized to 640 x 640 during model training and evaluation.
- YOLO-format annotations used.
- Bounding boxes represented using normalized coordinates.
- Training split used for model training.
- Validation split used for monitoring and model selection.
- Test-dev split used for final evaluation.
- Test data was not used for training.

4. MODEL CONFIGURATION
Architecture: YOLOv8n
Pretrained weights: yolov8n.pt
Fine-tuning epochs: 30
Batch size: 16
Image size: 640
Optimizer: SGD
Initial learning rate: 0.01
Random seed: 42
Device: NVIDIA Tesla T4 GPU

5. SOFTWARE ENVIRONMENT
Platform: Google Colab
Python: 3.13.18
Ultralytics: 8.4.250
PyTorch: 2.14.1+cu130

Libraries:
- Ultralytics
- OpenCV
- Matplotlib
- Pandas
- Seaborn
- PyYAML

6. FINAL TEST RESULTS

Metric                  Baseline       Fine-Tuned
Precision               0.4156         0.7051
Recall                  0.1639         0.4344
mAP@0.5                 0.1595         0.4836
mAP@0.5:0.95            0.0794         0.2598
Inference time (ms)     2.7610         2.7481

Evaluation used single_cls=True and max_det=500 for both models.
Therefore, the comparison evaluates class-agnostic detection performance
and does not measure 10-class classification accuracy.

7. REPRODUCIBILITY
Use the same dataset splits, image size and evaluation settings.
The fine-tuned best checkpoint is stored at:
results/finetuned/yolov8n_visdrone-2/weights/best.pt

Training history:
results/finetuned/yolov8n_visdrone-2/results.csv

8. VISUALIZATIONS
visualizations/baseline/
visualizations/finetuned/
visualizations/ground_truth/
visualizations/model_comparison.png
visualizations/training_validation_loss.png

9. CONCLUSION
Fine-tuning improved precision, recall, mAP@0.5 and mAP@0.5:0.95
on the VisDrone test-dev dataset compared with the pretrained baseline.
