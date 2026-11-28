# Still-photo dataset: inhaler in mouth (correct) vs outside mouth (wrong)

The photos stay in their original folder (not copied into the repo). `labels.csv` assigns each file a label:

| label | meaning | count |
|---|---|---|
| `correct` | mouthpiece inside the mouth, lips closed around it | 39 |
| `wrong_outside_mouth` | inhaler held away from or in front of the mouth, not inside it | 38 |
| `exclude` | not used for training; `exclude_reason` says why (nebulizer, mask/spacer, diagram or multi-panel, duplicate, ambiguous) | 55 |

To change a label, edit the `label` column and retrain.

```bash
# train (compares backbones with 5x repeated 5-fold CV, keeps the best one)
python training/train_image_classifier.py --images "C:/Users/<you>/OneDrive/Desktop/Using Dataset/Using Dataset" \
       --backbone efficientnet_v2_s,clip_vit_b16,clip_vit_l14
# predict new photos
python training/predict_image.py new_photo.jpg some_folder/
```

Outputs: `models/inhaler_mouth_clf.joblib` (model) and `models/inhaler_mouth_clf_report.json`
(per-backbone accuracy, confusion matrix, and the photos misclassified in cross-validation).

## Results (5-fold CV repeated 5 times, 77 photos)

| features | CV accuracy |
|---|---|
| **EfficientNet-V2-S, whole photo (saved model)** | **0.77 ± 0.13** |
| CLIP ViT-B/16 + MediaPipe mouth crop | 0.77 ± 0.11 |
| EfficientNet-V2-S + mouth crop | 0.75 |
| ConvNeXt-Tiny | 0.73 |
| CLIP ViT-B/16 | 0.71 |
| ResNet-50 | 0.69 |
| CLIP ViT-L/14 | 0.68 |
| EfficientNet-B0 fine-tuned end-to-end (`finetune_image_classifier.py`, 3 of 5 folds) | ~0.68 |

MediaPipe found a face in only 33 of the 77 photos (most are close-ups or side views), so the
mouth crop added little. Most errors are an inhaler held just in front of an open mouth, predicted
as "correct".

Limitation: these are mostly stock photos, with one photo per person. The accuracy reported here
is not a measure of performance on a live webcam. Add your own labelled webcam frames for that.
