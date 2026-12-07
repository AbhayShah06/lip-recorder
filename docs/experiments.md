# What moved accuracy, and what did not

All numbers are from one person with about 430 clips, scored on 78 clips set aside for testing. That is small: differences under about 2 points are noise. The scripts are the `ml/exp_*.py` files; most take no arguments and read the active profile (`LIP_PROFILE_DIR`).

## Helped

- **A wider mouth crop.** Crop width went from 1.0 to 1.2 times the eye distance. Pretrained model alone: 74.4% to 72.2% word error. After training: 68.1% to 66.4%. The curve peaks around 1.15 to 1.3 (`exp_crop.py`).
- **Averaging five models** trained from different seeds. About 1.5 to 2 points over a single model, and it removes the need to pick a best epoch from a tiny test set (`exp_ens.py`).
- **Using the augmented copies.** The feature extractor already made slowed and sped-up copies of each clip, but the trainer never read them. It does now (speed 0.75 to 1.3).
- **Training on all clips at the end.** After the held-out check passes, the same recipe is run again including those clips.
- **Language model weights.** Alpha 0.7 to 0.45 and beta 1.5 to 1.75, tuned with the test phrases removed from the language model's text so it cannot just look the answer up. About 64% to 60% on new phrases (`exp_lm.py`).
- **A stricter phrase snap.** The snap margin went from 4.0 to 2.5. With a large phrase list, 4.0 pushed new sentences onto the wrong practised phrase and made them 6 points worse. 2.5 keeps practised phrases at about 13% error without hurting new ones (`exp_snap2.py`).
- **Averaging three slightly shifted crops** when reading. About 1 point, at about 0.6 seconds of extra delay (`exp_tta.py`).
- **Keeping half a second of video before the detected start.** Quiet first words start before motion crosses the threshold. The busiest part of most clips was the stretch just before the detected start.
- **Splitting practice lines into clauses** for the phrase list, so "Can you hear me now? My laptop is acting up." also gives "can you hear me now".

## No measurable effect

Adapter width (48, 96, 192), a wider convolution kernel, two blocks instead of one, pulling the model towards the pretrained one, dropout at 0.2 or 0.4, weight decay, learning rates, 4, 6 or 9 epochs, extra time masks, stretching features in time, training without augmented copies (`exp_lab.py`). Vertical shift of the crop, contrast equalisation, per-clip or per-frame normalisation and the smoothing window of the crop also made no difference (`exp_crop.py`).

## Not tried or not possible here

- Fine-tuning the encoder itself. It ships as a compiled int8 ONNX file. Fine-tuning needs the PyTorch checkpoint (about 1 GB) and a GPU to be practical.
- Other pretrained models. See [models.md](models.md). None of the open ones found was clearly better than Auto-AVSR on the standard benchmark.
- Learning from live use without corrections. Live captures only become training data once you fix the text.

## Takeaway

For one person, the number of their own clips matters more than any setting. The decoder tricks (language model, phrase snap) give the biggest gains on phrases you say often.
