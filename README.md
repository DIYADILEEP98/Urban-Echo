# Urban Echo
**Mapping urban sound in Dubai Internet City** · Python / Dash / Plotly / TensorFlow Lite

Which sound source changed the most in five minutes? Urban Echo lets you compare a neighborhood-wide trend with individual readings on a map. The interactive demo runs with 1,000 simulated observations and requires no microphone or model.

[Run the demo](#run-the-demo) · [Explore the audio pipeline](audio/run_model2.py) · [Read the 26-page engineering report](docs/design-report.pdf)

![Simulated construction and traffic levels across ten time slots, with construction reaching 68.2 dB at 09:10](docs/dashboard.png)

### Try this comparison

Select **Construction** and **Traffic**. Move the slider from **09:05** to **09:10**. The construction average rises from 60.9 to 68.2 dB while traffic stays near 64 dB. Use the map and table to inspect the points behind each average.

The line chart and box plots cover the full session. The map, gauge, histogram, category breakdown and table follow the selected time. The six zone markers stay fixed. Values are simulated, including confidence scores. The gauge shows an arithmetic mean for exploration, not a calibrated exposure measurement.

## Run the demo

Use Python 3.12. From the repository root in Windows PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe dashboard.py
```

On macOS or Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. Open [localhost:8050](http://localhost:8050). The OpenStreetMap background needs internet access.

To check the app in a second terminal, run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`. The tests cover page loading, all ten snapshots, category filtering and cleared selections.

## From the street to the screen

| Component | What it does | Status |
| --- | --- | --- |
| [Interactive dashboard](dashboard.py) | Maps readings and compares sources, temperature and humidity across ten five-minute intervals | Runnable simulation |
| [Audio classifier](audio/run_model2.py) | Converts a 20-second mono recording at 44.1 kHz into four five-second mel spectrograms for TensorFlow Lite | Inference code only, weights required |
| [Sensor enclosure and network](docs/design-report.pdf) | Combines a microphone, sound level meter and BME680 with a proposed LoRaWAN link | Engineering design and test plan |

<p align="center">
<img src="docs/enclosure-0.png" width="43%" alt="Urban Echo sensor housing CAD design">
<img src="docs/enclosure-1.png" width="43%" alt="Second CAD view showing the enclosure and mounting arrangement">
</p>

*Enclosure concepts from the team's design report, page 13.*

### Audio setup

Use a separate Python 3.11 environment with microphone access and PortAudio available. Install [the audio dependencies](audio/requirements.txt), place a compatible `model.tflite` inside `audio/`, then run `python run_model2.py` from that directory. The script starts recording immediately and saves a WAV file and spectrograms locally. Record only with permission.

The expected input is a normalized 128 × 128 RGB image with a batch dimension. Output order is **Busy street, Construction, Park**. Model weights are absent, so inference has not been validated. The dashboard uses its own four labels. Connecting the two requires a shared label set and timestamped events with location and calibrated sound levels.

## How to verify the audio classifier

The [design report, pp. 22–24](docs/design-report.pdf#page=22) describes a test plan. The public files do not include a trained model, training notebook or held-out prediction log. **No classifier accuracy has been verified from these files.** A confidence score describes one prediction. Accuracy needs independently labelled examples. The simulated map cannot supply these labels.

The [evaluation script](audio/evaluate.py) scores existing predictions without starting the microphone. It uses only the Python standard library.

1. Keep all segments from the same original recording in one split. Reserve test recordings before training or tuning.
2. Prepare a private CSV with header `clip_id,actual,predicted`. Use one unique ID per held-out five-second clip. Use the exact labels `Busy street`, `Construction` and `Park`. Get the actual label independently and the prediction from the model.
3. From the repository root, run the scorer and its unit tests.

```sh
python audio/evaluate.py heldout.csv
python -m unittest discover -s audio -p "test_evaluate.py" -v
```

The output includes clip counts, overall accuracy, precision and recall by class, and a confusion matrix with actual labels as rows. Undefined ratios appear as `null`. The script rejects duplicate IDs and unknown labels. It cannot check how the dataset was split. The small invented unit tests check arithmetic only.

When reporting an experiment, include the dataset source, recording split, test count, model version and aggregate output. Keep identifiable recordings private.

## Project team

ECTE 351 · Engineering Design and Management 3  
Diya Dileep, Vindya Vinith, Adela Hamad, Taha Alfuad, Mohammed Anas and Karim Kamal.

The public draft retains the team's design work with student numbers removed.
