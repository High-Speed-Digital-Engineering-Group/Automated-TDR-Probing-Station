# Automated TDR Probing Station

Control software for a cost-effective, automated PCB TDR probing station, accompanying the paper
*A Cost-Effective, Automated PCB TDR Probing Station* (Kadkhodayan et al.). A repurposed 3D printer
gantry ([Klipper](https://www.klipper3d.org/)) positions a custom probe on test points found from
Gerber files or by a CNN-based camera pipeline. A VNA ([LibreVNA](https://github.com/jankae/LibreVNA))
sweep is converted to a time-domain impedance profile, so characteristic impedance can be verified
unattended. The FastAPI backend and web interface run on an NVIDIA Jetson (JetPack, CUDA 12.6, TensorRT 10.3).

## Layout
| Path | Purpose |
|---|---|
| `main.py`, `static/` | FastAPI app and web pages |
| `scripts/` | Automation library (printer, camera, gerber parsing, path planning, CNN/TDR handlers) |
| `cv/` | TensorRT inference script, training script (`train_CNN.py`), `.engine` and the source `.onnx` model |
| `hardware/` | Mechanical CAD (`.step`: bed mount, probe head) and probe interface PCB (Altium) |
| `TDRdir/librevna/` | LibreVNA measurement scripts |
| `dataFiles/` | Runtime data (images, coords, gcode, logs, TDR runs). `gerbers/` has one sample board |

## Requirements
- Jetson with JetPack 6 (Ubuntu 22.04, Python 3.10, CUDA, TensorRT 10.3, pycuda)
- [Klipper](https://www.klipper3d.org/) + [Moonraker](https://moonraker.readthedocs.io/) on the same machine (`http://localhost:7125`)
- USB camera on `/dev/video0` (developed with an e-con See3CAM_130, 4208x3120)
- LibreVNA, connected by USB
- Internet access in the browser (Bootstrap is loaded from a CDN)

## Setup
```bash
/usr/bin/python3.10 -m venv --system-site-packages .venv   # system packages provide tensorrt / pycuda
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```
`tensorrt` and `pycuda` are not in `requirements.txt`; install them with JetPack / from NVIDIA.
The CNN runs in a separate `python3.10` process. Set `CNN_PYTHON` if yours is elsewhere.
The web interface has no authentication, so only expose it on a trusted network.

## LibreVNA
Developed with LibreVNA-GUI v1.6.5. The app talks to the GUI's SCPI server on `localhost:19542`.

### Install (Jetson / ARM64)
The Ubuntu zip on the LibreVNA releases page is x86-64 only (use it on a PC). On a Jetson, build from source:
```bash
sudo apt install build-essential git qt6-base-dev qt6-tools-dev libqt6svg6-dev libgl-dev libusb-1.0-0-dev
git clone --branch v1.6.5 https://github.com/jankae/LibreVNA.git ~/LibreVNA
cd ~/LibreVNA/Software/PC_Application/LibreVNA-GUI
qmake6 LibreVNA-GUI.pro
make -j4
```
Allow USB access without root, then replug the VNA:
```bash
sudo tee /etc/udev/rules.d/51-vna.rules <<'RULES'
SUBSYSTEMS=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="564e", MODE:="0666"
SUBSYSTEMS=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="4121", MODE:="0666"
SUBSYSTEMS=="usb", ATTRS{idVendor}=="1209", ATTRS{idProduct}=="4121", MODE:="0666"
RULES
sudo udevadm control --reload-rules
```

### Run
Keep it running while the web app is in use. `--port` enables the SCPI server:
```bash
./LibreVNA-GUI --port 19542                                      # with window
QT_QPA_PLATFORM=offscreen ./LibreVNA-GUI --port 19542 --no-gui   # headless
```

### Calibrate
Redo this for your own VNA and cables. Do not reuse someone else's file.
1. In the GUI, set 1 MHz to 6 GHz, 501 points, IF bandwidth 1 kHz (the values in `run_librevna.py`).
2. From the Calibration menu, run a 1-port SOL calibration on port 1 with Short, Open and Load.
   Where you attach them sets time zero.
3. Save it as `TDRdir/librevna/calibration.cal`. The repository path must not contain spaces.

The script loads that file before every sweep. Without it, it uses whatever calibration is active
in the GUI and warns if there is none. `calibration.cal` is gitignored.

### Check the connection
```bash
python3 TDRdir/librevna/run_librevna.py /tmp/test.s1p
```

## Settings specific to the original setup
Re-measure these for different hardware:
| Setting | File |
|---|---|
| ArUco marker positions (pixel and gantry mm) | `scripts/cnn_handler.py` |
| Camera position, resolution, focus | `scripts/cameraInterfaceFunctions.py` |
| Probe heights, speeds, end position | `scripts/pathPlanner.py` |
| TDR time window (`TDR_MEASURE_*_TIME`) | `scripts/trailRunner.py` |

## Rebuilding the TensorRT engine
`cv/optimized_pcb_model_max.engine` is specific to the GPU and TensorRT version it was built on
(Jetson, TensorRT 10.3). On different hardware or version, rebuild it from the ONNX model:
```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=cv/pcb_model_max.onnx \
  --saveEngine=cv/optimized_pcb_model_max.engine \
  --fp16
```

## Training the model
`cv/train_CNN.py` trains the segmentation model (PyTorch, `segmentation_models_pytorch`) and exports `pcb_model_max.onnx`.
It expects an `images/` folder and a CVAT-style `annotations.xml` (see `CONFIG` at the top of the script) and was run
on a desktop GPU, not the Jetson. Training dependencies (`torch`, `albumentations`, `segmentation_models_pytorch`,
`scikit-learn`) are not in `requirements.txt`. Then rebuild the engine as above.

## License
- Software (`main.py`, `scripts/`, `static/`, `cv/`, `TDRdir/`): MIT, see [LICENSE](LICENSE)
- Hardware (`hardware/`): CERN-OHL-P-2.0, see [hardware/LICENSE](hardware/LICENSE)
