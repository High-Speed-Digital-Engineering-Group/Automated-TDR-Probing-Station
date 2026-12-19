from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse, Response
from pydantic import BaseModel
import cv2
import subprocess
import os
import shutil
import io
import zipfile
import mimetypes
import logging
from pathlib import Path
import threading
import asyncio
import json
from collections import deque
from datetime import datetime

# All data, model and page paths are relative to the repository root
os.chdir(Path(__file__).resolve().parent)

# Add these imports
from scripts.printerInterfaceFunctions import PrinterInterface, PrinterReturn
from scripts.gerberParser import Gerber2Holes
from scripts.pathPlanner import Plan2Path
from scripts.trailRunner import TrailRunner
from scripts.dataVisualizer import DataVisualizer
from scripts.cameraInterfaceFunctions import CameraInterface
from scripts.cnn_handler import CNNHandler
from scripts.tdr_handler import TDRHandler

# Pydantic models
class FileSelectRequest(BaseModel):
    filename: str

app = FastAPI()

printer = PrinterInterface()
gerber_parser = Gerber2Holes()
path_planner =  Plan2Path()
tdr = TDRHandler("TDRdir/librevna/run_librevna.py","TDRdir/librevna/","dataFiles/tdr_run/")
Path("dataFiles/renders").mkdir(parents=True, exist_ok=True)
visualizer = DataVisualizer("dataFiles/renders/tdr_visualization.png")

def create_trail_runner(tdr_handler: TDRHandler, visualizer_handler: DataVisualizer) -> TrailRunner:
    """Create TrailRunner across old/new constructor signatures."""
    try:
        return TrailRunner(tdr_handler=tdr_handler, visualizer=visualizer_handler)
    except TypeError:
        try:
            return TrailRunner(tdr_handler=tdr_handler)
        except TypeError:
            return TrailRunner(tdr_handler, visualizer_handler)

def command_success(result) -> bool:
    """Normalize command success across script versions."""
    if isinstance(result, PrinterReturn):
        return result.success
    if isinstance(result, bool):
        return result
    return True

def command_log(result, success_msg: str = "Success", failure_msg: str = "Failed") -> str:
    """Normalize command log output across script versions."""
    if isinstance(result, PrinterReturn):
        return result.logoutput or (success_msg if result.success else failure_msg)
    if isinstance(result, bool):
        return success_msg if result else failure_msg
    return str(result)

def clear_tdr_run_subfolders(base_dir: Path | str = Path("dataFiles/tdr_run")) -> None:
    """Delete all subfolders inside tdr_run before starting a workflow."""
    tdr_run_path = Path(base_dir)
    tdr_run_path.mkdir(parents=True, exist_ok=True)

    for entry in tdr_run_path.iterdir():
        if entry.is_dir():
            try:
                shutil.rmtree(entry)
            except Exception as exc:
                logger.warning(f"Failed to remove TDR run subfolder {entry}: {exc}")

def create_results_zip_bytes() -> bytes:
    """Create a ZIP containing default_image and all subfolders inside dataFiles/tdr_run."""
    image_dir = Path("dataFiles/images")
    tdr_run_path = Path("dataFiles/tdr_run")
    image_candidates = [
        image_dir / "default_photo.png",
        image_dir / "default_photo.jpg",
        image_dir / "default_photo.jpeg",
    ]

    existing_images = [candidate for candidate in image_candidates if candidate.exists() and candidate.is_file()]

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for image_path in existing_images:
            archive.write(image_path, arcname=f"{image_path.name}")

        if tdr_run_path.exists() and tdr_run_path.is_dir():
            for subfolder in sorted(tdr_run_path.iterdir()):
                if not subfolder.is_dir():
                    continue

                for root, _, files in os.walk(subfolder):
                    root_path = Path(root)
                    for file_name in files:
                        full_path = root_path / file_name
                        arcname = full_path.relative_to(tdr_run_path)
                        archive.write(full_path, arcname=str(arcname))

    zip_buffer.seek(0)
    return zip_buffer.getvalue()

def list_tdr_run_folders(base_dir: Path | str = Path("dataFiles/tdr_run")) -> list[str]:
    """List immediate subfolder names under dataFiles/tdr_run."""
    tdr_run_path = Path(base_dir)
    if not tdr_run_path.exists() or not tdr_run_path.is_dir():
        return []
    return sorted([entry.name for entry in tdr_run_path.iterdir() if entry.is_dir()])

def resolve_tdr_graph_file(folder_name: str, base_dir: Path | str = Path("dataFiles/tdr_run")) -> Path | None:
    """Resolve the graph image inside a selected tdr_run subfolder."""
    tdr_run_path = Path(base_dir)
    folder_path = (tdr_run_path / folder_name).resolve()

    try:
        folder_path.relative_to(tdr_run_path.resolve())
    except ValueError:
        return None

    if not folder_path.exists() or not folder_path.is_dir():
        return None

    preferred_patterns = [
        "*impedance*.png",
        "*impedance*.jpg",
        "*impedance*.jpeg",
        "*.png",
        "*.jpg",
        "*.jpeg",
    ]

    for pattern in preferred_patterns:
        matches = sorted(folder_path.glob(pattern))
        if matches:
            return matches[0]

    return None

def resolve_tdr_csv_file(folder_name: str, base_dir: Path | str = Path("dataFiles/tdr_run")) -> Path | None:
    """Resolve the CSV file inside a selected tdr_run subfolder."""
    tdr_run_path = Path(base_dir)
    folder_path = (tdr_run_path / folder_name).resolve()

    try:
        folder_path.relative_to(tdr_run_path.resolve())
    except ValueError:
        return None

    if not folder_path.exists() or not folder_path.is_dir():
        return None

    matches = sorted(folder_path.glob("*.csv"))
    return matches[0] if matches else None

trail_runner = create_trail_runner(tdr_handler=tdr, visualizer_handler=visualizer)
camera = CameraInterface()
cnn = CNNHandler("cv/cvTesting.py")
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Replace previous SSE_LEVEL_NUM and single handler setup with separate handlers/queues:
SSE_LEVEL_NUM = 25
logging.addLevelName(SSE_LEVEL_NUM, "SSE")

# Helper so code can call logging.sse("msg") or logger.sse("msg")
def _sse_log(msg, *args, **kwargs):
    logging.log(SSE_LEVEL_NUM, msg, *args, **kwargs)

logging.sse = _sse_log
logging.Logger.sse = lambda self, msg, *args, **kwargs: self.log(SSE_LEVEL_NUM, msg, *args, **kwargs)

# In-memory histories and asyncio queues
info_history = deque(maxlen=500)
info_queue = asyncio.Queue()

sse_history = deque(maxlen=500)
sse_queue = asyncio.Queue()

# Persistent log file configuration
LOG_DIR = Path("dataFiles/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
current_log_file = None
log_file_lock = threading.Lock()

def get_current_log_filepath():
    """Get the current log file path based on date"""
    global current_log_file
    date_str = datetime.now().strftime("%Y-%m-%d")
    log_path = LOG_DIR / f"workflow_{date_str}.log"
    
    with log_file_lock:
        # Create new file if it doesn't exist
        if not log_path.exists():
            log_path.touch()
        current_log_file = log_path
    
    return log_path

def append_to_log_file(entry):
    """Append a log entry to the persistent log file"""
    try:
        log_path = get_current_log_filepath()
        with log_file_lock:
            with open(log_path, 'a', encoding='utf-8') as f:
                timestamp = entry.get('time', datetime.utcnow().isoformat() + 'Z')
                level = entry.get('level', 'INFO')
                msg = entry.get('msg', '')
                f.write(f"[{timestamp}] {level}: {msg}\n")
    except Exception as e:
        # Silently fail to avoid logging recursion
        pass

def load_logs_from_file(log_path: Path = None):
    """Load logs from a file into memory"""
    if log_path is None:
        log_path = get_current_log_filepath()
    
    logs = []
    try:
        if log_path.exists():
            with open(log_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        # Parse log line: [timestamp] LEVEL: message
                        try:
                            import re
                            match = re.match(r'\[(.*?)\] (\w+): (.*)', line)
                            if match:
                                timestamp, level, msg = match.groups()
                                logs.append({
                                    'time': timestamp,
                                    'level': level,
                                    'msg': msg
                                })
                            else:
                                # Fallback for unparseable lines
                                logs.append({
                                    'time': datetime.utcnow().isoformat() + 'Z',
                                    'level': 'INFO',
                                    'msg': line
                                })
                        except:
                            pass
    except Exception as e:
        pass
    
    return logs

#halt call
halt_event = threading.Event()

# Workflow state management
workflow_lock = threading.Lock()
workflow_state = {
    "running": False,
    "paused": False,
    "current": 0,
    "total": 0,
    "current_command": "",
    "error": None,
    "status": "idle",  # idle, running, paused, complete, error
    "uploaded_file": None
}

cnn_lock = threading.Lock()
cnn_state = {
    "running": False,
    "status": "idle",  # idle, running, stopping, halted, complete, error
    "error": None,
    "current": 0,
    "total": 0,
    "current_command": "",
}

# Filter to accept only records from our module-level logger
class LoggerNameFilter(logging.Filter):
    def __init__(self, name):
        super().__init__()
        self.target_name = name
    def filter(self, record):
        # Only accept records that come from the exact logger name we use (so external uvicorn/app logs won't be captured)
        return record.name == logger.name

class SuppressCnnPhotoMetaAccessFilter(logging.Filter):
    """Suppress uvicorn access-log spam for frequent CNN polling endpoints."""
    def filter(self, record):
        message = record.getMessage()
        return (
            "GET /cnn/photo/meta" not in message
            and "GET /cnn/status" not in message
            and "GET /workflow/status" not in message
        )

class InfoLogHandler(logging.Handler):
    """Capture only INFO+ logs for the web UI log panel."""
    def emit(self, record):
        try:
            if record.levelno < logging.INFO:
                return
            msg = self.format(record)
            entry = {"level": record.levelname, "msg": msg, "time": datetime.utcnow().isoformat() + "Z"}
            info_history.append(entry)
            append_to_log_file(entry)  # Write to persistent log file
            try:
                loop = asyncio.get_event_loop()
                loop.call_soon_threadsafe(info_queue.put_nowait, entry)
            except RuntimeError:
                # no running loop yet
                pass
        except Exception:
            pass

class SseOnlyHandler(logging.Handler):
    """Capture only records logged at SSE_LEVEL_NUM (custom SSE messages)."""
    def emit(self, record):
        try:
            if record.levelno != SSE_LEVEL_NUM:
                return
            msg = self.format(record)
            entry = {"level": record.levelname, "msg": msg, "time": datetime.utcnow().isoformat() + "Z"}
            sse_history.append(entry)
            try:
                loop = asyncio.get_event_loop()
                loop.call_soon_threadsafe(sse_queue.put_nowait, entry)
            except RuntimeError:
                pass
        except Exception:
            pass

# Attach handlers only once and restrict them to our logger name to avoid duplicates from uvicorn/other loggers
root_logger = logging.getLogger()
uvicorn_access_logger = logging.getLogger("uvicorn.access")

# Suppress frequent access log lines from CNN polling endpoints
if not any(isinstance(f, SuppressCnnPhotoMetaAccessFilter) for f in uvicorn_access_logger.filters):
    uvicorn_access_logger.addFilter(SuppressCnnPhotoMetaAccessFilter())

# Only add InfoLogHandler if not already present
if not any(isinstance(h, InfoLogHandler) for h in root_logger.handlers):
    info_handler = InfoLogHandler()
    info_handler.setLevel(logging.INFO)
    info_handler.setFormatter(logging.Formatter("%(message)s"))
    info_handler.addFilter(LoggerNameFilter(logger.name))
    root_logger.addHandler(info_handler)

# Only add SseOnlyHandler if not already present
if not any(isinstance(h, SseOnlyHandler) for h in root_logger.handlers):
    sse_only_handler = SseOnlyHandler()
    sse_only_handler.setLevel(SSE_LEVEL_NUM)
    sse_only_handler.setFormatter(logging.Formatter("%(message)s"))
    sse_only_handler.addFilter(LoggerNameFilter(logger.name))
    root_logger.addHandler(sse_only_handler)

# Add homing status & lock
homing_lock = threading.Lock()
homing_status = {"running": False, "last_result": None, "error": None}

# Startup: restore today's logs
@app.on_event("startup")
async def startup_event():
    try:
        # Load today's logs into memory
        logs = load_logs_from_file()
        for log_entry in logs:
            info_history.append(log_entry)
        logger.info(f"Loaded {len(logs)} historical log entries from file")
    except Exception as e:
        logger.error(f"Startup failed to load historical logs: {e}")

# --- Serve Web GUI ---
@app.get("/", response_class=HTMLResponse)
def get_index():
    with open("static/index.html") as f:
        return f.read()

@app.get("/workflow.html", response_class=HTMLResponse)
def get_workflow():
    with open("static/workflow.html") as f:
        return f.read()

@app.get("/logpage.html", response_class=HTMLResponse)
def get_logpage():
    with open("static/logpage.html") as f:
        return f.read()

@app.get("/cnn.html", response_class=HTMLResponse)
def get_cnn():
    with open("static/cnn.html") as f:
        return f.read()

@app.get("/analysis.html", response_class=HTMLResponse)
def get_analysis():
    with open("static/analysis.html") as f:
        return f.read()

@app.get("/analysis/tdr/folders")
async def analysis_tdr_folders():
    """Return available tdr_run subfolders for analysis selection."""
    return {"folders": list_tdr_run_folders()}

@app.get("/analysis/tdr/graph/{folder_name}")
async def analysis_tdr_graph(folder_name: str):
    """Return graph image for the selected tdr_run subfolder."""
    graph_path = resolve_tdr_graph_file(folder_name)
    if graph_path is None:
        raise HTTPException(status_code=404, detail="Graph not found for selected folder")

    media_type = mimetypes.guess_type(str(graph_path))[0] or "application/octet-stream"
    return FileResponse(path=graph_path, media_type=media_type)

@app.get("/analysis/tdr/download/{folder_name}")
async def analysis_tdr_download(folder_name: str):
    """Download ZIP containing only CSV and graph for selected tdr_run point."""
    graph_path = resolve_tdr_graph_file(folder_name)
    csv_path = resolve_tdr_csv_file(folder_name)

    if graph_path is None or csv_path is None:
        raise HTTPException(status_code=404, detail="CSV or graph not found for selected folder")

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(csv_path, arcname=csv_path.name)
        archive.write(graph_path, arcname=graph_path.name)

    zip_buffer.seek(0)
    return Response(
        content=zip_buffer.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{folder_name}_tdr_results.zip"',
            "Cache-Control": "no-store, max-age=0",
        },
    )

def _resolve_cnn_photo_path() -> Path | None:
    """Resolve the latest available CNN photo path."""
    candidate_paths = [
        Path("dataFiles/images/default_image.png"),
        Path("dataFiles/images/default_image.jpg"),
        Path("dataFiles/images/default_image.jpeg"),
        Path("dataFiles/images/default_photo.png"),
        Path("dataFiles/images/default_photo.jpg"),
        Path("dataFiles/images/default_photo.jpeg"),
    ]
    return next((p for p in candidate_paths if p.exists()), None)

@app.get("/cnn/photo/meta")
async def get_cnn_photo_meta():
    """Return metadata for the active CNN photo used by the UI preview."""
    image_path = _resolve_cnn_photo_path()
    if image_path is None:
        return {"exists": False}

    stat = image_path.stat()
    return {
        "exists": True,
        "name": image_path.name,
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
    }

@app.get("/cnn/photo")
async def get_cnn_photo():
    """Return a browser-friendly preview of the latest CNN camera image."""
    image_path = _resolve_cnn_photo_path()
    if image_path is None:
        raise HTTPException(status_code=404, detail="CNN photo not taken or found")

    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=500, detail="Unable to load CNN photo")

    max_width = 1280
    height, width = frame.shape[:2]
    if width > max_width:
        scale = max_width / float(width)
        frame = cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)

    success, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not success:
        raise HTTPException(status_code=500, detail="Unable to encode CNN photo preview")

    return Response(
        content=encoded.tobytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )

@app.get("/results/download")
async def download_results_zip():
    """Download ZIP with default_image and all tdr_run subfolders."""
    zip_bytes = create_results_zip_bytes()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"workflow_results_{timestamp}.zip"
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store, max-age=0",
        },
    )

@app.post("/startcnn")
async def start_cnn(background_tasks: BackgroundTasks):
    """Start CNN inference workflow."""
    with cnn_lock:
        if cnn_state["running"]:
            raise HTTPException(status_code=409, detail="CNN workflow already running")
        cnn_state["running"] = True
        cnn_state["status"] = "running"
        cnn_state["error"] = None
        cnn_state["current"] = 0
        cnn_state["total"] = 0
        cnn_state["current_command"] = ""
    
    def run_cnn_workflow():
        try:
            halt_event.clear()  # Reset halt flag at start
            clear_tdr_run_subfolders()

            home_result = printer.force_home() if hasattr(printer, "force_home") else printer.send_gcode_to_moonraker("G28")
            if not command_success(home_result):
                error_msg = f"Printer homing failed before CNN workflow: {command_log(home_result)}"
                logger.error(error_msg)
                with cnn_lock:
                    cnn_state["status"] = "error"
                    cnn_state["error"] = error_msg
                    cnn_state["running"] = False
                return

            if halt_event.is_set():
                logger.info("CNN workflow halted by user")
                with cnn_lock:
                    cnn_state["status"] = "halted"
                    cnn_state["running"] = False
                return

            if not camera.takePhoto("dataFiles/images/default_photo.png"):
                error_msg = "Camera capture failed"
                logger.error(error_msg)
                with cnn_lock:
                    cnn_state["status"] = "error"
                    cnn_state["error"] = error_msg
                    cnn_state["running"] = False
                return

            if halt_event.is_set():
                logger.info("CNN workflow halted by user")
                with cnn_lock:
                    cnn_state["status"] = "halted"
                    cnn_state["running"] = False
                return

            if not cnn.main_workflow("dataFiles/images/default_photo.png","dataFiles/coords/cnn_output_coords.csv"):
                error_msg = "CNN workflow failed"
                logger.error(error_msg)
                with cnn_lock:
                    cnn_state["status"] = "error"
                    cnn_state["error"] = error_msg
                    cnn_state["running"] = False
                return

            gholes, tholes = cnn.get_hole_lists()
            logger.info(f"Detected {len(gholes)} ground holes and {len(tholes)} transmission holes from CNN output")
            print("gholes")
            print(gholes)
            print("tholes")
            print(tholes)
            visualizer.attach_image("dataFiles/images/default_photo.png")
            path_planner.master_workflow(main_holes=gholes, transmission_holes=tholes, output_gcode="dataFiles/gcode/cnnWorkflow.gcode")
            path_planner.load_points(visualizer)
            path_planner.load_gcode(trail_runner)
            trail_runner.lineNum = 0
            length = len(trail_runner.arrTrail)
            with cnn_lock:
                cnn_state["total"] = length
                cnn_state["current"] = 0
                cnn_state["current_command"] = ""
            logger.info(f"Executing {length} commands from CNN workflow...")

            while trail_runner.lineNum < length:
                if halt_event.is_set():
                    logger.info("CNN workflow halted by user")
                    visualizer.wait_for_pending_saves()
                    with cnn_lock:
                        cnn_state["status"] = "halted"
                        cnn_state["running"] = False
                    return

                current_line = trail_runner.lineNum
                with cnn_lock:
                    cnn_state["current"] = current_line
                    if 0 <= current_line < length:
                        cnn_state["current_command"] = str(trail_runner.arrTrail[current_line])

                result = trail_runner.nextCommand()

                if halt_event.is_set():
                    logger.info("CNN workflow halted by user")
                    visualizer.wait_for_pending_saves()
                    with cnn_lock:
                        cnn_state["status"] = "halted"
                        cnn_state["running"] = False
                    return

                if isinstance(result, (int, float)):
                    logger.info(f"TDR reading taken at command {trail_runner.lineNum}, result: {result}")
                    continue

                if not command_success(result):
                    if isinstance(result, PrinterReturn):
                        if result.logoutput == "No more commands to execute":
                            break
                    error_msg = f"Error executing command line number: {trail_runner.lineNum}"
                    logger.error(error_msg)
                    visualizer.wait_for_pending_saves()
                    with cnn_lock:
                        cnn_state["status"] = "error"
                        cnn_state["error"] = error_msg
                        cnn_state["running"] = False
                    return

            visualizer.wait_for_pending_saves()
            logger.info("CNN workflow completed successfully")
            with cnn_lock:
                cnn_state["status"] = "complete"
                cnn_state["running"] = False
                cnn_state["current"] = cnn_state["total"]
                cnn_state["current_command"] = ""
        except Exception as e:
            logger.error(f"CNN workflow error: {str(e)}")
            with cnn_lock:
                cnn_state["status"] = "error"
                cnn_state["error"] = str(e)
                cnn_state["running"] = False
    
    background_tasks.add_task(run_cnn_workflow)
    return {"status": "started"}

@app.get("/cnn/status")
async def cnn_status():
    """Get current CNN workflow status."""
    with cnn_lock:
        return {
            "running": cnn_state["running"],
            "status": cnn_state["status"],
            "error": cnn_state["error"],
            "current": cnn_state["current"],
            "total": cnn_state["total"],
            "current_command": cnn_state["current_command"],
        }

# --- Stream Camera (optional, works if you have one) ---
def camera_gen():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        _, jpeg = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')

@app.get("/camera/stream")
def stream_camera():
    return StreamingResponse(camera_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

# --- Upload Gerber File (placeholder) ---
@app.post("/gerber/upload")
async def upload_gerber(file: UploadFile = File(...)):
    contents = await file.read()
    
    # Save the uploaded file
    gerber_dir = Path("dataFiles/gerbers")
    gerber_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = gerber_dir / file.filename
    with open(file_path, "wb") as f:
        f.write(contents)
    
    # Update workflow state
    with workflow_lock:
        workflow_state["uploaded_file"] = str(file_path)
        workflow_state["status"] = "idle"
    
    logger.info(f"Gerber file uploaded: {file.filename}")
    return {"filename": file.filename, "bytes": len(contents), "path": str(file_path)}

@app.get("/gerber/list")
async def list_gerber_files():
    """List all gerber files in the dataFiles/gerbers directory"""
    gerber_dir = Path("dataFiles/gerbers")
    gerber_dir.mkdir(parents=True, exist_ok=True)
    
    files = []
    for file_path in gerber_dir.glob("*.zip"):
        stat = file_path.stat()
        files.append({
            "filename": file_path.name,
            "path": str(file_path),
            "size": stat.st_size,
            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat()
        })
    
    # Sort by modified time, newest first
    files.sort(key=lambda x: x["modified"], reverse=True)
    return {"files": files}

@app.post("/gerber/select")
async def select_gerber_file(request: FileSelectRequest):
    """Select an existing gerber file from the directory"""
    gerber_dir = Path("dataFiles/gerbers")
    file_path = gerber_dir / request.filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {request.filename}")
    
    if not file_path.suffix == ".zip":
        raise HTTPException(status_code=400, detail="Only ZIP files are supported")
    
    # Update workflow state
    with workflow_lock:
        workflow_state["uploaded_file"] = str(file_path)
        workflow_state["status"] = "idle"
    
    logger.info(f"Selected gerber file: {request.filename}")
    return {"filename": request.filename, "path": str(file_path)}

# --- Simple Move Command Stub ---
@app.post("/move")
async def move(x: float | None = None, y: float | None = None, z: float | None = None):
    """
    Move to X,Y,Z by invoking scripts/moveXYZ.py which uses Moonraker HTTP API.
    """

    if x is None and y is None and z is None:
        raise HTTPException(status_code=400, detail="Provide at least one axis value")
    
    if hasattr(printer, "move"):
        result = printer.move(x=x, y=y, z=z)
    else:
        axis_parts = []
        if x is not None:
            axis_parts.append(f"X{x}")
        if y is not None:
            axis_parts.append(f"Y{y}")
        if z is not None:
            axis_parts.append(f"Z{z}")
        result = printer.send_gcode_to_moonraker("G1 " + " ".join(axis_parts))

    message = command_log(result, "Move command succeeded", "Move command failed")
    if command_success(result):
        logger.info(message)
        return {"status": "ok", "message": message}

    logger.error(message)
    raise HTTPException(status_code=500, detail=message)


# HOME G28
@app.post("/run-home")
async def run_home(background_tasks: BackgroundTasks):
    # Prevent concurrent homing
    with homing_lock:
        if homing_status["running"]:
            raise HTTPException(status_code=409, detail="Homing already in progress")
        homing_status["running"] = True
        homing_status["error"] = None
        homing_status["last_result"] = None

    def home_printer():
        try:
            result = printer.force_home() if hasattr(printer, "force_home") else printer.send_gcode_to_moonraker("G28")
            if not command_success(result):
                raise RuntimeError(command_log(result, "Homing succeeded", "Homing failed"))

            parsed = command_log(result, "Homing succeeded", "Homing failed")
            logger.info(parsed)
            with homing_lock:
                homing_status["last_result"] = parsed
        except Exception as e:
            logger.error(f"Homing failed: {e}")
            with homing_lock:
                homing_status["error"] = str(e)
        finally:
            with homing_lock:
                homing_status["running"] = False

    background_tasks.add_task(home_printer)
    return {"status": "Homing started (BG)"}

# New endpoint: check homing status
@app.get("/home-status")
async def home_status():
    with homing_lock:
        return {
            "running": homing_status["running"],
            "last_result": homing_status["last_result"],
            "error": homing_status["error"]
        }

# Update endpoints to use info_history/info_queue (so UI receives only INFO logs)
@app.get("/logs/recent")
async def logs_recent():
    # Return recent INFO logs (latest first)
    return list(reversed(list(info_history)))

@app.get("/logs/all")
async def logs_all():
    """Get all logs from today's log file"""
    logs = load_logs_from_file()
    return {"logs": logs, "count": len(logs)}

@app.get("/logs/files")
async def logs_files():
    """List all available log files"""
    log_files = []
    try:
        for log_path in sorted(LOG_DIR.glob("workflow_*.log"), reverse=True):
            stat = log_path.stat()
            log_files.append({
                "filename": log_path.name,
                "path": str(log_path),
                "size": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat()
            })
    except Exception as e:
        logger.error(f"Error listing log files: {e}")
    
    return {"files": log_files}

@app.get("/logs/download/{filename}")
async def logs_download(filename: str):
    """Download a specific log file"""
    from fastapi.responses import FileResponse
    
    log_path = LOG_DIR / filename
    
    if not log_path.exists():
        raise HTTPException(status_code=404, detail=f"Log file not found: {filename}")
    
    # Validate filename to prevent directory traversal
    if not log_path.parent.samefile(LOG_DIR):
        raise HTTPException(status_code=400, detail="Invalid filename")
    
    return FileResponse(
        path=log_path,
        filename=filename,
        media_type='text/plain',
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )

@app.get("/logs/view/{filename}")
async def logs_view(filename: str):
    """View a specific log file's contents"""
    log_path = LOG_DIR / filename
    
    if not log_path.exists():
        raise HTTPException(status_code=404, detail=f"Log file not found: {filename}")
    
    # Validate filename
    if not log_path.parent.samefile(LOG_DIR):
        raise HTTPException(status_code=400, detail="Invalid filename")
    
    logs = load_logs_from_file(log_path)
    return {"logs": logs, "filename": filename, "count": len(logs)}

@app.get("/logs/stream")
async def logs_stream(skip_history: bool = False):
    async def event_generator():
        if not skip_history:
            # send existing history first (oldest-first)
            for e in list(info_history):
                yield f"data: {json.dumps(e)}\n\n"
        # stream new INFO entries as they arrive
        while True:
            entry = await info_queue.get()
            yield f"data: {json.dumps(entry)}\n\n"
    return StreamingResponse(event_generator(), media_type="text/event-stream")

class JobLogRequest(BaseModel):
    message: str
    level: str = "INFO"

@app.post("/logs/job")
async def log_job_message(request: JobLogRequest):
    """Receive job log messages from the frontend and add them to the main log file"""
    try:
        # Map frontend log types to standard log levels
        level_map = {
            "INFO": logging.INFO,
            "SUCCESS": logging.INFO,
            "WARNING": logging.WARNING,
            "ERROR": logging.ERROR
        }
        
        log_level = level_map.get(request.level.upper(), logging.INFO)
        
        # Create a log entry
        entry = {
            "level": request.level.upper() if request.level.upper() in ["WARNING", "ERROR", "INFO"] else "INFO",
            "msg": f"[Job Log] {request.message}",
            "time": datetime.utcnow().isoformat() + "Z"
        }
        
        # Add to in-memory history
        info_history.append(entry)
        
        # Write to persistent log file
        append_to_log_file(entry)
        
        # Also notify any streaming clients
        try:
            loop = asyncio.get_event_loop()
            loop.call_soon_threadsafe(info_queue.put_nowait, entry)
        except RuntimeError:
            pass
        
        return {"status": "logged"}
    except Exception as e:
        logger.error(f"Failed to log job message: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Optionally expose SSE-only stream if you need it elsewhere (doesn't affect INFO panel)
@app.get("/sse/stream")
async def sse_stream():
    async def event_generator():
        for e in list(sse_history):
            yield f"data: {json.dumps(e)}\n\n"
        while True:
            entry = await sse_queue.get()
            yield f"data: {json.dumps(entry)}\n\n"
    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.post("/halt")
async def halt():
    halt_event.set()

    cnn_running = False
    with cnn_lock:
        cnn_running = cnn_state["running"]
        if cnn_running:
            cnn_state["status"] = "stopping"

    if cnn_running:
        def send_quick_stop():
            try:
                printer.send_gcode_to_moonraker("M410")
            except Exception:
                pass

        threading.Thread(target=send_quick_stop, daemon=True).start()
        return {"status": "stopping"}

    return {"status": "halt signal sent"}
# --- Workflow Management Endpoints ---

@app.post("/workflow/start")
async def workflow_start(background_tasks: BackgroundTasks):
    """Start the gerber workflow"""
    with workflow_lock:
        if workflow_state["running"]:
            raise HTTPException(status_code=409, detail="Workflow already running")
        
        if not workflow_state["uploaded_file"]:
            raise HTTPException(status_code=400, detail="No file uploaded")
        
        workflow_state["running"] = True
        workflow_state["paused"] = False
        workflow_state["status"] = "running"
        workflow_state["current"] = 0
        workflow_state["total"] = 0
        workflow_state["error"] = None
        workflow_state["current_command"] = ""
    
    def run_workflow():
        try:
            halt_event.clear()
            clear_tdr_run_subfolders()
            file_path = workflow_state["uploaded_file"]
            
            logger.info(f"Starting workflow with file: {file_path}")
            
            # Parse gerber file
            num_of_rotato = 0
            with workflow_lock:
                workflow_state["current_command"] = "Parsing gerber file..."
            logger.info("Parsing gerber file...")
            if not gerber_parser.master_workflow(file_path, num_of_rotato, "dataFiles/coords/outputcoords.csv"):
                logger.error("Gerber parsing failed, aborting workflow")
                with workflow_lock:
                    workflow_state["status"] = "error"
                    workflow_state["error"] = "Gerber parsing failed"
                    workflow_state["running"] = False
                return
            
            if not camera.takePhoto("dataFiles/images/default_photo.png"):
                logger.error("Camera capture failed")
                with workflow_lock:
                    workflow_state["status"] = "error"
                    workflow_state["error"] = "Camera capture failed"
                    workflow_state["running"] = False
                return
            
            # Generate path plan
            with workflow_lock:
                workflow_state["current_command"] = "Generating path plan..."
            logger.info("Generating path plan...")
            path_planner.master_workflow(
                main_holes="dataFiles/coords/outputcoords.csv",
                output_gcode="dataFiles/gcode/gerberWorkflow.gcode"
            )
            
            # Set up trail runner
            path_planner.load_gcode(trail_runner)
            path_planner.load_points(visualizer)
            visualizer.attach_image("dataFiles/images/default_photo.png")
            trail_runner.lineNum = 0  # Reset line number
            total_commands = len(trail_runner.arrTrail)
            
            with workflow_lock:
                workflow_state["total"] = total_commands
            
            logger.info(f"Executing {total_commands} commands...")
            
            # Execute commands
            while trail_runner.lineNum < total_commands:
                # Check for halt
                if halt_event.is_set():
                    logger.info("Workflow halted by user")
                    with workflow_lock:
                        workflow_state["status"] = "error"
                        workflow_state["error"] = "Halted by user"
                        workflow_state["running"] = False
                    break
                
                # Check for pause
                while workflow_state["paused"]:
                    if halt_event.is_set():
                        break
                    threading.Event().wait(0.1)
                
                # Execute next command
                current_line = trail_runner.lineNum
                with workflow_lock:
                    workflow_state["current"] = current_line
                    if current_line < len(trail_runner.arrTrail):
                        workflow_state["current_command"] = trail_runner.arrTrail[current_line]
                
                result = trail_runner.nextCommand()
                if isinstance(result, (int, float)):
                    logger.info(f"TDR reading taken at command {current_line}, result: {result}")
                    continue

                if not command_success(result):
                    error_msg = f"Error executing command: {trail_runner.arrTrail[current_line]}"
                    logger.error(error_msg)
                    with workflow_lock:
                        workflow_state["status"] = "error"
                        workflow_state["error"] = error_msg
                        workflow_state["running"] = False
                    break


            visualizer.wait_for_pending_saves()
            # Check if completed successfully
            if trail_runner.lineNum >= total_commands and not halt_event.is_set():
                logger.info("Workflow completed successfully")
                with workflow_lock:
                    workflow_state["status"] = "complete"
                    workflow_state["current"] = total_commands
                    workflow_state["running"] = False
                    
        except Exception as e:
            logger.error(f"Workflow error: {str(e)}")
            with workflow_lock:
                workflow_state["status"] = "error"
                workflow_state["error"] = str(e)
                workflow_state["running"] = False
    
    background_tasks.add_task(run_workflow)
    return {"status": "started"}

@app.post("/workflow/pause")
async def workflow_pause():
    """Pause the running workflow"""
    with workflow_lock:
        if not workflow_state["running"]:
            raise HTTPException(status_code=400, detail="No workflow running")
        workflow_state["paused"] = True
        workflow_state["status"] = "paused"

    logger.info("Workflow paused")
    return {"status": "paused"}

@app.post("/workflow/resume")
async def workflow_resume():
    """Resume the paused workflow"""
    with workflow_lock:
        if not workflow_state["running"]:
            raise HTTPException(status_code=400, detail="No workflow running")
        workflow_state["paused"] = False
        workflow_state["status"] = "running"
    
    logger.info("Workflow resumed")
    return {"status": "resumed"}

@app.post("/workflow/cancel")
async def workflow_cancel():
    """Cancel the running workflow"""
    halt_event.set()
    
    with workflow_lock:
        workflow_state["running"] = False
        workflow_state["paused"] = False
        workflow_state["status"] = "idle"
        workflow_state["error"] = "Cancelled by user"
    
    logger.info("Workflow cancelled")
    return {"status": "cancelled"}

@app.get("/workflow/status")
async def workflow_status():
    """Get current workflow status"""
    with workflow_lock:
        return {
            "running": workflow_state["running"],
            "paused": workflow_state["paused"],
            "status": workflow_state["status"],
            "current": workflow_state["current"],
            "total": workflow_state["total"],
            "current_command": workflow_state["current_command"],
            "error": workflow_state["error"]
        }

@app.post("/camera/position")
async def camera_position():
    result = camera.photoPosition()
    if command_success(result):
        logger.info(command_log(result, "Camera moved to photo position", "Failed to move camera"))
        return {"status": "ok"}

    logger.error(command_log(result, "Camera moved to photo position", "Failed to move camera"))
    raise HTTPException(status_code=500, detail=command_log(result, "Camera moved to photo position", "Failed to move camera"))