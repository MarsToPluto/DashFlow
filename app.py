import os
import sys
import subprocess
import json
import shutil
import logging
import argparse
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Optional, Dict, Tuple, Any

# Third-party imports (pip install tqdm)
from tqdm import tqdm

# ==== CONSTANTS & DEFAULTS ====
DEFAULT_TIMEOUT = 600  # Seconds before killing a stuck ffmpeg process
REQUIRED_BINARIES = ["ffmpeg", "ffprobe"]

# ==== LOGGING SETUP ====
def setup_logging(log_file: Path, verbose: bool):
    """Configures console and file logging."""
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)

    # File Handler (Detailed)
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s - %(processName)s - %(levelname)s - %(message)s'))
    logger.addHandler(fh)

    # Console Handler (Cleaner)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
    logger.addHandler(ch)

    return logger

logger = logging.getLogger(__name__)

# ==== HELPER FUNCTIONS ====

def check_dependencies():
    """Ensures FFmpeg tools are installed and accessible."""
    for binary in REQUIRED_BINARIES:
        if not shutil.which(binary):
            logger.critical(f"Required binary '{binary}' not found in PATH.")
            sys.exit(1)

def run_command(cmd: list, timeout: int = DEFAULT_TIMEOUT) -> Tuple[bool, str]:
    """
    Executes a subprocess command safely with timeout handling.
    """
    try:
        # Converting all cmd parts to string prevents path-like object errors
        cmd_str = [str(c) for c in cmd]
        logger.debug(f"Executing: {' '.join(cmd_str)}")
        
        result = subprocess.run(
            cmd_str,
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout
        )
        return True, result.stdout
    except subprocess.TimeoutExpired:
        logger.error(f"Command timed out after {timeout}s: {' '.join(cmd_str[:3])}...")
        return False, "Process timed out"
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg Error: {e.stderr}")
        return False, e.stderr
    except Exception as e:
        logger.error(f"Unexpected execution error: {str(e)}")
        return False, str(e)

def extract_metadata(file_path: Path) -> Optional[Dict[str, Any]]:
    """Extracts video metadata using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(file_path)
    ]
    success, output = run_command(cmd, timeout=30)
    if not success:
        return None
    try:
        return json.loads(output)
    except json.JSONDecodeError:
        logger.error(f"Failed to parse JSON metadata for {file_path}")
        return None

# ==== CORE WORKER ====

def process_single_file(file_path: Path, output_folder: Path, seg_duration: int) -> Dict[str, Any]:
    """
    Worker function to process a single video file. 
    Handles directory creation, encoding, and cleanup on failure.
    """
    file_name = file_path.stem
    # Create specific folder for this media
    video_out_dir = output_folder / file_name
    
    result_info = {
        "file": file_path.name,
        "status": "failed",
        "error": None,
        "duration": 0
    }
    
    start_time = time.time()

    try:
        # 1. Validation
        if not file_path.exists():
            raise FileNotFoundError(f"Input file not found: {file_path}")

        meta = extract_metadata(file_path)
        if not meta:
            raise ValueError("Could not extract metadata (corrupt file?)")

        # Create directory
        video_out_dir.mkdir(parents=True, exist_ok=True)

        # 2. DASH Video Processing
        # Note: Using -y to overwrite if exists
        video_cmd = [
            "ffmpeg", "-y", "-i", str(file_path), "-an",
            "-c:v", "libx264", "-b:v", "1500k",
            "-profile:v", "main", "-keyint_min", "48", "-g", "48", "-sc_threshold", "0",
            "-use_timeline", "1", "-use_template", "1",
            "-seg_duration", str(seg_duration),
            "-init_seg_name", "init_video_$RepresentationID$.m4s",
            "-media_seg_name", "video_$RepresentationID$_$Number$.m4s",
            str(video_out_dir / "video.mpd")
        ]
        
        success_v, msg_v = run_command(video_cmd)
        if not success_v:
            raise RuntimeError(f"Video encoding failed: {msg_v}")

        # 3. DASH Audio Processing
        audio_cmd = [
            "ffmpeg", "-y", "-i", str(file_path), "-vn",
            "-c:a", "aac", "-b:a", "128k",
            "-use_timeline", "1", "-use_template", "1",
            "-seg_duration", str(seg_duration),
            "-init_seg_name", "init_audio_$RepresentationID$.m4s",
            "-media_seg_name", "audio_$RepresentationID$_$Number$.m4s",
            str(video_out_dir / "audio.mpd")
        ]

        success_a, msg_a = run_command(audio_cmd)
        if not success_a:
            raise RuntimeError(f"Audio encoding failed: {msg_a}")

        result_info["status"] = "success"
        
    except Exception as e:
        result_info["error"] = str(e)
        logger.error(f"Failed processing {file_name}: {e}")
        
        # CLEANUP: If encoding failed, remove the partial folder to avoid junk
        if video_out_dir.exists() and any(video_out_dir.iterdir()):
            logger.warning(f"Cleaning up partial artifacts for {file_name}")
            shutil.rmtree(video_out_dir)
            
    finally:
        result_info["duration"] = round(time.time() - start_time, 2)
        return result_info

# ==== ORCHESTRATOR ====

def main():
    parser = argparse.ArgumentParser(description="Batch process videos to DASH (Video/Audio separated).")
    parser.add_argument("--input", "-i", type=Path, default="./samples", help="Input directory")
    parser.add_argument("--output", "-o", type=Path, default="./media", help="Output directory")
    parser.add_argument("--duration", "-d", type=int, default=4, help="Segment duration in seconds")
    parser.add_argument("--workers", "-w", type=int, default=os.cpu_count(), help="Number of concurrent processes")
    parser.add_argument("--simulate", action="store_true", help="Process only the first file for testing")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    
    args = parser.parse_args()

    # 1. Setup Environment
    args.output.mkdir(parents=True, exist_ok=True)
    log_file = args.output / "processing_log.txt"
    setup_logging(log_file, args.verbose)
    check_dependencies()

    logger.info("Starting Batch Processing")
    logger.info(f"Input: {args.input} | Output: {args.output}")
    logger.info(f"Workers: {args.workers}")

    # 2. Gather Files
    valid_extensions = {".mp4", ".mkv", ".mov", ".avi"}
    files = [
        f for f in args.input.iterdir() 
        if f.is_file() and f.suffix.lower() in valid_extensions
    ]

    if not files:
        logger.warning("No video files found in input directory.")
        return

    if args.simulate:
        logger.info("Simulation mode: Only processing the first file.")
        files = files[:1]

    # 3. Process Pool
    results = []
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        # Submit all jobs
        future_to_file = {
            executor.submit(process_single_file, f, args.output, args.duration): f 
            for f in files
        }

        # Progress bar wrapper
        with tqdm(total=len(files), desc="Transcoding") as pbar:
            for future in as_completed(future_to_file):
                res = future.result()
                results.append(res)
                
                # Update progress bar
                pbar.update(1)
                if res["status"] == "failed":
                    pbar.write(f"❌ Failed: {res['file']} - {res['error']}")
                else:
                    if args.verbose:
                        pbar.write(f"✅ Done: {res['file']} ({res['duration']}s)")

    # 4. Final Summary Report (JSON)
    summary_path = args.output / "job_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    success_count = sum(1 for r in results if r["status"] == "success")
    logger.info(f"Completed. Success: {success_count}/{len(files)}. Summary saved to {summary_path}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProcessing interrupted by user. Exiting...")
        sys.exit(130)
    except Exception as e:
        print(f"Critical Error: {e}")
        sys.exit(1)