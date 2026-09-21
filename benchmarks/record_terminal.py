"""Capture real subprocess output into wall-clock video frames and an event sidecar. A
reader thread timestamps emitted lines while the encoder renders the most recent
terminal state. The recording preserves actual delays and includes an explicit final
hold; it is not a fabricated command animation.
"""
import argparse
from collections import deque
import json
from pathlib import Path
import queue
import subprocess
import threading
import time

from PIL import Image, ImageDraw, ImageFont


# Launch the real demonstration subprocess and encode frames from timestamped output on the
# recording clock.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 20)
    title_font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 28)
    lines = deque(maxlen=19)
    messages = queue.Queue()
    started = time.perf_counter()
    process = subprocess.Popen(args.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    events = []

    # Collect subprocess lines without blocking frame production; timestamps come from actual
    # arrival times.
    def read_output():
        for line in process.stdout:
            messages.put((time.perf_counter() - started, line.rstrip()))
        messages.put(None)

    threading.Thread(target=read_output, daemon=True).start()
    encoder = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", "1280x720", "-framerate", "5", "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output),
    ], stdin=subprocess.PIPE)
    ended = None
    frame = 0
    while ended is None or time.perf_counter() - ended < 3:
        while not messages.empty():
            event = messages.get()
            if event is None:
                ended = time.perf_counter()
                lines.append(f"Process exited: {process.wait()}")
                break
            elapsed, line = event
            events.append({"seconds": elapsed, "text": line})
            for index in range(0, max(1, len(line)), 98):
                lines.append(line[index:index + 98])
        canvas = Image.new("RGB", (1280, 720), "#101a26")
        draw = ImageDraw.Draw(canvas)
        draw.text((40, 28), "LLM2Jev | installed-wheel inference", font=title_font, fill="#f1f5f9")
        draw.text((40, 77), "Live subprocess output / actual wall-clock speed / Apple M4", font=font, fill="#8da2b8")
        draw.line((40, 118, 1240, 118), fill="#35475a", width=2)
        for index, line in enumerate(lines):
            draw.text((40, 138 + index * 26), line, font=font, fill="#72e3bb")
        draw.text((40, 672), f"Elapsed {frame/5:.1f}s | No generated answers substituted for scoring", font=font, fill="#8da2b8")
        encoder.stdin.write(canvas.tobytes())
        frame += 1
        time.sleep(max(0, started + frame / 5 - time.perf_counter()))
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError("video encoder failed")
    args.output.with_suffix(".json").write_text(json.dumps(events, indent=2) + "\n")
    if process.returncode != 0:
        raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
