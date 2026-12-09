"""Package real demo runs as a short MP4 walkthrough and companion outputs."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


SIZE = (1280, 720)
FPS = 12


def frame(title, subtitle, source):
    page = Image.new("RGB", SIZE, "#f6f7fa")
    draw = ImageDraw.Draw(page)
    draw.text((45, 32), title, fill="#142133",
              font=ImageFont.load_default(size=37))
    draw.text((48, 85), subtitle, fill="#324459",
              font=ImageFont.load_default(size=23))
    panel = ImageOps.contain(source.convert("RGB"), (1190, 560))
    page.paste(panel, ((SIZE[0] - panel.width) // 2, 133 + (550 - panel.height) // 2))
    return cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2BGR)


def record(scene_dirs, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    video = output.with_suffix(".mp4")
    if output.exists() or video.exists():
        raise FileExistsError("Choose a fresh recording path.")
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create an MP4 recording.")

    contents = {}
    try:
        for index, directory in enumerate(scene_dirs, start=1):
            records = list(directory.glob("*_fixed448.json"))
            if len(records) != 1:
                raise ValueError(f"Expected one run JSON in {directory}, found {len(records)}")
            details = records[0]
            run = json.loads(details.read_text(encoding="utf-8"))
            source = details.parent / run["input"]
            figure = details.parent / run["heatmap"]
            with Image.open(source) as image, Image.open(figure) as result:
                preview = frame(f"Input {index} · {run['category']}",
                                f"VisA sample {source.name} · fixed 448 inference", image)
                decision = frame(
                    f"Result {index} · {run['decision']}",
                    f"Score {run['image_score']:.6f} · normal-reference threshold {run['threshold']:.6f}",
                    result,
                )
                for scene, seconds in ((preview, 3), (decision, 7)):
                    for _ in range(seconds * FPS):
                        writer.write(scene)
                preview_bytes = BytesIO()
                image.convert("RGB").save(preview_bytes, format="JPEG", quality=90)
                contents[f"examples/{index}/input.jpg"] = preview_bytes.getvalue()
                contents[f"examples/{index}/heatmap.png"] = figure.read_bytes()
            run["input"] = "input.jpg"
            run["heatmap"] = "heatmap.png"
            run["support_images"] = [Path(name).name for name in run["support_images"]]
            contents[f"examples/{index}/result.json"] = json.dumps(run, indent=2) + "\n"
    finally:
        writer.release()

    with ZipFile(output, "x", ZIP_DEFLATED) as archive:
        archive.write(video, "anomaly_demo.mp4")
        archive.writestr("README.txt", "Fixed-448 AnomalyDINO walkthrough using saved inference outputs.\n"
                         "Example product images: VisA, Zou et al. (ECCV 2022), CC BY 4.0.\n"
                         "https://github.com/amazon-science/spot-diff\n"
                         "Each example includes the input, heatmap and recorded scores.\n")
        for name, data in contents.items():
            archive.writestr(name, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    record(args.runs, args.output)
