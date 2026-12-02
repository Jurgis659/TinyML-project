"""Record a captioned offline walkthrough from the deployed-in-file demo and its embedded measurements."""

import argparse
import io
import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
WIDTH, BROWSER_HEIGHT, HEIGHT = 1280, 630, 720


def font(size, bold=False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    for directory in (Path("/System/Library/Fonts/Supplemental"), Path("/Library/Fonts")):
        path = directory / name
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def wrap_caption(text, face):
    lines = [""]
    for word in text.split():
        candidate = (lines[-1] + " " + word).strip()
        if face.getlength(candidate) > WIDTH - 68 and lines[-1]:
            lines.append(word)
        else:
            lines[-1] = candidate
    assert len(lines) <= 2, f"Caption too long for 1280×720: {text}"
    return lines


def frame(page, label, caption, output):
    browser_image = Image.open(io.BytesIO(page.screenshot(animations="disabled"))).convert("RGB")
    assert browser_image.size == (WIDTH, BROWSER_HEIGHT)
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#123638")
    canvas.paste(browser_image, (0, 0))
    d = ImageDraw.Draw(canvas)
    d.text((32, BROWSER_HEIGHT + 5), label, font=font(16, True), fill="#b5dfbe")
    face = font(21)
    for j, line in enumerate(wrap_caption(caption, face)):
        d.text((32, BROWSER_HEIGHT + 28 + 24 * j), line, font=face, fill="white")
    canvas.save(output)


def duration_and_audio(caption, work, index, voice, ffmpeg):
    if not voice:
        return max(4.0, len(caption.split()) / 2.9), []
    tts = shutil.which("say")
    if not tts:
        raise SystemExit(
            "Optional narration requires macOS say. Omit --voice to make a captioned silent film."
        )
    aiff, wav = work / f"{index:02}.aiff", work / f"{index:02}.wav"
    subprocess.run([tts, "-v", voice, "-r", "176", "-o", str(aiff), caption], check=True)
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(aiff),
            "-ar",
            "48000",
            "-ac",
            "1",
            str(wav),
        ],
        check=True,
    )
    with wave.open(str(wav)) as audio:
        seconds = audio.getnframes() / audio.getframerate()
    return max(4.0, seconds + 0.65), [
        "-i",
        str(wav),
        "-af",
        "adelay=150:all=1,apad",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
    ]


def make_video(html, output, chrome, voice):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with (
        tempfile.TemporaryDirectory(prefix="tinyml-walkthrough-") as temp,
        sync_playwright() as pw,
    ):
        work = Path(temp)
        browser = pw.chromium.launch(executable_path=chrome, headless=True)
        context = browser.new_context(
            viewport={"width": WIDTH, "height": BROWSER_HEIGHT}, device_scale_factor=1
        )
        # Only the local HTML and its inline data URIs are accessible throughout the recording.
        context.set_offline(True)
        page = context.new_page()
        page.goto(html.resolve().as_uri())
        payload = json.loads(page.locator("#evidence").text_content())
        frames = []

        def panel(name, section=True):
            page.get_by_role("tab", name=name, exact=True).click()
            page.evaluate('document.documentElement.style.zoom = "0.85"')
            if section:
                page.locator("#tabs").evaluate("(n) => n.scrollIntoView({block:'start'})")
            else:
                page.evaluate("window.scrollTo(0,0)")

        def select(label, value):
            page.get_by_role("combobox", name=label, exact=True).select_option(str(value))

        def capture(label, caption):
            path = work / f"{len(frames):02}.png"
            frame(page, label, caption, path)
            frames.append((path, caption))

        panel("Run the prototype", False)
        capture(
            "VC-Attention training study",
            "We built a backward pass for value-smoothed attention and evaluated its gradients, execution time and training quality.",
        )
        panel("Run the prototype")
        page.get_by_role("button", name="Compute forward and backward").click()
        assert (
            "All 32,832 gradient entries match" in page.locator("[aria-live=polite]").inner_text()
        )
        capture(
            "Reproducible forward and backward",
            "This button computes the forward and backward passes locally. The browser checks all 64 output channels and all 32,832 input gradients against the Python reference.",
        )
        panel("Component study")
        select("Input", "captured")
        select("V-Smooth", "Disabled")
        select("ExpCast", "Enabled")
        capture(
            "Component ablation",
            "On real activations from block 30 of Qwen-Image, switching off value smoothing isolates the effect of casting softmax probabilities.",
        )
        select("V-Smooth", "Enabled")
        capture(
            "Both components enabled",
            "We now restore value smoothing. Each attention tile contributes its exact softmax mass times its mean, alongside the low-precision residual product.",
        )
        panel("Gradient checks")
        select("Method", "VC prototype")
        select("Input", "captured")
        capture(
            "Surrogate and dense references",
            "The gradient table measures two different errors. Agreement with the surrogate tests implementation correctness. Dense attention reveals approximation error.",
        )
        if payload["timings"]:
            panel("Latency")
            select("Sequence length", max(r["seq"] for r in payload["timings"]))
            select("Timed phase", "combined")
            capture(
                "Synchronized B200 execution",
                "The combined time includes forward, backward and preprocessing. Lower bars indicate faster calls. The table also shows peak allocated memory.",
            )
        if payload["toys"]:
            panel("Function fits")
            function = next(r["task"] for r in payload["toys"] if "cos" in r["task"])
            select("Target function", function)
            select("Model curve", "VC prototype")
            page.wait_for_function("document.querySelector('canvas').width !== 300")
            capture(
                "Fresh-point regression",
                "Each step drew fresh inputs. Select a method to overlay its held-out prediction on the target function and compare its fit with the other methods.",
            )
        panel("Image fine-tuning")
        if payload["samples"]:
            steps = [s["step"] for s in next(iter(payload["samples"].values()))]
            select("Optimizer checkpoint", min(steps))
            page.locator(".samples img").evaluate_all("(ims)=>Promise.all(ims.map(i=>i.decode()))")
            capture(
                "Single-prompt Qwen-Image · initialization",
                "The four runs share a target portrait, prompt, adapter initialization, training noise and sampling seed. These are the initialization samples.",
            )
            select("Optimizer checkpoint", max(steps))
            page.locator(".samples img").evaluate_all("(ims)=>Promise.all(ims.map(i=>i.decode()))")
            capture(
                f"Single-prompt Qwen-Image · step {max(steps):,}",
                f"At step {max(steps):,}, compare each generated portrait with the target. The labels show full-resolution pixel PSNR for this one prompt.",
            )
        else:
            capture(
                "Single-prompt Qwen-Image · target",
                "The training target is an official Navy portrait of Grace Hopper. This working demo will show checkpoint samples once all four matched runs are verified.",
            )
        panel("GPU scaling")
        host = max(payload["scaling"], key=lambda h: len(payload["scaling"][h]))
        select("Allocation", host)
        capture(
            "Fixed-work scaling",
            "Each optimizer step processes the same total batch. Speedup is calculated against the one-rank measurement on the same physical machine.",
        )
        browser.close()

        clips = []
        for i, (still, caption) in enumerate(frames):
            seconds, audio = duration_and_audio(caption, work, i, voice, ffmpeg)
            clip = work / f"{i:02}.mp4"
            subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-loop",
                    "1",
                    "-framerate",
                    "12",
                    "-i",
                    str(still),
                    *audio,
                    "-t",
                    f"{seconds:.3f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-tune",
                    "stillimage",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    str(clip),
                ],
                check=True,
            )
            clips.append(clip)
        listing = work / "sequence.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in clips))
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(output.resolve()),
            ],
            check=True,
        )
        print(f"Wrote {len(frames)} live-demo scenes to {output}.")


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--html", type=Path, default=HERE / "index.html")
    arg.add_argument("--output", type=Path, default=HERE / "walkthrough.mp4")
    arg.add_argument(
        "--chrome", default=None, help="Chromium executable; defaults to the Playwright install"
    )
    arg.add_argument("--voice", help="macOS voice for optional offline narration, e.g. Samantha")
    opt = arg.parse_args()
    make_video(opt.html, opt.output, opt.chrome, opt.voice)
