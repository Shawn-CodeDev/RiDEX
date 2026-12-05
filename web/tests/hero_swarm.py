"""Regression checks for the short cursor-swarm introduction on the homepage."""
from base64 import b64decode
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
import io
import json
import os
from pathlib import Path
import socket
import threading

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright


HERE = Path(__file__).resolve()
ROOT = Path(os.environ.get("RIDEX_SITE_ROOT", HERE.parents[2])).resolve()
OUTPUT = Path(os.environ.get("RIDEX_QA_OUTPUT", HERE.parents[3] / "qa" / "hero_swarm")).resolve()
BASE_URL = "http://127.0.0.1"
INTRO_TIMEOUT_MS = 7000


def assert_frames_are_live(first, second):
    initial = Image.open(io.BytesIO(first)).convert("RGB")
    later = Image.open(io.BytesIO(second)).convert("RGB")
    assert any(low != high for low, high in initial.getextrema()), "Swarm canvas screenshot is blank"
    assert ImageChops.difference(initial, later).getbbox(), "Swarm canvas did not change between frames"


def assert_no_overflow(page, width):
    assert not page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 1"), (
        f"Horizontal overflow at {width}px"
    )


def assert_hero_content_visible(page):
    for selector in (".paper-title", ".authors", ".affiliation-logos", ".hero-bottom"):
        assert page.locator(selector).is_visible(), f"Hero content is hidden: {selector}"
    assert page.get_by_role("link", name="Read paper").is_visible()


def check_intro(browser, width, height, mobile):
    context = browser.new_context(
        viewport={"width": width, "height": height},
        device_scale_factor=1,
        is_mobile=mobile,
        has_touch=mobile,
        reduced_motion="no-preference",
    )
    context.route("https://arxiv.org/abs/2611.22052", lambda route: route.fulfill(body="Paper"))
    context.route("https://api.github.com/**", lambda route: route.abort())
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    now = datetime.now(timezone.utc)
    page.clock.install(time=now)
    page.clock.pause_at(now + timedelta(seconds=3))
    page.goto(f"{SERVER_URL}/", wait_until="domcontentloaded")
    hero = page.locator("#top")
    assert hero.get_attribute("data-swarm") == "playing", "Fresh page load should start the intro"
    toggle = page.locator("#hero-swarm-toggle")
    assert toggle.is_visible()
    assert toggle.get_attribute("title") == "Skip cursor intro"
    assert toggle.get_attribute("aria-label") == "Skip cursor intro"
    canvas = page.locator("canvas.hero-swarm-canvas")
    canvas.wait_for(state="visible", timeout=2500)
    assert canvas.get_attribute("aria-hidden") == "true"
    assert canvas.evaluate("node => getComputedStyle(node).pointerEvents") == "none"

    phase_images = []
    for phase, delay in (("early", 440), ("moving", 1120), ("assembled", 1200)):
        page.clock.run_for(delay)
        pixels = canvas.evaluate("node => node.toDataURL()")
        phase_images.append(b64decode(pixels.split(",", 1)[1]))
        page.screenshot(path=str(OUTPUT / f"swarm_{'mobile' if mobile else 'desktop'}_{phase}.png"))
    assert_frames_are_live(*phase_images[:2])

    page.clock.run_for(500)
    paper = page.get_by_role("link", name="Read paper")
    assert paper.get_attribute("href") == "https://arxiv.org/abs/2611.22052"
    with page.expect_popup(timeout=5000) as popup_info:
        paper.tap(force=True) if mobile else paper.click(force=True)
    popup = popup_info.value
    assert popup.url == "https://arxiv.org/abs/2611.22052"
    popup.close()
    page.clock.run_for(1000)
    page.wait_for_function("document.querySelector('#top')?.dataset.swarm !== 'playing'", timeout=INTRO_TIMEOUT_MS)
    assert canvas.count() == 0, "Canvas should be removed after the intro"
    assert toggle.get_attribute("title") == "Replay cursor intro"
    assert toggle.get_attribute("aria-label") == "Replay cursor intro"
    assert_hero_content_visible(page)
    assert not hero.locator('[style*="clip-path"]').count(), "Natural completion left a reveal mask"
    assert_no_overflow(page, width)

    press = toggle.tap if mobile else toggle.click
    press(force=True)
    assert hero.get_attribute("data-swarm") == "playing", "Replay should start a new intro"
    page.clock.run_for(4100)
    page.wait_for_function("document.querySelector('#top')?.dataset.swarm !== 'playing'", timeout=INTRO_TIMEOUT_MS)
    assert canvas.count() == 0, "Replayed intro should finish naturally"
    assert toggle.get_attribute("title") == "Replay cursor intro"
    press(force=True)
    assert hero.get_attribute("data-swarm") == "playing", "Replay should remain available after natural finish"
    press(force=True)
    assert hero.get_attribute("data-swarm") != "playing", "Skip should end the replay"
    assert_hero_content_visible(page)

    # Reloading in the same tab must not autoplay again.
    page.reload(wait_until="domcontentloaded")
    assert hero.get_attribute("data-swarm") != "playing"
    assert canvas.count() == 0
    assert_hero_content_visible(page)
    assert_no_overflow(page, width)
    assert not errors, errors
    context.close()


def check_entry_and_interruptions(browser):
    context = browser.new_context(viewport={"width": 1280, "height": 900}, reduced_motion="no-preference")
    page = context.new_page()
    page.goto(f"{SERVER_URL}/#guide", wait_until="domcontentloaded")
    assert page.evaluate("location.hash") == "#guide"
    assert page.locator("#top").get_attribute("data-swarm") != "playing"
    assert page.locator("canvas.hero-swarm-canvas").count() == 0
    assert_hero_content_visible(page)
    context.close()

    for interruption in ("escape", "scroll"):
        context = browser.new_context(viewport={"width": 1280, "height": 900}, reduced_motion="no-preference")
        page = context.new_page()
        page.goto(f"{SERVER_URL}/", wait_until="domcontentloaded")
        hero = page.locator("#top")
        assert hero.get_attribute("data-swarm") == "playing"
        if interruption == "escape":
            page.keyboard.press("Escape")
        else:
            page.evaluate("window.scrollTo({top: 144, behavior: 'instant'})")
        page.wait_for_function("document.querySelector('#top')?.dataset.swarm !== 'playing'", timeout=1500)
        assert page.locator("canvas.hero-swarm-canvas").count() == 0
        for selector in (".paper-title", ".authors", ".affiliation-logos", ".hero-bottom"):
            element = page.locator(selector)
            assert element.is_visible()
            styles = element.evaluate("node => [getComputedStyle(node).opacity, getComputedStyle(node).clipPath]")
            assert styles[0] == "1", f"{interruption} left hero opacity mask on {selector}: {styles}"
            assert styles[1] in ("none", "inset(0px)"), f"{interruption} left clip mask on {selector}: {styles}"
        for selector in (".hero-content", ".hero-bottom"):
            inline = page.locator(selector).get_attribute("style") or ""
            assert "opacity" not in inline and "clip-path" not in inline.lower(), (
                f"{interruption} left inline transition masks on {selector}: {inline}"
            )
        assert_hero_content_visible(page)
        context.close()


def check_reduced_motion(browser):
    context = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True,
                                  reduced_motion="reduce")
    page = context.new_page()
    page.goto(f"{SERVER_URL}/", wait_until="domcontentloaded")
    assert page.locator("#top").get_attribute("data-swarm") != "playing"
    assert page.locator("canvas.hero-swarm-canvas").count() == 0
    assert page.locator("#hero-swarm-toggle").is_hidden()
    assert_hero_content_visible(page)
    assert_no_overflow(page, 390)
    context.close()


def check_short_viewport(browser):
    context = browser.new_context(viewport={"width": 320, "height": 640}, is_mobile=True, has_touch=True,
                                  reduced_motion="no-preference")
    page = context.new_page()
    page.goto(f"{SERVER_URL}/", wait_until="domcontentloaded")
    toggle = page.locator("#hero-swarm-toggle")
    bounds = toggle.bounding_box()
    assert bounds and bounds["y"] >= 0 and bounds["y"] + bounds["height"] <= 640
    assert_no_overflow(page, 320)
    context.close()


def main():
    if not os.environ.get("SLURM_JOB_ID") or socket.gethostname().lower().startswith("login"):
        raise RuntimeError("Run hero_swarm.py only on a non-login host inside a SLURM allocation")
    if not (ROOT / "index.html").is_file():
        raise FileNotFoundError(f"RIDEX_SITE_ROOT must contain index.html: {ROOT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

    global SERVER_URL
    global SERVER
    SERVER = HTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(ROOT)))
    SERVER_URL = f"{BASE_URL}:{SERVER.server_port}"
    thread = threading.Thread(target=SERVER.serve_forever, daemon=True)
    thread.start()
    report = {"root": str(ROOT), "viewports": ["desktop1440x900", "touch390x844", "touch320x640"],
              "entry_and_interruptions": True, "reduced_motion": True}
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=[
                "--no-sandbox", "--disable-dev-shm-usage", "--renderer-process-limit=1",
                "--num-raster-threads=1", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                "--disable-features=Vulkan",
            ])
            try:
                check_intro(browser, 1440, 900, mobile=False)
                check_intro(browser, 390, 844, mobile=True)
                check_entry_and_interruptions(browser)
                check_reduced_motion(browser)
                check_short_viewport(browser)
            finally:
                browser.close()
        (OUTPUT / "hero_swarm_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("Cursor swarm intro regression checks passed.", flush=True)
    finally:
        SERVER.shutdown()
        SERVER.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    main()
