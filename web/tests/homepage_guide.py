"""Responsive homepage, affiliation and setup-guide checks for the static site."""
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
import json
import os
from pathlib import Path
import re
import socket
import threading

from playwright.sync_api import expect, sync_playwright


HERE = Path(__file__).resolve()
ROOT = Path(os.environ.get("RIDEX_SITE_ROOT", HERE.parents[2])).resolve()
OUTPUT = Path(os.environ.get("RIDEX_QA_OUTPUT", HERE.parents[3] / "qa" / "homepage_guide")).resolve()
README = ROOT / "README.md"
STAR_API = "https://api.github.com/repos/Shawn-CodeDev/RiDEX"
VIEWPORTS = (("desktop1440x900", 1440, 900), ("tablet768x1024", 768, 1024),
             ("mobile390x844", 390, 844), ("small320x800", 320, 800))


def read_readme_commands():
    readme = README.read_text(encoding="utf-8")
    guide = readme.split("## Environment Setup", 1)[1].split("## Citation", 1)[0]
    return [block.strip() for block in re.findall(r"```bash\s*\n(.*?)\n```", guide, re.S)]


def check_code_blocks(page):
    actual = page.locator(".guide-code code").all_text_contents()
    expected = read_readme_commands()
    assert actual == expected, f"Guide command blocks differ from README: {len(actual)} site vs {len(expected)} README"
    assert page.locator(".guide-code").count() == len(actual)
    for block in page.locator(".guide-code").all():
        button = block.get_by_role("button", name="Copy", exact=True)
        command = block.locator("code").inner_text()
        button.click()
        expect(block.locator(".copy-command")).to_have_text("Copied")
        assert page.evaluate("navigator.clipboard.readText()") == command


def check_viewport(browser, name, width, height, report, mobile=False):
    context = browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=1,
                                  is_mobile=mobile, has_touch=mobile, reduced_motion="reduce",
                                  permissions=["clipboard-read", "clipboard-write"])
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
    pending = []
    page.route(STAR_API, lambda route: pending.append(route))
    with page.expect_request(STAR_API):
        page.goto(f"http://127.0.0.1:{SERVER.server_port}/", wait_until="domcontentloaded")
    stars = page.locator("#github-star-count")
    assert stars.inner_text().strip() == "26", "Star count must render the checked-in snapshot before API response"
    pending.pop().fulfill(status=200, content_type="application/json",
                          headers={"Access-Control-Allow-Origin": "*"},
                          body=json.dumps({"stargazers_count": 1234}))
    page.wait_for_function("document.querySelector('#github-star-count')?.textContent.trim() === '1,234'")
    page.wait_for_load_state("networkidle")
    github = page.get_by_role("link", name="GitHub 1,234 stars")
    assert github.get_attribute("href") == "https://github.com/Shawn-CodeDev/RiDEX"
    assert stars.is_visible(), "GitHub star count is not visible at this viewport"

    logo_images = page.locator(".affiliation-logos img")
    assert logo_images.count() == 4
    expected_alt = {"University of Science and Technology of China", "Li Auto Inc.",
                    "Huazhong University of Science and Technology", "Tongyi Lab"}
    assert {logo_images.nth(i).get_attribute("alt") for i in range(4)} == expected_alt
    for index in range(logo_images.count()):
        image = logo_images.nth(index)
        page.wait_for_function("img => img.complete && img.naturalWidth > 0", arg=image.element_handle())
        rect = image.bounding_box()
        hero_bottom = page.locator(".hero-bottom").bounding_box()
        assert rect and hero_bottom
        overlap_w = min(rect["x"] + rect["width"], hero_bottom["x"] + hero_bottom["width"]) - max(rect["x"], hero_bottom["x"])
        overlap_h = min(rect["y"] + rect["height"], hero_bottom["y"] + hero_bottom["height"]) - max(rect["y"], hero_bottom["y"])
        assert overlap_w <= 0 or overlap_h <= 0, f"Affiliation logo overlaps .hero-bottom at {width}px"
    affiliations_text = page.locator(".affiliations").inner_text()
    assert "Xi'an" in affiliations_text, "Xi'an affiliation text should remain unchanged"
    page.locator(".hero").screenshot(path=str(OUTPUT / f"hero_{name}.png"))

    overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 1")
    assert not overflow, f"Horizontal overflow at {width}px"
    if width >= 768:
        guide_link = page.locator('.desktop-nav a[href="#guide"]')
        assert guide_link.count() == 1 and guide_link.is_visible()
    else:
        page.locator("#menu-toggle").tap()
        guide_link = page.locator('#mobile-nav a[href="#guide"]')
        assert guide_link.is_visible()
    guide_link.click()
    assert page.locator("#guide").is_visible()
    assert page.evaluate("location.hash") == "#guide"
    for anchor in ("environment-setup", "reward-preparation", "training", "evaluation"):
        assert page.locator(f"#{anchor}").count() == 1
    check_code_blocks(page)
    if mobile:
        assert page.locator(".guide-code pre").evaluate_all(
            "(blocks) => blocks.every(block => block.scrollWidth <= block.clientWidth)")

    if width in (1440, 390):
        page.locator("#guide").evaluate("node => node.scrollIntoView({block: 'start', behavior: 'instant'})")
        page.screenshot(path=str(OUTPUT / f"guide_{name}.png"))
    assert not errors, errors
    report["viewports"].append({"name": name, "width": width, "height": height,
                               "horizontal_overflow": overflow, "star_count": "1,234",
                               "affiliation_images_decoded": logo_images.count(), "guide_commands_match_readme": True})
    context.close()


def main():
    if not os.environ.get("SLURM_JOB_ID") or socket.gethostname().lower().startswith("login"):
        raise RuntimeError("Run homepage_guide.py only on a non-login host inside a SLURM allocation")
    if not (ROOT / "index.html").is_file() or not README.is_file():
        raise FileNotFoundError(f"RIDEX_SITE_ROOT must contain index.html and README.md: {ROOT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

    global SERVER
    SERVER = HTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(ROOT)))
    thread = threading.Thread(target=SERVER.serve_forever, daemon=True)
    thread.start()
    report = {"root": str(ROOT), "viewports": []}
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=[
                "--no-sandbox", "--disable-dev-shm-usage", "--renderer-process-limit=1",
                "--num-raster-threads=1", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                "--disable-features=Vulkan",
            ])
            try:
                for name, width, height in VIEWPORTS:
                    check_viewport(browser, name, width, height, report, mobile=width <= 390)
            finally:
                browser.close()
        (OUTPUT / "homepage_guide_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("Homepage, responsive affiliations, GitHub stars and setup guide checks passed.", flush=True)
    finally:
        SERVER.shutdown()
        SERVER.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    main()
