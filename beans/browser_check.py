"""Sorts beans like a person would, on a computer and on a phone.

python beans/browser_check.py beans/index.html
FILM=docs/screenshots/beans.webp python beans/browser_check.py beans/index.html
"""

import io
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

url = Path(sys.argv[1]).resolve().as_uri()
SET = "v => { const e = document.getElementById('line'); e.value = v; e.dispatchEvent(new Event('input')) }"


def look(page, width):
    wrong = []
    page.on("pageerror", lambda e: wrong.append(str(e)))
    page.goto(url)
    assert page.inner_text("#wrong") == "165" and page.inner_text("#asked") == "0"
    page.evaluate(SET, 80)
    assert page.inner_text("#wrong") == "40" and page.inner_text("#lineSays") == "80%"
    for i in range(10):
        page.click("#left" if i % 2 else "#right")
        assert page.locator(".packet.right").count() == 1 and page.is_disabled("#left")
        page.click("#next") if i < 9 else None
    assert "after ten" in page.inner_text("#say")
    page.click("#next")
    assert page.inner_text("#say") == "Pick a packet."
    assert page.evaluate("document.documentElement.scrollWidth") <= width
    assert not wrong, wrong


def film(browser, path):
    from PIL import Image

    frames, page = [], browser.new_page(viewport={"width": 1240, "height": 900})

    def shoot(n, wait=20):
        for _ in range(n):
            frames.append(Image.open(io.BytesIO(page.screenshot(type="jpeg", quality=92))).convert("RGB").resize((900, 653)))
            page.wait_for_timeout(wait)

    def slide(to, n=8):
        start = page.evaluate("scrollY")
        for k in range(1, n + 1):
            page.evaluate(f"scrollTo(0, {start + (to - start) * k / n})")
            shoot(1)

    page.goto(url)
    page.wait_for_timeout(300)
    shoot(8)
    slide(page.evaluate("document.querySelector('.set').getBoundingClientRect().top + scrollY - 20"))
    for v in [*range(0, 60, 15), *range(60, 97, 4), *range(96, 79, -4)]:
        page.evaluate(SET, v)
        shoot(1)
    shoot(9)
    slide(page.evaluate("document.querySelectorAll('section')[1].getBoundingClientRect().top + scrollY + 10"))
    for b in ("#right", "#next", "#left", "#next", "#left"):
        shoot(7)
        page.click(b)
    shoot(1)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[130] * (len(frames) - 1) + [2600], loop=0, quality=62, method=5)
    print(path, os.path.getsize(path) // 1024, "KB", len(frames), "frames")


with sync_playwright() as p:
    browser = p.chromium.launch()
    for width, height in ((1280, 900), (390, 844)):
        look(browser.new_page(viewport={"width": width, "height": height}), width)
        print(f"{width} wide: fine")
    if os.environ.get("FILM"):
        film(browser, os.environ["FILM"])
    browser.close()
