from playwright.sync_api import sync_playwright
import sys
theme = sys.argv[1] if len(sys.argv)>1 else "light"
with sync_playwright() as pw:
    b = pw.chromium.launch()
    pg = b.new_page(viewport={"width":1400,"height":1100}, device_scale_factor=1,
                    color_scheme="dark" if theme=="dark" else "light")
    pg.goto("file:///root/aws_sentinel/ui/aws_sentinel_dashboard.html")
    pg.wait_for_timeout(2500)
    pg.screenshot(path=f"shot_{theme}_full.png", full_page=True)
    pg.screenshot(path=f"shot_{theme}_top.png")
    errs = pg.evaluate("window.__errs||[]")
    print("done", theme, errs)
    b.close()
