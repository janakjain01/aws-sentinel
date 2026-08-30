from playwright.sync_api import sync_playwright
import sys
theme = sys.argv[1] if len(sys.argv)>1 else "light"
click = sys.argv[2] if len(sys.argv)>2 else None
errs = []
with sync_playwright() as pw:
    b = pw.chromium.launch()
    pg = b.new_page(viewport={"width":1400,"height":1000},
                    color_scheme="dark" if theme=="dark" else "light")
    pg.on("console", lambda m: errs.append(m.text) if m.type=="error" else None)
    pg.on("pageerror", lambda e: errs.append("PAGEERROR: "+str(e)))
    pg.goto("http://127.0.0.1:8000/", wait_until="networkidle")
    pg.wait_for_timeout(2500)
    if click:
        pg.click(f"#d_{click}")
        pg.wait_for_timeout(2500)
    pg.screenshot(path=f"live_{theme}{'_detail' if click else ''}.png", full_page=True)
    print("console errors:", errs[:6] if errs else "none")
    b.close()
