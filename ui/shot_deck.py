from playwright.sync_api import sync_playwright
from PIL import Image
with sync_playwright() as pw:
    b = pw.chromium.launch()
    pg = b.new_page(viewport={"width":1500,"height":1000}, device_scale_factor=2,
                    color_scheme="light")
    pg.goto("http://127.0.0.1:8033/", wait_until="networkidle")
    pg.wait_for_timeout(3000)
    pg.query_selector(".cols .card").screenshot(path="deck_map.png")
    pg.query_selector("#feed").screenshot(path="deck_feed_full.png")
    b.close()
im = Image.open("deck_map.png"); im.thumbnail((1200,1200)); im.save("deck_map.png")
print("map", im.size)
f = Image.open("deck_feed_full.png")
f = f.crop((0, 0, f.size[0], int(f.size[1]*0.42)))     # top few episodes only
f.thumbnail((1200,1200)); f.save("deck_feed.png")
print("feed", f.size)
