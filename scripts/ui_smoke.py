"""Headless UI smoke test: python scripts/ui_smoke.py  (server must be running on :8000)"""
import sys
from playwright.sync_api import sync_playwright
base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
errs = []
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1500, "height": 900})
    pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(base); pg.wait_for_selector("tbody tr", timeout=60000)
    pg.screenshot(path="results/shots/01_all.png")
    for i, name in enumerate(["Relative Strength Momentum", "VCP Breakouts", "Pullback Continuation", "Sector Rotation", "Mean Reversion"]):
        pg.click(f"nav button:has-text('{name}')"); pg.wait_for_timeout(2500); pg.screenshot(path=f"results/shots/0{i+2}_{name.split()[0]}.png")
    pg.click("nav button:has-text('All Opportunities')"); pg.wait_for_timeout(1500)
    pg.click("tbody tr >> nth=0"); pg.wait_for_selector(".drawer canvas", timeout=30000); pg.wait_for_timeout(1500)
    pg.screenshot(path="results/shots/07_detail.png"); pg.evaluate("document.querySelector('.drawer').scrollTo(0, 900)"); pg.screenshot(path="results/shots/08_detail2.png")
    pg.click(".drawer button:has-text('Close')")
    pg.click("nav button:has-text('Backtesting')"); pg.wait_for_selector(".panel table", timeout=30000); pg.wait_for_timeout(3000); pg.screenshot(path="results/shots/09_bt.png", full_page=True)
    pg.click("nav button:has-text('Strategy Optimization')"); pg.wait_for_timeout(3000); pg.screenshot(path="results/shots/10_opt.png", full_page=True)
    pg.click("header .seg button:has-text('India')"); pg.wait_for_timeout(1500)
    pg.click("nav button:has-text('All Opportunities')"); pg.wait_for_selector("tbody tr", timeout=60000); pg.screenshot(path="results/shots/11_india.png")
    b.close()
print("console errors:", errs or "none")
