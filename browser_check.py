"""Test the report with network access blocked and capture actual views."""
import base64
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path("results").resolve()
d=json.loads((root/"risk_lab.json").read_text())
with sync_playwright() as p:
    browser=p.chromium.launch()
    for device,width,height in [("desktop",1366,900),("mobile",390,844)]:
        page=browser.new_page(viewport={"width":width,"height":height})
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        page.route("http**/*",lambda route:route.abort())
        page.goto((root/"risk_lab.html").as_uri())
        assert "+0.77 pp" in page.locator("#lift").inner_text()
        for view,label in [("overview","Model signal"),("thresholds","Thresholds"),("reliability","Reliability"),("quality","Data checks")]:
            page.get_by_role("button",name=label,exact=True).click()
            assert page.locator(".view:not([hidden])").count()==1
            if view=="overview":
                assert page.locator("#models tr").count()==3
                page.locator("#overview details summary").click()
                assert page.locator("#omission tr").count()==8
                page.locator("#overview details summary").click()
            if view=="thresholds":
                assert "1,111" in page.locator("#counts").inner_text()
                assert "Precision" in page.locator(".chart-key").inner_text()
                assert "Recall" in page.locator(".chart-key").inner_text()
                page.locator("#percentile").select_option("50")
                v=next(x for x in d["diagnostics"]["gradient_boosting"]["thresholds"] if x["percentile"]==50)
                assert f'{v["flagged"]:,}' in page.locator("#counts").inner_text()
                page.locator("#threshold-model").select_option("logistic")
                v=next(x for x in d["diagnostics"]["logistic"]["thresholds"] if x["percentile"]==50)
                assert f'{v["flagged"]:,}' in page.locator("#counts").inner_text()
                page.locator("#threshold-model").select_option("gradient_boosting")
                page.locator("#percentile").select_option("90")
            if view=="reliability":
                assert page.locator("#cal-table tr").count()==10
                if device=="mobile":
                    page.locator("#cal-details summary").click()
                    assert page.locator("#cal-table").is_visible()
                    page.locator("#cal-details summary").click()
                page.locator("#reliability-model").select_option("logistic")
                assert page.locator("#cal-table tr").count()==len(d["diagnostics"]["logistic"]["reliability"])
                page.locator("#reliability-model").select_option("gradient_boosting")
            if view=="quality":
                assert page.locator("#features li").count()==12
                if device=="mobile":
                    page.locator("#input-details summary").click()
                    assert page.locator("#features").is_visible()
                    page.locator("#input-details summary").click()
                assert "53,437" in page.locator("#quality-bars").inner_text()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            assert not errors,errors
            page.evaluate("document.activeElement.blur();window.scrollTo(0,0)")
            shot=page.screenshot(full_page=True,type="jpeg",quality=85)
            (root/f"lab_{device}_{view}.jpg").write_bytes(shot)
            encoded=base64.b64encode(shot).decode()
            for i in range(0,len(encoded),6000):
                print(f"RISK_SHOT_{device}_{view}_{i//6000} "+encoded[i:i+6000],flush=True)
        page.close()
    browser.close()
print("RISK_BROWSER_PASS")
