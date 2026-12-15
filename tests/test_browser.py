import pytest
from browser_support import evidence

pytestmark = pytest.mark.browser


def test_live_training(page):
    p = page

    def nav(name):
        p.get_by_title(name, exact=True).click()

    def click(name):
        p.get_by_role("button", name=name, exact=True).click()

    def named(name):
        return p.get_by_label(name, exact=True)

    evidence(p, "01-overview-dark")
    click("Toggle theme")
    p.wait_for_selector('html[data-theme="light"]')
    evidence(p, "02-overview-light")
    click("Toggle theme")
    nav("Models")
    click("Write a custom model")
    p.locator(".monaco-editor").first.wait_for()
    p.get_by_text("I trust this Python", exact=False).click()
    click("Dry run")
    p.get_by_text("Dry-run report", exact=True).wait_for(timeout=60000)
    evidence(p, "03-studio")
    p.get_by_role("link", name="Configure run").click()
    named("Run name").fill("Iris · baseline")
    named("Epochs").fill("5")
    p.locator(".monaco-editor").first.wait_for()
    evidence(p, "04-composer")
    click("Start run")
    click("Pause")
    p.get_by_text("paused", exact=True).wait_for(timeout=60000)
    p.once("dialog", lambda d: d.accept())
    click("Resume")
    p.get_by_text("completed", exact=True).wait_for(timeout=90000)
    p.locator(".uplot canvas").first.wait_for()
    p.locator(".globalstatus").filter(has_text="0 running").wait_for()
    evidence(p, "05-curves")
    p.reload()
    p.get_by_text("completed", exact=True).wait_for()
    p.locator(".uplot canvas").first.wait_for()
    click("Logs")
    p.locator(".terminal").get_by_text("INFO", exact=False).first.wait_for()
    evidence(p, "06-logs")
    named("Inspect run").click()
    with p.expect_download() as exported:
        p.get_by_role("link", name="Download metrics CSV").click()
    header = exported.value.path().read_text().splitlines()[0]
    assert "loss" in header and "step" in header
    named("Close").click()
    nav("System")
    p.get_by_text("Host activity", exact=True).wait_for()
    evidence(p, "07-system")
    p.get_by_label("Flora home").click()
    p.locator(".run-list").first.wait_for()
    evidence(p, "08-overview-trained")
    p.set_viewport_size({"width": 390, "height": 844})
    for route in ["", "datasets", "models", "train", "experiments", "playground", "system"]:
        p.evaluate("r=>location.hash=r", route)
        p.wait_for_timeout(320)
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), route
        if route in {"", "train", "system"}:
            evidence(p, "mobile-" + (route or "overview"))


def test_non_bcp47_system_locale(page):
    # Reproduce a Linux profile that exposes POSIX rather than a valid BCP-47 tag.
    page.add_init_script("Object.defineProperty(navigator,'language',{get:()=> 'en-US@posix'})")
    page.reload()
    page.locator(".hero-intro").filter(has_text="Start with Digits").wait_for()
    page.get_by_role("link", name="New run", exact=True).click()
    page.get_by_label("Dataset", exact=True).wait_for()
