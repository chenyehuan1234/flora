import re

import pytest
from browser_support import evidence

pytestmark = pytest.mark.browser


def test_system_update_one_check_and_no_silent_install(page):
    checks = []
    installs = []

    def status(route):
        if route.request.method == "POST":
            checks.append(True)
        route.fulfill(
            json={
                "current": "0.4.0",
                "available": "0.4.1" if checks else None,
                "supported": True,
                "repository": "chenyehuan1234/flora",
                "last_error": None,
            }
        )

    page.route("**/api/system/update", status)
    page.route("**/api/system/update/check", status)
    page.route("**/api/system/update/install", lambda route: installs.append(True))
    page.goto(page.url.split("#")[0] + "#system")
    page.get_by_role("button", name="Check for updates").click()
    install = page.get_by_role("button", name="Install version 0.4.1")
    install.wait_for()
    assert checks == [True] and not installs
    page.once("dialog", lambda dialog: dialog.dismiss())
    install.click()
    assert not installs
    page.get_by_role("button", name="Switch to Simplified Chinese").click()
    page.set_viewport_size({"width": 390, "height": 844})
    page.get_by_role("button", name=re.compile("安装版本")).wait_for()
    assert page.evaluate("document.documentElement.scrollWidth === window.innerWidth")
    evidence(page, "Flora-v040-Windows更新入口")
