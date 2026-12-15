import pytest
from browser_support import evidence

pytestmark = pytest.mark.browser


def test_keyboard_navigation_supports_chinese_query_and_escape(page):
    p = page
    p.get_by_role("button", name="Switch to Simplified Chinese").click()
    p.keyboard.press("Control+k")
    q = p.get_by_label("查找工作区", exact=True)
    q.fill("模型")
    evidence(p, "v3-03-quick-navigation")
    q.press("Enter")
    assert p.url.endswith("#models")
    p.keyboard.press("Control+k")
    q.fill("no-such-workspace")
    p.get_by_text("没有匹配的工作区", exact=True).wait_for()
    q.press("Escape")
    p.get_by_role("dialog").wait_for(state="hidden")
    assert p.url.endswith("#models")
