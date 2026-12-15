import pytest
from browser_support import evidence

pytestmark = pytest.mark.browser


def test_browser_grid_compare(page):
    p = page

    def click(label):
        p.get_by_role("button", name=label, exact=True).click()

    p.get_by_title("Train", exact=True).click()
    p.get_by_label("Epochs", exact=True).fill("1")
    click("Sweep")
    click("Queue 2 trials")
    p.get_by_text("2 / 2", exact=True).last.wait_for(timeout=65000)
    p.locator(".sweep-descr").filter(has_text="completed").first.click(timeout=50000)
    click("Compare top 2")
    p.get_by_text("Configuration differences", exact=True).wait_for()
    p.get_by_role("cell", name="lr", exact=True).wait_for()
    p.locator(".uplot canvas").first.wait_for()
    evidence(p, "15-compare")
    compare_url = p.url
    assert "#experiments/compare/" in compare_url
    p.reload()
    p.get_by_text("Configuration differences", exact=True).wait_for()
    assert p.url == compare_url
    p.get_by_label("Chart metric", exact=True).select_option("accuracy")
    p.get_by_label("Partition", exact=True).select_option("val")
    p.get_by_text("Log", exact=True).click()
    click("All runs")
    p.wait_for_function("document.querySelectorAll('.run-list input:checked').length === 2")
