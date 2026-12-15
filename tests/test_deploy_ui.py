from hashlib import sha256

import pytest
from browser_support import evidence

pytestmark = pytest.mark.browser


def test_export_download_and_benchmark(page):
    p = page

    def click(name):
        p.get_by_role("button", name=name, exact=True).click()

    p.get_by_title("Train", exact=True).click()
    click("Start run")
    p.get_by_text("completed", exact=True).wait_for(timeout=60000)
    p.get_by_role("link", name="Open weights").click()
    click("Export")
    p.get_by_label("Batch sizes").fill("1, 0")
    assert p.get_by_role("button", name="Run benchmark").is_disabled()
    p.get_by_label("Batch sizes").fill("1, 8, 32")
    click("Export & verify")
    p.get_by_text("Max diff", exact=True).wait_for(timeout=60000)
    p.get_by_text("SHA-256", exact=True).click()
    with p.expect_download() as info:
        p.get_by_role("link", name="export-best-").click()
    assert info.value.suggested_filename.endswith(".onnx")
    checksum = sha256(info.value.path().read_bytes()).hexdigest()
    p.get_by_text(checksum, exact=True).wait_for()
    p.get_by_text("SHA-256", exact=True).click()
    click("Run benchmark")
    table = p.get_by_role("table", name="Benchmark results")
    table.wait_for(timeout=60000)
    assert table.locator("tbody tr").count() == 3
    evidence(p, "17-deploy")
