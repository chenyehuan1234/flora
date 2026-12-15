import pytest
from browser_support import evidence

pytestmark = pytest.mark.browser


def test_no_upload_without_confirmation(page):
    p = page
    p.get_by_title("Train", exact=True).click()
    p.get_by_label("Compute backend", exact=True).select_option("modal")
    start = p.get_by_role("button", name="Start run")
    assert start.is_disabled()
    p.get_by_label("GPU", exact=True).select_option("L4")
    p.get_by_role("button", name="Review transfer").click()
    p.get_by_text("Modal ephemeral volume", exact=False).wait_for(timeout=40000)
    assert start.is_disabled()
    evidence(p, "16-cloud-preview")
    p.get_by_text("I approve transferring", exact=False).click()
    assert start.is_enabled()
    p.get_by_label("GPU", exact=True).select_option("H100")
    assert start.is_disabled()
    p.get_by_label("Compute backend", exact=True).select_option("local")
    assert start.is_enabled()
