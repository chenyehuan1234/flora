import pytest
from browser_support import evidence

pytestmark = pytest.mark.browser


def test_real_map_and_new_import(page, tmp_path):
    p = page

    def click(label):
        p.get_by_role("button", name=label, exact=True).click()

    p.get_by_title("Datasets", exact=True).click()
    p.get_by_label("Raw feature projection").wait_for(timeout=90000)
    p.get_by_text("labels used for color only", exact=False).wait_for()
    evidence(p, "09-embedding")
    click("Quality")
    p.get_by_text("Class distribution", exact=True).wait_for()
    click("Samples")
    p.locator(".sample-cell img").first.wait_for(timeout=45000)
    assert p.locator(".sample-cell img").count() == 12
    evidence(p, "10-samples")
    click("Transforms")
    p.get_by_label("Resize", exact=True).fill("16")
    p.get_by_text("1 × 16 × 16", exact=False).wait_for(timeout=45000)
    p.get_by_text("Horizontal flip", exact=True).click()
    evidence(p, "11-augment")
    local = tmp_path / "labels.csv"
    local.write_text("text,label\n" + "leaf,green\nrose,pink\n" * 10)
    click("Add data")
    p.get_by_placeholder("/data/flowers").fill(str(local))
    click("Index files")
    p.get_by_text("completed", exact=True).wait_for(timeout=30000)
    click("Close")
    picker = p.get_by_label("Active dataset")
    p.wait_for_function("document.querySelector('[aria-label=\"Active dataset\"]').options.length===2")
    picker.select_option(index=0)
    assert "labels.csv" in picker.locator("option:checked").inner_text()
    click("Quality")
    p.get_by_text("green", exact=True).wait_for()
    click("Use in Train")
    p.get_by_text("ByteBloom", exact=True).wait_for()
    p.get_by_label("Dataset", exact=True).select_option("digits")
    p.get_by_text("PetalNet", exact=True).wait_for()
