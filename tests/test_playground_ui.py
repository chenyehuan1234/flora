import pytest
from browser_support import evidence

pytestmark = pytest.mark.browser


def test_train_to_evaluation(page):
    p = page

    def click(name):
        p.get_by_role("button", name=name, exact=True).click()

    p.get_by_title("Models", exact=True).click()
    p.get_by_label("Model library").select_option("torchvision")
    p.get_by_label("Filter library").fill("resnet18")
    click("Browse")
    p.get_by_role("button", name="resnet18", exact=True).wait_for(timeout=60000)
    p.get_by_label("Model library").select_option("native")
    p.get_by_role("link", name="Configure run").click()
    click("Start run")
    p.get_by_text("completed", exact=True).wait_for(timeout=60000)
    click("Samples")
    p.get_by_label("Validation epoch").wait_for()
    p.get_by_role("table", name="Confusion matrix").wait_for()
    evidence(p, "12-epoch-samples")
    p.get_by_role("link", name="Open weights").click()
    click("Star weight")
    p.locator("[aria-label='Star weight'][aria-pressed=true]").wait_for()
    click("Weight details")
    p.get_by_label("Notes").fill("Known good Digits snapshot")
    click("Save notes")
    p.get_by_role("dialog").wait_for(state="hidden")
    p.get_by_label("Test index").fill("8")
    assert p.get_by_label("Test index").input_value() == "8"
    click("Run prediction")
    p.get_by_alt_text("Grad-CAM", exact=True).wait_for(timeout=60000)
    p.get_by_text("Truth · test #8", exact=True).wait_for()
    p.locator(".toast").wait_for(state="hidden")
    evidence(p, "13-playground")
    click("Evaluate")
    click("Evaluate all")
    p.get_by_role("table", name="Confusion matrix").wait_for(timeout=60000)
    p.get_by_text("Review cases", exact=True).wait_for()
    evidence(p, "14-evaluation")
    click("Highest loss")
    button = p.locator(".table-area button").first
    with p.expect_request(lambda r: r.method == "POST" and r.url.endswith("/api/jobs")) as req:
        button.click()
    i = req.value.post_data_json["task"]["sample"]
    p.get_by_alt_text("Grad-CAM", exact=True).wait_for(timeout=60000)
    assert p.get_by_label("Test index", exact=True).input_value() == str(i)
    evidence(p, "v3-05-linked-test-example")
    click("Next test example" if i < 179 else "Previous test example")
    next_index = str(i + 1 if i < 179 else i - 1)
    p.wait_for_function(
        "(v) => document.querySelector('input[aria-label=\"Test index\"]').value === v", arg=next_index
    )

    p.reload()
    click("Evaluate")
    p.get_by_text("Last saved evaluation for this weight", exact=True).wait_for()
    p.get_by_role("table", name="Confusion matrix").wait_for()
