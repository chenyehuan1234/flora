import pytest
import yaml
from browser_support import evidence

pytestmark = pytest.mark.browser


def test_validate_and_round_trip_recipe_without_starting_any_training(page, tmp_path):
    p = page
    p.get_by_title("Train", exact=True).click()
    name = p.get_by_label("Run name", exact=True)
    name.fill("Portable experiment")
    p.get_by_role("button", name="Presets", exact=True).click()
    evidence(p, "v3-04-recipe-files")
    with p.expect_download() as download:
        p.get_by_role("button", name="Save YAML recipe", exact=True).click()
    text = download.value.path().read_text()
    assert yaml.safe_load(text)["name"] == "Portable experiment"
    invalid = tmp_path / "bad.yaml"
    invalid.write_text("epochs: not-an-int")
    p.get_by_label("Recipe file").set_input_files(invalid)
    p.get_by_role("dialog").get_by_role("alert").wait_for()
    assert name.input_value() == "Portable experiment"
    valid = tmp_path / "good.yaml"
    valid.write_text(text.replace("Portable experiment", "Restored experiment"))
    p.once("dialog", lambda dialog: dialog.accept())
    p.get_by_label("Recipe file").set_input_files(valid)
    p.get_by_role("dialog").wait_for(state="hidden")
    assert name.input_value() == "Restored experiment"
    assert p.url.endswith("#train")
