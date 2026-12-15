"""Exercise the shipped app and its real server on local, generated data."""

import hashlib
import json

import pytest
from playwright.sync_api import expect

from engine.config import RunConfig
from engine.store import snapshot, state

pytestmark = pytest.mark.browser


def test_editor_validation_and_saved_preset(page):
    p = page
    p.get_by_title("Train", exact=True).click()
    editor = p.locator(".monaco-editor").first
    editor.wait_for()
    title = p.get_by_label("Run name", exact=True)
    start = p.get_by_role("button", name="Start run", exact=True)
    title.fill("Orchid form")
    editor.locator(".view-lines").get_by_text("Orchid form", exact=False).first.wait_for()

    def yaml(text):
        editor.locator(".view-lines").click()
        p.keyboard.press("ControlOrMeta+a")
        p.keyboard.insert_text(text)

    yaml("name: Orchid YAML\nepochs: -5\n")
    p.get_by_role("alert").filter(has_text="epochs").first.wait_for()
    assert start.is_disabled()
    yaml("name: Orchid YAML\nepochs: 3\nlr: 0.00128\n")
    expect(title).to_have_value("Orchid YAML")
    expect(p.get_by_label("Epochs", exact=True)).to_have_value("3")
    expect(p.get_by_label("Learning rate", exact=True)).to_have_value("0.00128")
    expect(start).to_be_enabled()
    p.get_by_role("button", name="Presets", exact=True).click()
    p.get_by_placeholder("Preset name").fill("Saved orchid")
    p.get_by_role("button", name="Save preset", exact=True).click()
    p.get_by_role("dialog").wait_for(state="hidden")
    p.reload()
    p.get_by_role("button", name="Presets", exact=True).click()
    p.get_by_role("button", name="Saved orchid").click()
    expect(title).to_have_value("Orchid YAML")
    expect(p.get_by_label("Learning rate", exact=True)).to_have_value("0.00128")


def test_large_replay(page, workspace):
    # Synthetic stress fixture only. Never presented as an actual training result.
    run = snapshot(RunConfig(name="Synthetic stress fixture"))
    with (run / "metrics.jsonl").open("w", encoding="utf-8") as stream:
        for i in range(1, 12001):
            stream.write(
                json.dumps(
                    dict(
                        event="train",
                        epoch=1,
                        step=i,
                        total_steps=12000,
                        timestamp=1 + i,
                        loss=2 / (1 + i / 10),
                        accuracy=0.9,
                        lr=0.003,
                    )
                )
                + "\n"
            )
    with (run / "train.log").open("w", encoding="utf-8") as stream:
        for i in range(99999):
            stream.write(f"INFO synthetic line {i}\n")
        stream.write("\033[31mERROR\033[0m once_only\n")
    state(run, "completed", step=12000, epoch=1)
    p = page
    p.evaluate("(run)=>location.hash='experiments/'+run", run.name)
    p.locator(".uplot canvas").first.wait_for(timeout=45000)
    p.get_by_text("12000 / 12000", exact=True).wait_for(timeout=45000)
    p.get_by_role("button", name="Logs", exact=True).click()
    p.get_by_text("100,000 lines", exact=True).wait_for(timeout=60000)
    assert 1 < p.locator(".terminal > div > div").count() < 100
    p.get_by_label("Log search").fill("once_only")
    p.get_by_label("Log level").select_option("ERROR")
    p.get_by_text("1 line", exact=True).wait_for()
    p.locator(".terminal").get_by_text("ERROR", exact=True).wait_for()
    with p.expect_download() as info:
        p.get_by_role("link", name="Export log", exact=True).click()
    source = hashlib.sha256((run / "train.log").read_bytes()).digest()
    assert hashlib.sha256(info.value.path().read_bytes()).digest() == source
