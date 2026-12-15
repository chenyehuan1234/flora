import pytest
from browser_support import evidence

pytestmark = pytest.mark.browser


def test_sample_selector_pages_through_holdout(page):
    page.get_by_title("Datasets", exact=True).click()
    page.get_by_role("button", name="Samples", exact=True).click()
    select = page.get_by_label("Sample partition", exact=True)
    select.select_option("test")
    page.locator(".sample-cell img").first.wait_for(timeout=60000)
    page.get_by_text("1–12 / 180", exact=True).wait_for()
    before = page.locator(".sample-cell small").first.inner_text()
    evidence(page, "v3-01-heldout-samples")
    page.get_by_label("Next samples").click()
    page.get_by_text("13–24 / 180", exact=True).wait_for()
    page.wait_for_function(
        "id => document.querySelector('.sample-cell small')?.textContent !== id", arg=before
    )
    page.locator(".sample-cell img").first.wait_for()
    assert page.locator(".sample-cell small").first.inner_text() != before
    assert page.get_by_role("button", name="Resample transforms").count() == 0


def test_local_queue_visibility_and_removal(page):
    p = page
    root = p.url.split("#")[0].rstrip("/")
    session = p.request.get(root + "/api/session").json()
    header = {"X-Flora-Token": session["token"]}
    active = p.request.post(
        root + "/api/runs",
        data={
            "config": {
                **session["defaults"],
                "name": "Queue rehearsal A",
                "epochs": 16,
                "batch_size": 16,
            }
        },
        headers=header,
    ).json()
    waiting = p.request.post(
        root + "/api/runs",
        data={"config": {**session["defaults"], "name": "Queue rehearsal B", "epochs": 1}},
        headers=header,
    ).json()
    try:
        p.get_by_title("Experiments", exact=True).click()
        queue = p.locator(".queue-panel")
        queue.get_by_role("link", name="In progress Queue rehearsal A").wait_for()
        queue.get_by_role("link", name="#1 Queue rehearsal B").wait_for()
        evidence(p, "v3-02-training-queue")
        queue.get_by_role("button", name="Remove from queue", exact=True).click()
        queue.wait_for(state="hidden")
        result = p.request.get(root + "/api/runs/" + waiting["id"]).json()
        assert result["state"]["status"] == "stopped"
        assert not result["resumable"]
        p.get_by_label("Run status filter", exact=True).select_option("attention")
        p.locator(".run-list").get_by_text("Queue rehearsal B").wait_for()
        assert p.locator(".run-list").get_by_text("Queue rehearsal A").count() == 0
    finally:
        p.request.post(root + "/api/runs/" + active["id"] + "/kill", data={}, headers=header)
