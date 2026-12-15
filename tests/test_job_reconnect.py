import pytest

pytestmark = pytest.mark.browser


def test_dry_run_recovers_single_interrupted_poll(page):
    page.get_by_title("Models", exact=True).click()
    dropped = []
    submitted = []

    def interrupt(route):
        if dropped:
            route.continue_()
        else:
            dropped.append(route.request.url)
            route.abort("connectionfailed")

    def request(req):
        if req.method == "POST" and req.url.endswith("/api/jobs"):
            submitted.append(req.url)

    page.route("**/api/jobs/j*", interrupt)
    page.on("request", request)
    page.get_by_role("button", name="Dry run", exact=True).click()
    page.get_by_text("Dry-run report", exact=True).wait_for(timeout=60000)
    assert len(dropped) == len(submitted) == 1
