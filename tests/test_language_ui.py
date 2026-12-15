import os
from pathlib import Path

import pytest
from browser_support import evidence

pytestmark = pytest.mark.browser


def test_chinese_workbench(live, tmp_path):
    sync = pytest.importorskip("playwright.sync_api")
    with sync.sync_playwright() as p:
        executable = os.getenv("FLORA_CHROME") or p.chromium.executable_path
        if not Path(executable).is_file():
            pytest.skip("Install Chromium: python -m playwright install chromium")
        chromium = p.chromium.launch(executable_path=executable)
        context = chromium.new_context(locale="zh-CN", viewport={"width": 1440, "height": 960})
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_default_timeout(25000)

        def nav(label):
            page.get_by_title(label, exact=True).click()

        def click(label):
            page.get_by_role("button", name=label, exact=True).click()

        def expect(text):
            page.get_by_text(text, exact=True).first.wait_for(timeout=65000)

        def labelled(text):
            return page.get_by_label(text, exact=True)

        page.goto(live)
        page.get_by_text("使用 Digits 开始", exact=False).wait_for()
        assert page.locator("html").get_attribute("lang") == "zh-CN"
        page.get_by_text("0 运行中", exact=True).wait_for()
        evidence(page, "zh-01-home-dark")
        click("切换明暗主题")
        page.wait_for_selector('html[data-theme="light"]')
        evidence(page, "zh-02-home-light")
        click("切换明暗主题")

        nav("数据集")
        labelled("原始特征投影").wait_for(timeout=65000)
        evidence(page, "zh-03-data")
        click("添加数据")
        labelled("本机文件或目录").fill(str(tmp_path / "missing.csv"))
        click("索引文件")
        expect("请选择已经存在的本地路径。")
        click("关闭")
        local = tmp_path / "花瓣.csv"
        local.write_text("text,label\n" + "leaf,green\nrose,pink\n" * 8)
        click("添加数据")
        labelled("本机文件或目录").fill(str(local))
        click("索引文件")
        expect("已完成")
        click("关闭")
        selector = labelled("当前数据集")
        selector.select_option(label=selector.locator("option").filter(has_text="花瓣.csv").inner_text())
        click("质检")
        expect("green")
        selector.select_option("digits")

        nav("模型")
        click("运行预检")
        expect("预检报告")
        page.get_by_text("PetalNet", exact=True).first.wait_for()
        evidence(page, "zh-04-model")
        page.get_by_role("link", name="配置实验").click()
        labelled("实验名称").fill("简体 · First run")
        labelled("训练轮数").fill("1")
        # Switching before submission preserves the current editor and config.
        click("切换为英文")
        assert labelled("Run name").input_value() == "简体 · First run"
        assert labelled("Epochs").input_value() == "1"
        assert page.locator("html").get_attribute("lang") == "en"
        click("Switch to Simplified Chinese")
        assert labelled("训练轮数").input_value() == "1"
        assert page.evaluate("localStorage.getItem('flora-language')") == "zh-CN"
        evidence(page, "zh-05-train")
        with page.expect_request(
            lambda request: request.method == "POST" and request.url.endswith("/api/runs")
        ) as req:
            click("开始训练")
        config = req.value.post_data_json["config"]
        assert config["name"] == "简体 · First run"
        assert config["dataset"] == "digits"
        assert config["model"]["name"] == "PetalNet"
        expect("已完成")
        page.locator(".uplot canvas").first.wait_for()
        evidence(page, "zh-06-experiment")
        click("日志")
        page.locator(".terminal").get_by_text("INFO", exact=False).first.wait_for()
        click("切换为英文")
        assert page.get_by_role("button", name="Logs", exact=True).evaluate(
            "(e) => e.classList.contains('selected')"
        )
        page.reload()
        expect("completed")
        assert page.locator("html").get_attribute("lang") == "en"
        click("Switch to Simplified Chinese")
        expect("已完成")
        page.reload()
        expect("已完成")
        assert page.locator("html").get_attribute("lang") == "zh-CN"

        page.get_by_role("link", name="打开权重").click()
        click("开始预测")
        page.get_by_alt_text("Grad-CAM", exact=True).wait_for(timeout=60000)
        evidence(page, "zh-07-predict")
        click("评估")
        click("评估整个测试集")
        page.get_by_role("table", name="混淆矩阵").wait_for(timeout=60000)
        evidence(page, "zh-08-eval")
        nav("系统")
        expect("主机活动")
        evidence(page, "zh-09-system")
        page.set_viewport_size({"width": 390, "height": 844})
        for route in ("", "datasets", "models", "train", "experiments", "playground", "system"):
            page.evaluate("route => location.hash = route", route)
            page.wait_for_timeout(350)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), route
            if route in ("", "train"):
                evidence(page, "zh-mobile-" + (route or "home"))
        assert not errors, errors
        context.close()
        chromium.close()
