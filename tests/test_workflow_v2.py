import json

import pytest
from browser_support import evidence

pytestmark = pytest.mark.browser


def test_fixed_import_to_training(page, tmp_path):
    p = page

    def button(name):
        return p.get_by_role("button", name=name, exact=True)

    def by_label(name):
        return p.get_by_label(name, exact=True)

    def expect(name):
        p.get_by_text(name, exact=True).first.wait_for(timeout=60000)

    button("Switch to Simplified Chinese").click()
    p.get_by_role("link", name="01 选数据 试用 Digits，或索引你自己的文件。").click()
    path = tmp_path / "官方评论.jsonl"
    metadata = []
    for group, count in (("train", 16), ("val", 4), ("test", 8)):
        for i in range(count):
            metadata.append(
                dict(
                    text=f"{'excellent' if i % 2 else 'terrible'} review",
                    label=i % 2,
                    split=group,
                    uid=f"{group}-{i}",
                )
            )
    path.write_text("".join(json.dumps(row) + "\n" for row in metadata))
    button("添加数据").click()
    by_label("本机文件或目录").fill(str(path))
    by_label("使用已有的划分列").check()
    by_label("划分列").fill("split")
    by_label("唯一行 ID 列（可选）").fill("uid")
    button("索引文件").click()
    expect("已完成")
    button("关闭").click()
    picker = by_label("当前数据集")
    picker.select_option(label=picker.locator("option").filter(has_text="官方评论").inner_text())
    expect("原始划分已锁定")
    counts = by_label("各组样本数")
    assert counts.locator("strong").all_inner_texts() == ["16", "4", "8"]
    evidence(p, "v2-01-fixed-data")

    p.get_by_title("模型", exact=True).click()
    assert button("ByteBloom").get_attribute("aria-pressed") == "true"
    expect("适合当前数据集")
    evidence(p, "v2-02-model-shelf")
    by_label("搜索模型").fill("resnet18")
    button("搜索模型库").click()
    p.get_by_label("模型搜索结果").get_by_role("button", name="resnet18", exact=True).click(
        timeout=60000
    )
    p.locator(".model-fit").filter(has_text="输入类型不同。请检查变换设置，或选择推荐模型。").wait_for()
    by_label("搜索模型").fill("")
    button("ByteBloom").click()
    p.get_by_role("link", name="配置实验").click()

    button("切换模型").click()
    p.get_by_role("dialog").get_by_role("button", name="MeadowMLP", exact=True).click()
    p.get_by_role("link", name="MeadowMLP").wait_for()
    button("切换模型").click()
    p.get_by_role("dialog").get_by_role("button", name="ByteBloom", exact=True).click()
    by_label("实验名称").fill("官方分组 · 首轮")
    by_label("训练轮数").fill("1")
    p.reload()
    assert by_label("实验名称").input_value() == "官方分组 · 首轮"
    assert by_label("训练轮数").input_value() == "1"
    button("预检输入").click()
    expect("预检通过")
    evidence(p, "v2-03-composer")
    with p.expect_request(lambda r: r.method == "POST" and r.url.endswith("/api/runs")) as req:
        button("开始训练").click()
    cfg = req.value.post_data_json["config"]
    assert cfg["name"] == "官方分组 · 首轮"
    assert cfg["model"]["name"] == "ByteBloom"
    expect("已完成")
    p.get_by_role("link", name="打开权重").click()
    button("评估").click()
    button("评估整个测试集").click()
    p.get_by_role("table", name="混淆矩阵").wait_for(timeout=60000)
    counts = p.locator(".stat").filter(has_text="测试样本数")
    assert counts.locator("strong").inner_text() == "8"
    evidence(p, "v2-04-locked-test-eval")
    p.set_viewport_size({"width": 390, "height": 844})
    for label in ("数据集", "模型", "训练", "实验", "推理台", "系统"):
        p.get_by_title(label, exact=True).click()
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), label
        if label == "模型":
            evidence(p, "v2-05-mobile-models")
