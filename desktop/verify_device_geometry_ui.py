"""Verify the shared geometry editor and canvas editing in isolated desktop Edge."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from app_desktop import start_server


def main():
    from playwright.sync_api import expect, sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="optional screenshot directory")
    args = parser.parse_args()
    out = args.out
    if out:
        out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="PCB-geometry-") as temp, sync_playwright() as pw, \
            patch.dict(os.environ, LOCALAPPDATA=temp):
        browser = pw.chromium.launch(channel="msedge", headless=True,
                                     args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"])
        page = browser.new_page(viewport={"width":1440, "height":900}, accept_downloads=True)
        page.set_default_timeout(10000)
        errors = []
        page.on("pageerror", lambda err: errors.append(err.stack))
        server, port, runtime = start_server()
        try:
            runtime.ensure_loaded()
            page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
            page.wait_for_function("window.__NATIVE_DESKTOP__ && !document.querySelector('#btnEcu').disabled")
            page.wait_for_function("document.querySelector('#workProgress').hidden")
            loc = lambda id: page.locator("#"+id)
            source = lambda i: page.locator(f"#tbodySources tr[data-idx='{i}']")
            probe = lambda i: page.locator(f"#tbodyProbes tr[data-idx='{i}']")
            select = lambda row: row.locator("input[data-col='0']").click()
            title = loc("ctxEditTag")
            name_in = loc("ctxEditName")
            fields = [loc("ctxEdit"+key) for key in ("X","Y","W","H")]
            power = loc("ctxEditPowerModel")
            pads = loc("ctxEditSourcePads")

            def single_line_cards():
                table = page.locator("#tbodySources")
                expect(table.locator("tr[data-idx]")).to_have_count(7)
                expect(table.locator(".edit-pm-btn")).to_have_count(0)
                assert table.evaluate("""table => {
                    const selectors = ["input[data-col='0']", "input[data-col='6']", "input[data-col='1']",
                                       '.edit-cauer-btn', '.del-src-btn'];
                    return [...table.querySelectorAll('tr[data-idx]')].every(row => {
                        const items = selectors.map(s => row.querySelector(s)?.getBoundingClientRect());
                        if (items.some(r => !r?.width || !r?.height)) return false;
                        const middle = items.map(r => (r.top + r.bottom)/2);
                        return Math.max(...middle) - Math.min(...middle) <= 2 &&
                            items.every((r, i) => i === 0 || r.left >= items[i-1].right - 1) &&
                            row.getBoundingClientRect().height <= 44;
                    });
                }""")
                for selector in ("#rightInspector", "#tbodySources"):
                    assert page.locator(selector).evaluate("el => el.scrollWidth <= el.clientWidth + 1"), selector

            def power_for(name, kind):
                expect(power).to_be_visible()
                power.click()
                expect(loc("dlgPowerModel")).to_be_visible()
                expect(loc("pmSrcSelect")).to_have_value(name)
                expect(loc("pmKind")).to_have_value(kind)

            def commit_field(key, value):
                field = loc("ctxEdit"+key)
                field.fill(str(value))
                field.press("Tab")

            def shown(kind, name, values):
                expect(title).to_have_text(kind)
                expect(name_in).to_have_value(name)
                for field, value in zip(fields, values, strict=True):
                    expect(field).to_have_value(str(value))

            def xy_on_canvas(x, y):
                box = loc("canvas2d").bounding_box()
                scale = min((box["width"]-56)/100, (box["height"]-56)/72)
                return (box["x"]+(box["width"]-100*scale)/2+x*scale,
                        box["y"]+(box["height"]-72*scale)/2+(72-y)*scale)

            def probe_columns(columns):
                assert loc("tbodyProbes").evaluate("""(body, columns) => {
                    const rows = [...body.querySelectorAll('tr[data-idx]')].map(row => row.getBoundingClientRect());
                    if (rows.length !== 6 || body.scrollWidth > body.clientWidth + 1) return false;
                    if (columns === 1) return rows.every((r, i) => Math.abs(r.left - rows[0].left) < 1 &&
                        (i === 0 || r.top >= rows[i-1].bottom));
                    return rows.every((r, i) => i % 2 ? r.left > rows[i-1].right &&
                        Math.abs(r.top - rows[i-1].top) < 1 : Math.abs(r.left - rows[0].left) < 1 &&
                        (i === 0 || r.top >= rows[i-1].bottom));
                }""", columns), f"expected {columns} probe column(s)"

            with page.expect_download() as download:
                loc("btnSaveProject").evaluate("el => el.click()")
            original = json.loads(download.value.path().read_text(encoding="utf-8-sig"))
            page.locator('[data-rail="devices"]').click()
            expect(loc("ctxEditBar")).to_be_hidden()
            assert page.locator("#tbodySources [data-col='2'], #tbodyProbes [data-col='2']").count() == 0
            single_line_cards()
            toggle = loc("btnInspectorToggle")
            inspector = loc("rightInspector")
            select(source(0))
            expect(inspector).to_be_hidden()
            expect(toggle).to_have_attribute("aria-expanded", "false")
            toggle.click()
            expect(inspector).to_be_visible()
            expect(toggle).to_have_attribute("aria-expanded", "true")
            loc("btnCloseInspector").click()
            select(source(1))
            expect(inspector).to_be_hidden()
            toggle.click()
            shown("热源","Q2_UL", [22,34,6,5])
            page.locator('[data-inspector-tab="colorbar"]').click()
            select(source(0))
            expect(page.locator('[data-inspector-tab="colorbar"]')).to_have_attribute("aria-selected", "true")
            page.locator('[data-inspector-tab="props"]').click()
            expect(inspector).to_be_visible()
            shown("热源","Q1_UH", [22,50,6,5])
            power_for("Q1_UH", "off")
            loc("pmKind").select_option("alpha")
            loc("pmAlpha").fill("0.0064")
            loc("btnSaveSinglePm").click()
            expect(loc("pmStatus")).to_contain_text("Q1_UH")
            page.keyboard.press("Escape")
            select(source(1))
            power_for("Q2_UL", "off")
            loc("pmKind").select_option("beta")
            loc("pmBeta").fill("0.025")
            loc("btnSaveSinglePm").click()
            expect(loc("pmStatus")).to_contain_text("Q2_UL")
            page.keyboard.press("Escape")
            select(source(0))
            power_for("Q1_UH", "alpha")
            expect(loc("pmAlpha")).to_have_value("0.0064")
            page.keyboard.press("Escape")
            commit_field("X", 23)
            commit_field("W", 7)
            shown("热源","Q1_UH", [23,50,7,5])
            page.mouse.click(*xy_on_canvas(22,34))
            shown("热源","Q2_UL", [22,34,6,5])
            assert source(1).evaluate("el => el.classList.contains('selected')")

            commit_field("X", 24)
            commit_field("Y", 35)
            shown("热源","Q2_UL", [24,35,6,5])

            # Drag through the real canvas and verify Right Inspector stays synchronized.
            page.mouse.move(*xy_on_canvas(24,35))
            page.mouse.down()
            page.mouse.move(*xy_on_canvas(26,37), steps=6)
            page.mouse.up()
            assert abs(float(fields[0].input_value())-26) < .15
            assert abs(float(fields[1].input_value())-37) < .15
            loc("btnUndo").click()
            select(source(1))
            shown("热源","Q2_UL", [24,35,6,5])
            commit_field("W", 8)
            shown("热源","Q2_UL", [24,35,8,5])
            commit_field("W", 6)
            shown("热源","Q2_UL", [24,35,6,5])

            # Invalid values stay local inside #ctxEditError.
            commit_field("W", 0)
            expect(loc("ctxEditError")).not_to_have_text("")
            commit_field("W", 6)
            select(source(1))
            name = source(1).locator("input[data-col='0']")
            name.fill("Q2_EDIT")
            name.press("Tab")
            shown("热源","Q2_EDIT", [24,35,6,5])
            loc("btnUndo").click()

            select(probe(0))
            probe_columns(2)
            expect(power).to_be_hidden()
            expect(pads).to_be_hidden()
            probe_name = probe(0).locator("input[data-col='0']").input_value()
            probe_values = [f.input_value() for f in fields]
            commit_field("H", 4)
            shown("测点", probe_name, [*probe_values[:3], "4"])
            loc("btnUndo").click()
            expect(loc("ctxEditBar")).to_be_hidden()
            select(probe(0))
            shown("测点",probe_name,probe_values)

            layer = probe(0).locator("select.prb-f[data-col='1']")
            layer_original = layer.input_value()
            layer_next = "2" if layer_original != "2" else "3"
            layer.select_option(layer_next)
            expect(layer).to_have_value(layer_next)
            expect(page.locator("#layerStrip .layer-btn.active")).to_have_attribute("data-layer", str(int(layer_next)-1))
            expect(loc("ctxEditLayer")).to_have_value(layer_next)
            shown("测点",probe_name,probe_values)
            name_field = probe(0).locator("input[data-col='0']")
            name_field.fill("P_EDGE_EDIT")
            name_field.press("Tab")
            shown("测点","P_EDGE_EDIT",probe_values)
            neighbor = probe(1).locator("input[data-col='0']").input_value()
            probe(0).locator(".del-prb-btn").click()
            expect(loc("ctxEditBar")).to_be_hidden()
            expect(loc("tbodyProbes").locator("tr[data-idx]")).to_have_count(5)
            expect(name_field).to_have_value(neighbor)
            loc("btnUndo").click()
            expect(name_field).to_have_value("P_EDGE_EDIT")
            expect(layer).to_have_value(layer_next)
            loc("btnUndo").click()
            expect(name_field).to_have_value(probe_name)
            loc("btnUndo").click()
            expect(layer).to_have_value(layer_original)
            probe_columns(2)

            select(source(1))
            source(1).locator(".del-src-btn").click()
            expect(loc("ctxEditBar")).to_be_hidden()
            loc("btnUndo").click()
            select(source(1))
            shown("热源","Q2_UL", [24,35,6,5])
            loc("btnThemeToggle").click()
            page.wait_for_function("document.documentElement.dataset.theme==='light'")
            if out:
                page.screenshot(path=out/"shared-geometry-light.png", animations="disabled")
            page.set_viewport_size({"width":1200,"height":850})
            single_line_cards()
            if out:
                page.screenshot(path=out/"shared-geometry-1200.png", animations="disabled")
            page.set_viewport_size({"width":1080,"height":850})
            select(source(0))
            shown("热源","Q1_UH", [23,50,7,5])
            single_line_cards()
            if out:
                page.screenshot(path=out/"shared-geometry-narrow.png", animations="disabled")

            select(probe(0))
            probe(0).evaluate("el => el.scrollIntoView({block:'center'})")
            probe_columns(2)
            if out:
                page.screenshot(path=out/"probes-two-columns.png", animations="disabled")
            split = loc("splitHandle")
            split.press("Home")
            for _ in range(4):
                split.press("ArrowLeft")
            probe_columns(1)
            if out:
                page.screenshot(path=out/"probes-one-column.png", animations="disabled")
            split.press("Home")
            probe_columns(2)
            select(source(0))

            original["sourcePads"] = {"Q1_UH":[{"dx":-1, "dy":0, "w":1, "h":1},
                                                  {"dx":1, "dy":0, "w":1, "h":1}]}
            loc("fileOpenProject").set_input_files({
                "name":"Desktop geometry reset.json","mimeType":"application/json",
                "buffer":json.dumps(original).encode("utf-8"),
            })
            loc("dlgProjectConfirm").wait_for(state="visible")
            loc("plDiscard").click()
            expect(loc("ctxEditBar")).to_be_hidden()
            select(source(0))
            shown("热源","Q1_UH", [22,50,6,5])
            expect(pads).to_be_visible()
            expect(pads).to_be_enabled()
            expect(fields[0]).to_be_disabled()
            select(source(1))
            assert pads.is_hidden() or pads.is_disabled()
            expect(fields[0]).to_be_enabled()
            assert not errors, errors
            print("PASS source cards, shared P(T) and geometry, probe columns/layer/rename/delete, undo and reload")
        except Exception:
            if out:
                page.screenshot(path=out/"shared-geometry-failure.png", animations="disabled")
            print("PAGE ERRORS", errors)
            raise
        finally:
            page.close()
            browser.close()
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
