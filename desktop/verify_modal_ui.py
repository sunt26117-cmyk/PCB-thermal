"""Exercise modal controls in an isolated Edge session without running a solve."""
import argparse
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from app_desktop import start_server


def exercise(page, out):
    def control(selector):
        return page.locator(selector).first

    def open_editor(selector):
        # Some triggers live inside initially collapsed sections.
        control(selector).evaluate("button => button.click()")

    def capture(selector, name):
        box = control(selector)
        box.wait_for(state="visible")
        assert box.evaluate("""d => {
            const rect = d.getBoundingClientRect();
            const footer = d.querySelector('.modal-foot');
            return rect.top >= 0 && rect.left >= 0 && rect.bottom <= innerHeight + 1 &&
                rect.right <= innerWidth + 1 && (!footer || footer.getBoundingClientRect().bottom <= rect.bottom + 1);
        }"""), selector
        if out:
            box.screenshot(path=out / (name + ".png"), animations="disabled")

    page.wait_for_function("""window.__NATIVE_DESKTOP__ && document.querySelector('#dlgProjectLibrary')
                           && document.querySelector('#dlgPowerModel .modal-caption')""")
    assert page.locator("dialog[data-movable] .modal-dismiss").count() == 6
    open_editor("#tbodySources input[data-col='0']")
    open_editor("#btnInspectorToggle")
    open_editor("#ctxEditPowerModel")
    assert control("#pmSinglePanel").is_visible()
    assert control("#pmSingleTab").evaluate("b => b === document.activeElement")
    control("#pmTRef").fill("38")
    control("#pmSingleTab").press("ArrowRight")
    assert control("#pmCsvPanel").is_visible() and not control("#btnSaveSinglePm").is_visible()
    control("#pmCsvTab").press("Home")
    assert control("#pmTRef").input_value() == "38"
    page.keyboard.press("Escape")
    open_editor("#btnImportPowerCsv")
    assert control("#pmCsvPanel").is_visible()
    assert control("#dlgPowerModel .modal-foot #btnApplyPowerCsv").is_visible()
    capture("#dlgPowerModel", "csv")
    name = control("#pmSrcSelect").input_value()
    control("#txtPowerCsv").fill(f"Ref,Temperature_C,Power_W\n{name},25,1\n{name},125,2")
    control("#btnApplyPowerCsv").click()
    assert control("#pmSinglePanel").is_visible()
    control("#pmTestTemperature").fill("155")
    assert control("#pmTablePreview").get_attribute("data-state") == "warning"
    capture("#dlgPowerModel", "table")
    control("#dlgPowerModel .modal-dismiss").click()

    open_editor("#btnShuntCalc")
    head = control("#dlgShunt .modal-head")
    rect = head.bounding_box()
    page.mouse.move(rect["x"] + 20, rect["y"] + 15)
    page.mouse.down()
    page.mouse.move(1120, 689, steps=3)
    page.mouse.up()
    assert control("#dlgShunt[data-moved]").is_visible()
    page.set_viewport_size({"width": 850, "height": 540})
    page.wait_for_function("document.querySelector('#dlgShunt').getBoundingClientRect().right <= innerWidth")
    capture("#dlgShunt", "drag")
    head.dblclick()
    assert abs(control("#dlgShunt").bounding_box()["x"] - (850 - rect["width"] - 2) / 2) < 2
    page.keyboard.press("Escape")

    open_editor("#btnAddPkg")
    control("#btnCauerPreset6").click()
    assert page.locator("#cauerDiagram g").count() == 6
    stage = control("#tbodyCauerStages .cauer-in")
    stage.fill("0")
    assert control("#btnSaveCauer").is_disabled()
    stage.fill("1.2")
    assert control("#btnSaveCauer").is_enabled()
    assert control("#cauerStatus").inner_text() == control("#cauerDiagramTotal").inner_text()
    control("#dlgCauer .modal-content").evaluate("el => el.scrollTop = 0")
    capture("#dlgCauer", "ladder")
    control("#dlgCauer details summary").click()
    control("#cauerLibraryName").fill("Modal test")
    control("#btnCauerLibrarySave").click()
    control("#btnCauerLibraryDelete").click()
    assert control("#plDismiss").evaluate("b => b === document.activeElement")
    capture("#dlgProjectConfirm", "confirm")
    page.keyboard.press("Escape")
    assert control("#btnCauerLibraryDelete").evaluate("b => b === document.activeElement")
    assert stage.input_value() == "1.2"
    control("#btnCauerLibraryDelete").click()
    control("#plConfirm").click()
    page.wait_for_function("document.querySelector('#btnCauerLibraryDelete').disabled")
    page.keyboard.press("Escape")

    page.evaluate("""async () => {
        const { editPadGroup } = await import('/web/source-pads.js');
        editPadGroup({ref:'U1', layer:1, pads:[[3,3,1,2],[6,6,3,3],[8,8,1,1]]},
                     {sources:[], w:20, h:20}, () => false, () => {});
    }""")
    control("#spAll").click()
    assert page.locator("#spRows input:checked").count() == 3
    control("#spNone").click()
    assert control("#spApply").is_disabled()
    control("#spLargest").click()
    assert page.locator("#spRows input:checked").count() == 1
    assert control("#spRows tr:nth-child(2) input").is_checked()
    capture("#sourcePadDialog", "pads")
    control("#sourcePadDialog .modal-dismiss").click()
    page.set_viewport_size({"width": 1160, "height": 720})
    open_editor("#btnThemeToggle")
    open_editor("#btnGuide")
    capture("#dlgGuide", "guide")
    page.keyboard.press("Escape")
    open_editor("#btnOpenHeatsinkWizard")
    capture("#dlgHeatsink", "heatsink")
    page.keyboard.press("Escape")
    control("#fileProfile").set_input_files({
        "name": "power.csv", "mimeType": "text/csv", "buffer": b"time_s,Power_W\n0,1\n1,2\n2,5",
    })
    capture("#dlgProfileImport", "profile")
    page.keyboard.press("Escape")
    open_editor("#btnEcu")
    capture("#ecuDialog", "enclosure")
    control("#ecuDialog .modal-dismiss").click()
    open_editor("#btnSignalIntegrity")
    control("#si-tab-board").click()
    capture("dialog.si-modal", "signal")
    control("#si-close").click()
    open_editor("#btnProjectLibrary")
    capture("#dlgProjectLibrary", "library")
    control("#plNew").click()
    capture("#dlgProjectConfirm", "leave")
    assert control("#plDiscard").is_visible()
    control("#plDiscard").click()
    capture("#dlgProjectEdit", "edit")
    assert control("#plName").evaluate("b => b === document.activeElement")
    page.keyboard.press("Escape")
    control("#plClose").click()
    open_editor("#btnClearProbes")
    assert control("#plDiscard").is_hidden()
    control("#plDismiss").click()
    open_editor("#btnClearSources")
    control("#dlgProjectConfirm .modal-dismiss").click()
    assert page.locator("#tbodySources tr[data-idx]").count() > 0
    open_editor("#btnClearSources")
    control("#plConfirm").click()
    page.wait_for_function("!document.querySelector('#tbodySources tr[data-idx]')")
    # Escape after an accepted action must not reuse the prior "save" value.
    open_editor("#btnClearProbes")
    page.keyboard.press("Escape")
    open_editor("#btnClearProbes")
    control("#plDismiss").click()


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="optional screenshot directory")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
    errors = []
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as root:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        with patch.dict(os.environ, LOCALAPPDATA=root):
            server, port, _ = start_server()
            try:
                page = browser.new_page(viewport={"width": 1160, "height": 720})
                page.set_default_timeout(10000)
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
                exercise(page, args.out)
                assert not errors, errors
                print("PASS modal controls, focus, nested confirmation, Cauer, P(T), pads and viewport")
            except Exception:
                print("Page errors", errors)
                if args.out:
                    page.screenshot(path=args.out / "failure.png")
                raise
            finally:
                browser.close()
                server.shutdown()
                server.server_close()
