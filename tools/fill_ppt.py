"""Write the numbers of a real demo run into the stage-report deck.

  python tools/fill_ppt.py --pptx 阶段汇报_CLIP少样本一致性约束.pptx \
      --demo outputs/demo/20261203-101500 --repo-url https://github.com/<you>/fsclip

Fills (by shape name): demo_table, demo_title, demo_meta, demo_figure_slot
(+ predictions_new_classes.png), repo_url, ev_log. Writes <name>_filled.pptx
unless --out is given. Values come only from <demo>/results.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import os

from pptx import Presentation
from lxml import etree
from pptx.dml.color import RGBColor

A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"

DARK = RGBColor(0x1B, 0x2A, 0x22)


def find(prs, name):
    for slide in prs.slides:
        for sh in slide.shapes:
            if sh.name == name:
                return slide, sh
    raise KeyError(f"shape {name!r} not found -- is this the original deck?")


def find_opt(prs, name):
    try:
        return find(prs, name)
    except KeyError:
        return None, None


def set_text(shape_or_cell, text, color=None, bold=None):
    """Replace text but keep the first run's formatting; '\n' starts new lines."""
    tf = shape_or_cell.text_frame
    p0 = tf.paragraphs[0]
    r0 = p0.runs[0] if p0.runs else p0.add_run()
    for r in p0.runs[1:]:
        r._r.getparent().remove(r._r)
    for p in tf.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    for br in p0._p.findall(f"{A}br"):
        p0._p.remove(br)
    if color is not None:
        r0.font.color.rgb = color
    if bold is not None:
        r0.font.bold = bold
    lines = text.split("\n")
    r0.text = lines[0]
    prev = r0._r
    for line in lines[1:]:  # extra lines: <a:br/> + a copy of the formatted run
        br = etree.SubElement(p0._p, f"{A}br")
        rpr = prev.find(f"{A}rPr")
        if rpr is not None:
            br.append(copy.deepcopy(rpr))
        prev.addnext(br)
        r = copy.deepcopy(r0._r)
        r.find(f"{A}t").text = line
        br.addnext(r)
        prev = r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pptx", required=True)
    ap.add_argument("--demo", default=None, help="outputs/demo/<timestamp> directory (optional: omit to only set --repo-url)")
    ap.add_argument("--repo-url", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    prs = Presentation(a.pptx)
    if a.repo_url:
        _, ru = find_opt(prs, "repo_url")
        if ru is not None:
            set_text(ru, a.repo_url)
    if not a.demo:
        out = a.out or a.pptx
        prs.save(out)
        print(f"wrote {out} (repo url only)")
        return
    res = json.load(open(os.path.join(a.demo, "results.json"), encoding="utf-8"))
    rows = res["rows"]
    lam = res["args"]["lam"]

    _, tbl = find(prs, "demo_table")
    t = tbl.table
    labels = ["Zero-shot CLIP", "CoOp (λ=0)", f"本方法 (λ={lam:g})"]
    for i, r in enumerate(rows[:3], start=1):
        set_text(t.cell(i, 0), labels[i - 1])
        vals = [r["base_acc"], r["new_acc"], r["hm"]]
        for j, v in enumerate(vals, start=1):
            set_text(t.cell(i, j), f"{v:.2f}", DARK, bold=(i == 3))
        set_text(t.cell(i, 4), "—" if r["train_time_s"] == 0 else f"{r['train_time_s']:.1f}", DARK)

    _, title = find(prs, "demo_title")
    set_text(title, f"Demo 实测结果（{res['dataset']} · K={res['shots']} · 种子 {res['seed']} · {res['epochs']} 轮）")

    env = res["env"]
    stamp = os.path.basename(os.path.normpath(a.demo))
    mem = rows[2].get("device_mem_mb")
    meta = (f"运行时间 {env['time']} · 设备 {env['device']} · torch {env['torch']} · commit {env['git_commit']}\n"
            f"测试集：基础类 {res['n_test_base']} 张 / 新类 {res['n_test_new']} 张 · 划分 {res['split_source']}"
            + (f" · 训练内存 {mem:.0f} MB" if mem else "") + "\n"
            f"日志 outputs/demo/{stamp}/demo.log · 结果 results.json")
    _, m = find(prs, "demo_meta")
    set_text(m, meta)

    _, ev = find_opt(prs, "ev_log")
    if ev is not None:
        set_text(ev, f"outputs/demo/{stamp}/demo.log\n含时间、设备、torch 版本、commit {env['git_commit']}")

    _, tk = find_opt(prs, "demo_takeaway")
    if tk is not None and len(rows) >= 3:
        zs, coop, ours = rows[0], rows[1], rows[2]
        gap = ours["new_acc"] - zs["new_acc"]
        set_text(tk, f"相对 CoOp：新类 {ours['new_acc'] - coop['new_acc']:+.2f}，基础类 "
                     f"{ours['base_acc'] - coop['base_acc']:+.2f}，HM {ours['hm'] - coop['hm']:+.2f}；"
                     f"新类比零样本{'低' if gap < 0 else '高'} {abs(gap):.2f}。"
                     f"单种子结果，仅作可行性验证。")
    fig = os.path.join(a.demo, "predictions_new_classes.png")
    if os.path.isfile(fig):
        slide, slot = find(prs, "demo_figure_slot")
        _, hint = find_opt(prs, "demo_figure_hint")
        if hint is not None:
            hint._element.getparent().remove(hint._element)
        from PIL import Image

        with Image.open(fig) as im:
            iw, ih = im.size
        pad = int(slot.width * 0.03)
        bw, bh = slot.width - 2 * pad, slot.height - 2 * pad
        scale = min(bw / iw, bh / ih)
        w, h = int(iw * scale), int(ih * scale)
        pic = slide.shapes.add_picture(fig, slot.left + (slot.width - w) // 2, slot.top + (slot.height - h) // 2, w, h)
        pic.name = "demo_figure"

    out = a.out or os.path.splitext(a.pptx)[0] + "_filled.pptx"
    prs.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
