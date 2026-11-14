"""Package the editable skill-retrieval paste draft as a DOCX file."""

from __future__ import annotations

from html import escape
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from bs4 import BeautifulSoup
from lxml import etree
from PIL import Image


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "技能检索预实验_可选粘贴稿.html"
OUTPUT = HERE / "技能检索预实验_可选粘贴稿.docx"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC = "http://schemas.openxmlformats.org/drawingml/2006/picture"
NS = {"w": W, "r": R, "wp": WP, "a": A, "pic": PIC}


def q(ns: str, tag: str) -> str:
    return f"{{{ns}}}{tag}"


def add_text(parent: etree._Element, value: str, bold: bool = False) -> None:
    run = etree.SubElement(parent, q(W, "r"))
    if bold:
        rp = etree.SubElement(run, q(W, "rPr"))
        etree.SubElement(rp, q(W, "b"))
    t = etree.SubElement(run, q(W, "t"))
    t.text = value
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")


def paragraph(body: etree._Element, value: str, style: str = "Normal") -> etree._Element:
    p = etree.SubElement(body, q(W, "p"))
    pp = etree.SubElement(p, q(W, "pPr"))
    etree.SubElement(pp, q(W, "pStyle"), {q(W, "val"): style})
    add_text(p, value)
    return p


def table(body: etree._Element, tag) -> None:
    rows = tag.find_all("tr")
    count = len(rows[0].find_all(["th", "td"], recursive=False))
    width = 9300
    col_width = width // count
    tbl = etree.SubElement(body, q(W, "tbl"))
    pr = etree.SubElement(tbl, q(W, "tblPr"))
    etree.SubElement(pr, q(W, "tblW"), {q(W, "w"): str(width), q(W, "type"): "dxa"})
    borders = etree.SubElement(pr, q(W, "tblBorders"))
    for edge in ("top", "bottom", "insideH"):
        etree.SubElement(borders, q(W, edge), {q(W, "val"): "single", q(W, "sz"): "4", q(W, "color"): "888888"})
    grid = etree.SubElement(tbl, q(W, "tblGrid"))
    for _ in range(count):
        etree.SubElement(grid, q(W, "gridCol"), {q(W, "w"): str(col_width)})
    for row in rows:
        tr = etree.SubElement(tbl, q(W, "tr"))
        for cell in row.find_all(["th", "td"], recursive=False):
            tc = etree.SubElement(tr, q(W, "tc"))
            tcp = etree.SubElement(tc, q(W, "tcPr"))
            etree.SubElement(tcp, q(W, "tcW"), {q(W, "w"): str(col_width), q(W, "type"): "dxa"})
            if cell.name == "th":
                sh = etree.SubElement(tcp, q(W, "shd"))
                sh.set(q(W, "val"), "clear")
                sh.set(q(W, "fill"), "EEF2F5")
            p = etree.SubElement(tc, q(W, "p"))
            add_text(p, cell.get_text(" ", strip=True), bold=cell.name == "th")


def picture(body: etree._Element, path: Path, relationship: str, index: int) -> None:
    with Image.open(path) as im:
        px_width, px_height = im.size
    cx = 5_900_000
    cy = round(cx * px_height / px_width)
    p = etree.SubElement(body, q(W, "p"))
    ppr = etree.SubElement(p, q(W, "pPr"))
    etree.SubElement(ppr, q(W, "jc"), {q(W, "val"): "center"})
    run = etree.SubElement(p, q(W, "r"))
    drawing = etree.SubElement(run, q(W, "drawing"))
    inline = etree.SubElement(drawing, q(WP, "inline"))
    etree.SubElement(inline, q(WP, "extent"), {"cx": str(cx), "cy": str(cy)})
    etree.SubElement(inline, q(WP, "docPr"), {"id": str(index), "name": path.stem})
    graphic = etree.SubElement(inline, q(A, "graphic"))
    data = etree.SubElement(graphic, q(A, "graphicData"), {"uri": PIC})
    pic = etree.SubElement(data, q(PIC, "pic"))
    nv = etree.SubElement(pic, q(PIC, "nvPicPr"))
    etree.SubElement(nv, q(PIC, "cNvPr"), {"id": "0", "name": path.name})
    etree.SubElement(nv, q(PIC, "cNvPicPr"))
    fill = etree.SubElement(pic, q(PIC, "blipFill"))
    etree.SubElement(fill, q(A, "blip"), {q(R, "embed"): relationship})
    stretch = etree.SubElement(fill, q(A, "stretch"))
    etree.SubElement(stretch, q(A, "fillRect"))
    shape = etree.SubElement(pic, q(PIC, "spPr"))
    xfrm = etree.SubElement(shape, q(A, "xfrm"))
    etree.SubElement(xfrm, q(A, "off"), {"x": "0", "y": "0"})
    etree.SubElement(xfrm, q(A, "ext"), {"cx": str(cx), "cy": str(cy)})
    geo = etree.SubElement(shape, q(A, "prstGeom"), {"prst": "rect"})
    etree.SubElement(geo, q(A, "avLst"))


def xml_bytes(root: etree._Element) -> bytes:
    return etree.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)


def main() -> None:
    soup = BeautifulSoup(SOURCE.read_text(encoding="utf-8"), "html.parser")
    doc = etree.Element(q(W, "document"), nsmap=NS)
    body = etree.SubElement(doc, q(W, "body"))
    images: list[Path] = []
    for item in soup.body.children:
        if not getattr(item, "name", None):
            continue
        if item.name in ("h1", "h2", "h3", "p"):
            style = {"h1": "Title", "h2": "Heading1", "h3": "Heading2"}.get(item.name, "Normal")
            if "caption" in item.get("class", []):
                style = "Caption"
            elif "small" in item.get("class", []):
                style = "Small"
            paragraph(body, item.get_text(" ", strip=True), style)
        elif item.name == "table":
            table(body, item)
        elif item.name == "img":
            path = (HERE / item["src"]).resolve()
            images.append(path)
            picture(body, path, f"rId{len(images) + 1}", len(images))
    sect = etree.SubElement(body, q(W, "sectPr"))
    etree.SubElement(sect, q(W, "pgSz"), {q(W, "w"): "11906", q(W, "h"): "16838"})
    etree.SubElement(sect, q(W, "pgMar"), {q(W, "top"): "1250", q(W, "bottom"): "1150", q(W, "left"): "1250", q(W, "right"): "1250", q(W, "header"): "650", q(W, "footer"): "650", q(W, "gutter"): "0"})

    styles = etree.Element(q(W, "styles"), nsmap={"w": W})
    names = [("Normal", 21, False), ("Title", 34, True), ("Heading1", 26, True), ("Heading2", 23, True), ("Caption", 18, False), ("Small", 17, False)]
    for name, size, bold in names:
        st = etree.SubElement(styles, q(W, "style"), {q(W, "type"): "paragraph", q(W, "styleId"): name})
        etree.SubElement(st, q(W, "name"), {q(W, "val"): name})
        ppr = etree.SubElement(st, q(W, "pPr"))
        if name.startswith("Heading"):
            etree.SubElement(ppr, q(W, "keepNext"))
        etree.SubElement(ppr, q(W, "spacing"), {q(W, "before"): "90", q(W, "after"): "110", q(W, "line"): "330", q(W, "lineRule"): "auto"})
        if name in ("Title", "Caption"):
            etree.SubElement(ppr, q(W, "jc"), {q(W, "val"): "center"})
        rp = etree.SubElement(st, q(W, "rPr"))
        etree.SubElement(rp, q(W, "rFonts"), {q(W, "ascii"): "Arial", q(W, "hAnsi"): "Arial", q(W, "eastAsia"): "SimSun"})
        etree.SubElement(rp, q(W, "sz"), {q(W, "val"): str(size)})
        if bold:
            etree.SubElement(rp, q(W, "b"))

    rels = etree.Element("Relationships", nsmap={None: "http://schemas.openxmlformats.org/package/2006/relationships"})
    etree.SubElement(rels, "Relationship", {"Id": "rId1", "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles", "Target": "styles.xml"})
    for i, image in enumerate(images, start=2):
        etree.SubElement(rels, "Relationship", {"Id": f"rId{i}", "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", "Target": f"media/{image.name}"})
    root_rels = b'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'''
    types = b'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>'''
    with ZipFile(OUTPUT, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", types)
        archive.writestr("_rels/.rels", root_rels)
        archive.writestr("word/document.xml", xml_bytes(doc))
        archive.writestr("word/styles.xml", xml_bytes(styles))
        archive.writestr("word/_rels/document.xml.rels", xml_bytes(rels))
        for image in images:
            archive.write(image, f"word/media/{image.name}")
    print(OUTPUT)


if __name__ == "__main__":
    main()
