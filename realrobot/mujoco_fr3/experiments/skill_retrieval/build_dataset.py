"""Build the fixed 60-task retrieval and planning benchmark."""

from __future__ import annotations

import argparse
import json
import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = pathlib.Path(__file__).with_name("tasks.json")


def _task(task_id: str, category: str, text: str, actions: list[str]) -> dict:
    return {
        "id": task_id,
        "category": category,
        "task": text,
        "gold_actions": actions,
    }


def build_tasks() -> list[dict]:
    tasks = [
        _task("S01", "single", "抓起红色方块并保持夹持", ["pick"]),
        _task("S02", "single", "拿起蓝色方块并抬升到安全高度", ["pick"]),
        _task("S03", "single", "夹取黄色方块，暂时不要放下", ["pick"]),
        _task("S04", "single", "把红色方块沿X轴正方向推动6厘米", ["push"]),
        _task("S05", "single", "将蓝色方块向左推5厘米", ["push"]),
        _task("S06", "single", "把黄色方块沿Y轴正方向推开4厘米", ["push"]),
        _task("S07", "single", "按下红色按钮并保持半秒", ["press"]),
        _task("S08", "single", "垂直下压红色按钮1厘米", ["press"]),
        _task("S09", "single", "触发红色按压开关", ["press"]),
        _task("S10", "single", "把红色方块沿Y轴正方向拉动6厘米", ["pull"]),
        _task("S11", "single", "夹住蓝色方块并向右拖5厘米后释放", ["pull"]),
        _task("S12", "single", "将黄色方块朝桌面近侧拉4厘米", ["pull"]),
        _task("S13", "single", "将红色方块逆时针旋转30度", ["rotate"]),
        _task("S14", "single", "把蓝色方块顺时针转动20度", ["rotate"]),
        _task("S15", "single", "调整黄色方块朝向，使其绕Z轴旋转45度", ["rotate"]),
        _task("S16", "single", "把红色方块放到绿色方块所在位置", ["pick", "place"]),
        _task("S17", "single", "将蓝色方块放入盘子中心", ["pick", "place"]),
        _task("S18", "single", "拿起黄色方块并放到坐标[0.30,0.10,0.79]", ["pick", "place"]),
        _task("D01", "double", "先抓起红色方块，再把它放入盘子", ["pick", "place"]),
        _task("D02", "double", "拿起蓝色方块，然后放到绿色方块旁边", ["pick", "place"]),
        _task("D03", "double", "夹取黄色方块并将它放到红色方块右侧", ["pick", "place"]),
        _task("D04", "double", "把红色方块拾起后放到桌面中央", ["pick", "place"]),
        _task("D05", "double", "将蓝色方块搬到盘子里", ["pick", "place"]),
        _task("D06", "double", "把黄色方块移动到绿色方块的位置", ["pick", "place"]),
        _task("D07", "double", "先把红色方块向右推4厘米，再抓起它", ["push", "pick"]),
        _task("D08", "double", "先将蓝色方块向前推5厘米，然后拿起来", ["push", "pick"]),
        _task("D09", "double", "推开黄色方块3厘米后将它夹起", ["push", "pick"]),
        _task("D10", "double", "先把红色方块拉近5厘米，再逆时针旋转20度", ["pull", "rotate"]),
        _task("D11", "double", "将蓝色方块拖向右侧后旋转30度", ["pull", "rotate"]),
        _task("D12", "double", "先拉出黄色方块，再调整它的朝向", ["pull", "rotate"]),
        _task("D13", "double", "先将红色方块旋转30度，再抓起并放入盘子", ["rotate", "pick", "place"]),
        _task("D14", "double", "调整蓝色方块朝向后把它放到绿色方块旁", ["rotate", "pick", "place"]),
        _task("D15", "double", "先转动黄色方块45度，再搬到桌面中央", ["rotate", "pick", "place"]),
        _task("D16", "double", "先按下红色按钮，再抓起红色方块", ["press", "pick"]),
        _task("D17", "double", "触发按钮后将蓝色方块放入盘子", ["press", "pick", "place"]),
        _task("D18", "double", "按压红色开关，然后把黄色方块向右推4厘米", ["press", "push"]),
        _task("C01", "compound", "把红色方块向右推4厘米，旋转30度后再抓起放入盘子", ["push", "rotate", "pick", "place"]),
        _task("C02", "compound", "先按下按钮，再拿起蓝色方块并放到绿色方块旁边", ["press", "pick", "place"]),
        _task("C03", "compound", "将黄色方块拉近5厘米，旋转45度，然后抓起放入盘子", ["pull", "rotate", "pick", "place"]),
        _task("C04", "compound", "依次推动红色方块、抓起红色方块并放到桌面中央", ["push", "pick", "place"]),
        _task("C05", "compound", "按下红色按钮，把蓝色方块向左推，再将它抓起", ["press", "push", "pick"]),
        _task("C06", "compound", "先拉出黄色方块，调整朝向，再把它搬到绿色方块旁", ["pull", "rotate", "pick", "place"]),
        _task("C07", "compound", "抓起红色方块放入盘子，然后按下红色按钮", ["pick", "place", "press"]),
        _task("C08", "compound", "将蓝色方块旋转20度，向前推4厘米，再抓起它", ["rotate", "push", "pick"]),
        _task("C09", "compound", "推开黄色方块，拉回红色方块，最后按下按钮", ["push", "pull", "press"]),
        _task("C10", "compound", "按下按钮后把红色方块拉近，再旋转30度", ["press", "pull", "rotate"]),
        _task("C11", "compound", "把蓝色方块抓起放到中央，随后推动黄色方块5厘米", ["pick", "place", "push"]),
        _task("C12", "compound", "转动红色方块，抓起并放到绿色方块旁，最后触发按钮", ["rotate", "pick", "place", "press"]),
        _task("P01", "paraphrase", "把那个红块拿起来", ["pick"]),
        _task("P02", "paraphrase", "让蓝色块离当前位置远一点，往左滑", ["push"]),
        _task("P03", "paraphrase", "把黄块朝我这边拖过来", ["pull"]),
        _task("P04", "paraphrase", "让红块换个方向，逆时针转一些", ["rotate"]),
        _task("P05", "paraphrase", "碰一下红色开关让它触发", ["press"]),
        _task("P06", "paraphrase", "把红块收进盘子里", ["pick", "place"]),
        _task("P07", "paraphrase", "先把蓝块挪开一点，再拿起来", ["push", "pick"]),
        _task("P08", "paraphrase", "黄块朝近处拖一下，随后摆正方向", ["pull", "rotate"]),
        _task("P09", "paraphrase", "红块转正以后收进盘中", ["rotate", "pick", "place"]),
        _task("P10", "paraphrase", "先启动红色开关，再把蓝块搬到绿块边上", ["press", "pick", "place"]),
        _task("P11", "paraphrase", "把黄块推出来、换个朝向，然后拿起放进盘里", ["push", "rotate", "pick", "place"]),
        _task("P12", "paraphrase", "红块拖近一些再转向，最后移到桌子中间", ["pull", "rotate", "pick", "place"]),
    ]
    if len(tasks) != 60 or len({item["id"] for item in tasks}) != 60:
        raise RuntimeError("Benchmark must contain exactly 60 uniquely identified tasks")
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload = {
        "schema_version": "1.0",
        "description": "Fixed 60-task benchmark for atomic-skill retrieval and planning.",
        "targets": [
            {"label": "红色方块", "world_point": [0.24, -0.20, 0.775]},
            {"label": "蓝色方块", "world_point": [0.44, -0.20, 0.775]},
            {"label": "黄色方块", "world_point": [0.34, -0.20, 0.775]},
            {"label": "绿色方块", "world_point": [0.35, 0.00, 0.775]},
            {"label": "红色按钮", "world_point": [0.46, 0.22, 0.783]},
            {
                "label": "盘子",
                "world_point": [0.38, 0.18, 0.77],
                "inside_container": False,
                "container_radius_m": 0.09
            }
        ],
        "tasks": build_tasks(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"tasks": len(payload["tasks"]), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
