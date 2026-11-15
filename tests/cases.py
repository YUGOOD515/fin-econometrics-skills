"""Regression-suite cases: a do-file plus the folder its data lives in.

Public cases ship their do-file under tests/cases/ and use data in this repo.
Paper cases use the authors' replication packages, which are not redistributed: point EK_PAPERS_DIR at the folder
that holds them (default: ../../04-计量经济学/stata/论文 next to this repo). Missing packages are skipped.
"""
from __future__ import annotations

import os
from pathlib import Path

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent

# name -> (root, do-file relative to root, data dir relative to root or None = do-file's folder)
CASES: dict[str, tuple[str, str, str | None]] = {
    # public
    "ajr2001": ("tests", "cases/ajr2001.do", "data/ajr"),
    "textbook": ("tests", "cases/textbook.do", "../evals/data"),
    "panel_abdata": ("tests", "cases/panel_abdata.do", "../evals/v03"),
    "did_mpdta": ("tests", "cases/did_mpdta.do", "../evals/v03"),
    # batch 3 (synthetic data, tests/data/gen_synthetic.py)
    "ts_models": ("tests", "cases/ts_models.do", "data/ts"),
    "sel_models": ("tests", "cases/sel_models.do", "data/sel"),
    "gls_models": ("tests", "cases/gls_models.do", "data/gls"),
    "data_cmds": ("tests", "cases/data_cmds.do", "data/gls"),
    "iv_liml": ("tests", "cases/iv_liml.do", "data/iv"),
    # authors' replication packages (《中国工业经济》/《世界经济》)
    "li_yuhua": ("papers", "人工智能技术应用如何影响企业创新/李玉花+附件上传/程序.do", None),
    "sun_zao": ("papers", "工业智能化、劳动力技能结构与行业收入差距/孙早+附件上传/程序.do", None),
    "li_jing": ("papers", "智能化转型、技能适配与就业结构分化-李静-附件上传/程序.do", None),
    "li_xiaoping": ("papers", "迈向全球共享繁荣-偏向性技术进步适宜性如何缓解收入不平等/李小平/程序.do", None),
    "li_tao": ("papers", "李涛-复现包/1论文最终数据集与程序代码/程序代码.do", None),
    "wang_shuxun": ("papers", "2026-09/王姝勋-知识产权质押融资/pkg/王姝勋+附件上传/程序.do",
                    "2026-09/王姝勋-知识产权质押融资/pkg/王姝勋+附件上传/数据"),
    "xuan_yang": ("papers", "超时加班/宣扬-数据/超时加班与劳动收入份额code.do", None),
}


def papers_dir() -> Path:
    env = os.environ.get("EK_PAPERS_DIR")
    return Path(env) if env else (REPO / ".." / ".." / "04-计量经济学" / "stata" / "论文").resolve()


def case_paths(name: str) -> tuple[Path, Path]:
    root_kind, do_rel, data_rel = CASES[name]
    root = TESTS if root_kind == "tests" else papers_dir()
    do_path = (root / do_rel).resolve()
    if not do_path.exists():
        raise FileNotFoundError(f"{do_path} (set EK_PAPERS_DIR)" if root_kind == "papers" else str(do_path))
    data_dir = (root / data_rel).resolve() if data_rel else do_path.parent
    return do_path, data_dir
