import time
import zipfile
from pathlib import Path
from typing import Tuple

import requests

from app.conf.mineru_config import mineru_config
from app.core.logger import logger
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportState
from app.utils.task_utils import TaskCancelledError, is_task_cancelled


class NodePdfToMd(NodeBase):
    """
    节点: 文档转 Markdown (node_pdf_to_md)
    核心任务: 调用 MinerU API，将 PDF / Word 等文档转换为 Markdown。
    MinerU 支持: PDF、DOC/DOCX、PPT/PPTX、XLS/XLSX、图片等。
    输出: state["md_path"] 和 state["md_content"]。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_pdf_to_md"

    def process(self, state: ImportState) -> ImportState:
        """
        入参：task_id、pdf_path、local_dir
        出参：md_path、md_content
        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """

        # 1. 路径有效性校验
        pdf_path_obj, local_dir_obj = self._step01_check_params(state)

        if pdf_path_obj.suffix.lower() == ".docx":
            md_content = self._extract_docx(pdf_path_obj)
            md_path = local_dir_obj / (pdf_path_obj.stem + "_local.md")
            md_path.write_text(md_content, encoding="utf-8")
            state["md_path"] = str(md_path)
            state["md_content"] = md_content
            return state

        try:
            batch_id = self._step02_upload_pdf(pdf_path_obj)
            full_zip_url = self._step03_poll_check_result(batch_id, state["task_id"])
            md_path = self._step04_download_and_unzip(full_zip_url, local_dir_obj, pdf_path_obj.stem)
            md_content = Path(md_path).read_text(encoding="utf-8")
        except TaskCancelledError:
            raise
        except Exception as exc:
            if pdf_path_obj.suffix.lower() != ".pdf":
                raise
            logger.warning("MinerU unavailable; using local PDF text extraction: {}", type(exc).__name__)
            import pymupdf
            with pymupdf.open(pdf_path_obj) as doc:
                pages = [page.get_text().strip() for page in doc]
            md_content = "\n\n".join(page for page in pages if page)
            if not md_content.strip():
                raise RuntimeError("Local PDF text extraction found no text; scanned PDFs require MinerU/OCR") from exc
            md_path = local_dir_obj / (pdf_path_obj.stem + "_local.md")
            md_path.write_text(md_content, encoding="utf-8")
        state["md_path"] = str(md_path)
        state["md_content"] = md_content

        return state

    @staticmethod
    def _extract_docx(path: Path) -> str:
        """Extract paragraphs and tables in document order without sending the file away."""
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        try:
            document = Document(path)
            blocks = []
            for block in document.iter_inner_content():
                if isinstance(block, Paragraph):
                    text = block.text.strip()
                    if not text:
                        continue
                    style = block.style.name if block.style else ""
                    if style.startswith("Heading ") and style[8:].isdigit():
                        text = "#" * min(int(style[8:]), 6) + " " + text
                    blocks.append(text)
                elif isinstance(block, Table):
                    for row in block.rows:
                        cells = [" ".join(cell.text.split()) for cell in row.cells]
                        if any(cells):
                            blocks.append(" | ".join(cells))
            text = "\n\n".join(blocks)
            if not text.strip():
                raise ValueError("文档中没有可提取的文字；图片或扫描件需要 OCR。")
            return text
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError("Word 文档读取失败，请检查文件是否损坏或受密码保护。") from exc

    def _step01_check_params(self, state: ImportState) -> Tuple[Path, Path]:
        """校验文档路径和输出路径"""

        logger.info("1. 路径有效性校验")

        # 1. 路径字符串转为Path对象（比os.path更好用）
        pdf_path_obj = Path(state["pdf_path"])
        local_dir_obj = Path(state["local_dir"])

        # 2. 校验pdf文件是否有效
        if not pdf_path_obj.exists():
            raise ValueError(f"文件不存在：{str(pdf_path_obj)}")
        else:
            logger.info(f"文件有效性校验通过：{str(pdf_path_obj)}")

        # 3. 校验输出文件的放置路径是否存在，不存在则创建
        if not local_dir_obj.exists():
            logger.info(f"输出文件的放置路径不存在，准备创建：{str(local_dir_obj)}")
            # 递归创建目录：parents参数父路径不在则创建，exist_ok参数目录存在时不报异常
            local_dir_obj.mkdir(parents=True, exist_ok=True)
        logger.info(f"输出文件的放置路径有效性校验通过：{str(local_dir_obj)}")

        return pdf_path_obj, local_dir_obj

    def _step02_upload_pdf(self, pdf_path_obj: Path) -> str:
        """上传文档到MinerU并开始解析"""

        logger.info("2. 上传文档到MinerU开始解析")

        # （1）MinerU配置校验
        logger.info("（1）MinerU配置校验")

        if not mineru_config.base_url:
            raise ValueError("MinerU核心配置缺失：MINERU_BASE_URL")
        elif not mineru_config.api_token:
            raise ValueError("MinerU核心配置缺失：MINERU_API_TOKEN")
        else:
            upload_url = f"{mineru_config.base_url}/file-urls/batch"
            token = mineru_config.api_token
            logger.info(f"MinerU核心配置校验通过：MINERU_BASE_URL = {upload_url}, MINERU_API_TOKEN = "
                        f"{'*' * 10 + token[-5:]}")

        # （2）给MinerU发送请求获取上传链接
        logger.info("（2）给MinerU发送请求获取上传链接")

        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }
        data = {
            "files": [
                {"name": pdf_path_obj.name}
            ],
            "model_version": "vlm"
        }

        resp = requests.post(upload_url, headers=header, json=data)
        if resp.status_code != 200:
            raise RuntimeError(f"获取上传链接的请求失败：{resp}")
        result = resp.json()
        if result.get("code") != 0:
            raise RuntimeError(f"请求成功，但获取连接失败：{result}")

        # 批量提取任务 id，可用于批量查询解析结果
        batch_id = result["data"]["batch_id"]
        # 文件上传链接
        upload_url = result["data"]["file_urls"][0]
        logger.info(f"获取上传链接成功：batch_id = {batch_id}, upload_url = {upload_url}")

        # （3）开始上传
        logger.info("（3）开始上传")

        try:
            with open(pdf_path_obj, 'rb') as f:
                resp = requests.put(url=upload_url, data=f, timeout=30)
        except Exception as e:
            raise RuntimeError(f"文件上传出现异常：{e}")

        if resp.status_code != 200:
            raise RuntimeError(f"文件上传的请求失败：{resp}")
        logger.info("文件上传成功")

        return batch_id

    def _step03_poll_check_result(self, batch_id: str, task_id: str) -> str:
        """轮询查看解析进度"""

        logger.info("3. 轮询查看解析进度")

        # （1）配置轮询策略
        logger.info("（1）配置轮询策略")

        poll_url = f"{mineru_config.base_url}/extract-results/batch/{batch_id}"
        token = mineru_config.api_token
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }
        # 记录开始时间
        start_time = time.time()
        # 全部轮询的最大超时时间：10m
        timeout_seconds = 600
        # 轮询间隔时间：每隔3s轮询一次
        poll_interval = 3
        logger.info(f"轮询策略配置完成：获取解析结果url = {poll_url}，解析最大时长 = {timeout_seconds}s")

        # （2）开始轮询直至响应中的状态为"done"
        logger.info("（2）开始轮询直至响应中的状态为\"done\"")

        while True:
            # 每轮轮询前检查用户是否手动停止
            if is_task_cancelled(task_id):
                raise TaskCancelledError(f"任务 {task_id} 已被用户手动停止")

            elapsed_time = time.time() - start_time

            # 判断总解析时长是否已经超过最大限制时长
            if elapsed_time > timeout_seconds:
                raise TimeoutError("PDF解析超时")

            # 发起请求查看解析结果
            resp = requests.get(poll_url, headers=header, timeout=10)

            # 对请求结果进行校验
            if resp.status_code != 200:
                raise RuntimeError(f"查询解析结果的请求失败：{resp}")
            result = resp.json()
            if result.get("code") != 0:
                raise RuntimeError(f"请求成功，但查询解析结果失败：{result}")

            # 查看请求结果
            extract_result = result["data"]["extract_result"][0]
            if extract_result["state"] == "done":
                full_zip_url = extract_result["full_zip_url"]
                if not full_zip_url:
                    raise RuntimeError(f"PDF解析完成，但未返回ZIP包下载链接：总耗时{elapsed_time}s")
                else:
                    logger.info(f"PDF解析成功：ZIP包下载链接{full_zip_url}，总耗时{elapsed_time}s")
                    return full_zip_url
            elif extract_result["state"] == "failed":
                raise RuntimeError(f"PDF解析失败：总耗时{elapsed_time}s，失败原因{extract_result['err_msg']}")
            else:
                logger.info(f"PDF解析中：已耗时{elapsed_time}s...")
                time.sleep(poll_interval)

    def _step04_download_and_unzip(self, full_zip_url: str, local_dir_obj: Path, pdf_stem: str) -> Path:
        """下载ZIP包并解压提取MD文件"""
        logger.info("4. 下载ZIP包并解压提取MD文件")

        # （1）下载ZIP包到输出文件的放置路径
        logger.info("（1）下载ZIP包到输出文件的放置路径")

        resp = requests.get(full_zip_url, timeout=120)

        if resp.status_code != 200:
            raise RuntimeError(f"下载ZIP包的请求失败：{resp}")

        zip_dir_obj = local_dir_obj / f"{pdf_stem}.zip"
        with open(zip_dir_obj, "wb") as f:
            f.write(resp.content)
        logger.info(f"ZIP包下载成功：{zip_dir_obj}")

        # （2）创建解压目录并解压
        logger.info("（2）创建解压目录并解压")
        # Path中的with_xxx方法：用新的替换原来的
        unzip_dir_obj = zip_dir_obj.with_suffix("")
        unzip_dir_obj.mkdir(parents=True, exist_ok=True)

        # 解压
        with zipfile.ZipFile(zip_dir_obj, "r") as f:
            destination = unzip_dir_obj.resolve()
            for member in f.infolist():
                target = (destination / member.filename).resolve()
                if target != destination and destination not in target.parents:
                    raise ValueError("Unsafe ZIP member path")
            f.extractall(destination)
        logger.info(f"解压完成：{unzip_dir_obj}")

        # （3）重命名：full.md -> 原PDF名.md
        logger.info("（3）重命名：full.md -> 原PDF名.md")
        # full.md路径
        full_file_path = unzip_dir_obj / "full.md"
        # pdf_stem.md路径
        md_path = full_file_path.with_stem(pdf_stem)
        full_file_path.rename(md_path)
        logger.info(f"重命名成功：{md_path}")
        return md_path
