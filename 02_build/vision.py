"""Small shared helpers for page-by-page vision parsers."""
from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeVar

import pymupdf
from tqdm import tqdm


T = TypeVar("T")


def render_page_data_url(pdf: Path, page: int, scale: float = 2.2) -> str:
    """Render one 1-based PDF page as a PNG data URL."""
    with pymupdf.open(pdf) as doc:
        if not 1 <= page <= doc.page_count:
            raise ValueError(f"{pdf.name}: page {page} outside range 1-{doc.page_count}")
        pix = doc[page - 1].get_pixmap(
            matrix=pymupdf.Matrix(scale, scale),
            alpha=False,
        )
        data = pix.tobytes("png")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def image_part(image_url: str) -> dict[str, str]:
    return {"type": "input_image", "image_url": image_url, "detail": "high"}


async def extract_pdf_pages(
    pdf: Path,
    semaphore: asyncio.Semaphore,
    extractor: Callable[[int, str | None, str], Awaitable[T]],
    *,
    description: str,
    include_previous: bool = True,
) -> list[tuple[int, T]]:
    """Render target/previous pages and run a source-specific async extractor."""
    with pymupdf.open(pdf) as doc:
        page_count = doc.page_count

    async def run_page(page: int, progress: tqdm) -> tuple[int, T]:
        async with semaphore:
            previous_image = (
                await asyncio.to_thread(render_page_data_url, pdf, page - 1)
                if include_previous and page > 1
                else None
            )
            target_image = await asyncio.to_thread(render_page_data_url, pdf, page)
            result = await extractor(page, previous_image, target_image)
        progress.update(1)
        return page, result

    with tqdm(total=page_count, desc=description, unit="page") as progress:
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(run_page(page, progress))
                for page in range(1, page_count + 1)
            ]
        return [task.result() for task in tasks]
