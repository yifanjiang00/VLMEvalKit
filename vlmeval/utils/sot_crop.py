from __future__ import annotations

import ast
import hashlib
import os
import re
from pathlib import Path
from typing import Any

from PIL import Image


SOT_TOKEN_RE = re.compile(r'<sot>\s*\[([^\]]+)\]\s*<eot>', re.IGNORECASE | re.DOTALL)


def extract_sot_tokens(text: str) -> list[str]:
    return [match.group(0).strip() for match in SOT_TOKEN_RE.finditer(text or '')]


def safe_eval_number(expr: str) -> float:
    tree = ast.parse(expr.strip(), mode='eval')

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left = visit(node.left)
            right = visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if right == 0:
                raise ZeroDivisionError(f'Division by zero in coordinate expression: {expr}')
            return left / right
        raise ValueError(f'Unsupported numeric expression: {expr}')

    return visit(tree)


def parse_sot_token(token: str) -> tuple[list[float], list[str]]:
    match = SOT_TOKEN_RE.fullmatch(token.strip())
    if match is None:
        raise ValueError(f'Invalid SOT token: {token}')

    raw_parts = [part.strip() for part in match.group(1).split(',')]
    if len(raw_parts) != 4:
        raise ValueError(f'Invalid SOT token, expected 4 coordinates: {token}')
    return [safe_eval_number(part) for part in raw_parts], raw_parts


def clamp_box(coords: list[float], width: int, height: int) -> tuple[tuple[int, int, int, int], bool]:
    normalized = all(0 <= value <= 1 for value in coords)
    x_min, y_min, x_max, y_max = coords

    if normalized:
        x_min *= width
        x_max *= width
        y_min *= height
        y_max *= height

    x_min_i = int(round(x_min))
    y_min_i = int(round(y_min))
    x_max_i = int(round(x_max))
    y_max_i = int(round(y_max))

    x_min_i = max(0, min(x_min_i, width - 1))
    x_max_i = max(1, min(x_max_i, width))
    y_min_i = max(0, min(y_min_i, height - 1))
    y_max_i = max(1, min(y_max_i, height))

    if x_max_i <= x_min_i:
        x_max_i = min(width, x_min_i + 1)
    if y_max_i <= y_min_i:
        y_max_i = min(height, y_min_i + 1)

    return (x_min_i, y_min_i, x_max_i, y_max_i), normalized


def default_crop_dir() -> Path:
    return Path(os.environ.get('VLMEVAL_SOT_CROP_DIR', '/tmp/vlmeval_sot_crops')).expanduser()


def crop_sot_token(image_path: str | Path, token: str, output_dir: str | Path | None = None) -> tuple[str, dict[str, Any]]:
    source = Path(str(image_path).replace('file://', '', 1)).expanduser()
    if not source.exists():
        raise FileNotFoundError(f'Image not found for SOT crop: {source}')

    out_root = Path(output_dir).expanduser() if output_dir is not None else default_crop_dir()
    digest = hashlib.sha1(f'{source.resolve()}|{token}'.encode('utf-8')).hexdigest()
    out_dir = out_root / digest[:2]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{digest}.png'

    with Image.open(source) as image:
        current = image.convert('RGB')
        coords, raw_parts = parse_sot_token(token)
        box, normalized = clamp_box(coords, current.width, current.height)
        crop = current.crop(box)
        crop.save(out_path)
        output_size = [crop.width, crop.height]
        input_size = [current.width, current.height]

    info = {
        'operation': 'sot_crop',
        'token': token,
        'source_image': str(source),
        'crop_image': str(out_path),
        'raw_coordinates': raw_parts,
        'coordinate_order': 'x_min,y_min,x_max,y_max',
        'parsed_coordinates': coords,
        'pixel_box': list(box),
        'used_normalized_coordinates': normalized,
        'input_size': input_size,
        'output_size': output_size,
    }
    return str(out_path), info
