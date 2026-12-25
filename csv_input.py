"""Validate CSV records for opinion analysis."""

import csv
from datetime import datetime, timedelta
import io
import re

import pandas as pd


REQUIRED = ("日期", "话题", "平台", "情感倾向", "舆情内容")
OPTIONAL = ("行业", "地域")
MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 30_000
DATE_PATTERN = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?")


def load_opinion_csv(content):
    if len(content) > MAX_BYTES:
        raise ValueError("文件超过 5 MB，请拆分后上传。")
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            decoded = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("无法读取编码，请另存为 UTF-8 CSV。")

    reader = csv.reader(io.StringIO(decoded, newline=""), strict=True)
    try:
        headers = [value.strip() for value in next(reader, [])]
        missing = set(REQUIRED) - set(headers)
        if missing:
            raise ValueError("缺少必填列：" + "、".join(sorted(missing)))
        if len(headers) != len(set(headers)):
            raise ValueError("表头存在重复列名。")
        records, errors = [], []
        for number, values in enumerate(reader, 1):
            if number > MAX_ROWS:
                raise ValueError("数据超过 30,000 条，请拆分后上传。")
            if not values:
                continue
            try:
                record = _read_record(headers, values, number)
            except ValueError as exc:
                errors.append(f"记录 {number}：{exc}")
                if len(errors) == 5:
                    break
            else:
                records.append(record)
    except csv.Error as exc:
        raise ValueError(f"CSV 格式有误，请检查第 {reader.line_num} 行附近的引号和分隔符。") from exc
    if errors:
        raise ValueError("；".join(errors))
    if not records:
        raise ValueError("文件里没有可研判的记录。")
    return pd.DataFrame.from_records(records)


def _read_record(headers, values, number):
    if len(headers) != len(values):
        raise ValueError("列数与表头不一致。")
    row = dict(zip(headers, (value.strip() for value in values)))
    blanks = [name for name in REQUIRED if not row[name]]
    if blanks:
        raise ValueError("必填内容为空：" + "、".join(blanks))
    if row["情感倾向"] not in ("正面", "中性", "负面"):
        raise ValueError("情感倾向只接受正面、中性、负面。")
    raw_date = row["日期"]
    if not DATE_PATTERN.fullmatch(raw_date):
        raise ValueError("日期请填写 YYYY-MM-DD，可附本地时间。")
    try:
        date = pd.to_datetime(raw_date, format="mixed")
        if not 1900 <= date.year <= 2100:
            raise ValueError
    except (ValueError, OverflowError) as exc:
        raise ValueError("日期无效，支持 1900 至 2100 年的日期。") from exc
    record = {name: row[name] for name in REQUIRED}
    record["日期"] = date
    record.update({name: row[name] for name in OPTIONAL if name in row})
    record["CSV记录号"] = number
    return record


def sample_csv():
    """Build a deterministic sample where the last day gains exactly 20 posts."""
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow([*REQUIRED, *OPTIONAL])
    start = datetime(2026, 12, 1)
    for offset in range(14):
        day = start + timedelta(days=offset)
        for index in range(21 if offset == 13 else 1):
            writer.writerow([day.date().isoformat(), "耕地保护", "示例平台", "中性",
                             f"模拟巡查记录 {offset + 1}-{index + 1}，核对耕地保护措施。",
                             "土地资源", "示例地区"])
    return output.getvalue().encode("utf-8-sig")
