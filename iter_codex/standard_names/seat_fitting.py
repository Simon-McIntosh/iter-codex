"""Write a measured seat's configuration and source calibration together."""

from __future__ import annotations

import re
from pathlib import Path


def isolate_population(rows: list[dict], key: str, question: str, maximum: int):
    """Keep the labels whose identities the question-isolation guard permits."""
    from iter_codex.standard_names import reader_measurement as measurement

    names = tuple(dict.fromkeys(row[key] for row in rows))
    excluded = []
    for name in names:
        try:
            measurement.validate_question(
                measurement.Population((name,), (0,)),
                measurement.QuestionForm("whole-rule", question),
            )
        except measurement.QuestionQuotesScoredName:
            pattern = rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])"
            sentences = re.split(r"(?<=[.!?])\s+|\n\n+", question)
            sentence = next(text for text in sentences if re.search(pattern, text))
            excluded.append(
                {
                    "name": name,
                    "reason": "the live question text contains the scored name",
                    "rules_sentence": " ".join(sentence.split()),
                }
            )
    if len(excluded) > maximum:
        raise ValueError(f"{len(excluded)} isolation exclusions exceed {maximum}")
    refused = {row["name"] for row in excluded}
    retained = [row for row in rows if row[key] not in refused]
    kept_names = tuple(name for name in names if name not in refused)
    measurement.validate_question(
        measurement.Population(kept_names, tuple(0 for _ in kept_names)),
        measurement.QuestionForm("whole-rule", question),
    )
    return retained, {
        "rows_before": len(rows),
        "rows_after": len(retained),
        "identities_before": len(names),
        "identities_after": len(kept_names),
        "excluded": excluded,
    }


def apply_fit(
    *,
    section: str,
    source: Path,
    symbol: str,
    threshold: float,
    rules_version: str,
    question_sha256: str,
    threshold_constant: str | None = None,
    fallback_accessor: str | None = None,
) -> None:
    """Apply fitting output, refusing ambiguous source or configuration targets."""
    root = Path(__file__).resolve().parents[2]
    config = root / "pyproject.toml"
    text = config.read_text()
    pattern = rf"(\[tool\.iter-codex\.{re.escape(section)}\]\n)(.*?)(?=\n\[|\Z)"
    found = re.search(pattern, text, flags=re.S)
    if found is None:
        raise ValueError(f"missing configuration section {section}")
    block, count = re.subn(
        r"^threshold = .+$", f"threshold = {threshold!r}", found[2], flags=re.M
    )
    if count != 1:
        raise ValueError(f"expected one configured threshold for {section}")
    config_text = text[: found.start(2)] + block + text[found.end(2) :]

    text = source.read_text()
    pattern = rf"^{re.escape(symbol)} = SeatCalibration\(\n.*?^\)"
    found = re.search(pattern, text, flags=re.S | re.M)
    if found is None:
        raise ValueError(f"missing calibration {symbol}")
    block = found[0]
    values = {"rules_version": rules_version, "question_sha256": question_sha256}
    if threshold_constant is None:
        values["threshold"] = threshold
    for field, value in values.items():
        block, count = re.subn(
            rf"^    {field}=.+,$", f"    {field}={value!r},", block, flags=re.M
        )
        if count != 1:
            raise ValueError(f"expected one {field} in {symbol}")
    source_text = text[: found.start()] + block + text[found.end() :]
    if threshold_constant:
        source_text, count = re.subn(
            rf"^{re.escape(threshold_constant)} = .+$",
            f"{threshold_constant} = {threshold!r}",
            source_text,
            flags=re.M,
        )
        if count != 1:
            raise ValueError(f"missing threshold constant {threshold_constant}")
    if fallback_accessor:
        settings = root / "iter_codex/settings.py"
        settings_text = settings.read_text()
        pattern = rf"(^def {re.escape(fallback_accessor)}\(\).*?)(?=\n\ndef |\Z)"
        found = re.search(pattern, settings_text, flags=re.S | re.M)
        if found is None:
            raise ValueError(f"missing settings accessor {fallback_accessor}")
        block, count = re.subn(
            r'(section.get\("threshold", )[^)]+(\))',
            lambda match: match[1] + repr(threshold) + match[2],
            found[1],
        )
        if count != 1:
            raise ValueError(f"expected one fallback in {fallback_accessor}")
        block = re.sub(r"→ ``[0-9.]+``", "→ the recorded seat bar", block)
        settings.write_text(
            settings_text[: found.start()] + block + settings_text[found.end() :]
        )
    source.write_text(source_text)
    config.write_text(config_text)
