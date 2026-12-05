#!/usr/bin/env python3
"""Read one facility quantity per shot and return its measured sign.

This script runs on the facility host, where the data system's library is
available, and executes the access code the graph stores on a DataAccess node.
The caller supplies those code strings rather than the script hard-coding an
API, so the same probe serves any facility whose DataAccess template is stored.

Requirements:
- Python 3.8+ (stdlib only except the data system library the templates import)

Usage:
    echo '{"templates": {...}, "reads": [...]}' | python3 convention_probe.py

Input (JSON on stdin):
    {
      "sys_path": ["/analysis/src/eddb"],
      "templates": {
        "imports": "from eddb_pwrapper import eddbWrapper",
        "connection": "db = eddbWrapper('/analysis/src/eddb/libeddb.so')\ndb.eddbOpen()",
        "data": "ok, rtn = db.eddbreadTime('{shot}', '{category}', '{data_name}', '0', '99')\ndata = rtn['data'] if ok else None"
      },
      "reads": [
        {
          "key": "E101173:PSRC/Ip",
          "shot": "E101173",
          "selector": "flat_top",
          "threshold": 50.0,
          "arguments": {"shot": "E101173", "category": "PSRC", "data_name": "Ip"}
        }
      ]
    }

Output (JSON on stdout):
    {
      "reads": [
        {"key": "E101173:PSRC/Ip", "ok": true, "sign": 1, "value": 998.6,
         "magnitude": 998.6, "samples": 1200, "selected_time": 4.68, "unit": "kA"},
        {"key": "E101173:PSRC/calIp", "ok": false, "sign": None,
         "error": "ok=False, irc=1013, ntime=0"}
      ]
    }

The sign is a measured fact about the array, never an inference: a value that
is zero everywhere, below the selector threshold, or not returned at all is an
error and carries no sign. ``magnitude`` is the absolute value of the sample
the sign was read from, so a caller can scale a threshold without re-reading.
"""

import json
import math
import sys


def _as_list(value):
    """Return a plain list from a list, tuple, array or scalar."""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _as_float(value):
    """Return a finite float, or None when the sample is not a number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _flatten(values):
    """Yield scalar floats from a possibly nested sequence."""
    for item in values:
        if isinstance(item, (list, tuple)):
            yield from _flatten(item)
        else:
            number = _as_float(item)
            if number is not None:
                yield number


def _window(values, times, start, end):
    """Keep the samples whose time falls inside [start, end]."""
    if start is None and end is None:
        return values
    kept = []
    for index, value in enumerate(values):
        stamp = times[index] if index < len(times) else None
        if stamp is None:
            continue
        if start is not None and stamp < start:
            continue
        if end is not None and stamp > end:
            continue
        kept.append(value)
    return kept


def _selected_time(times, selected, values):
    """Return the time of the first sample holding the selected value."""
    if not times:
        return None
    for index, value in enumerate(values):
        if value == selected and index < len(times):
            return times[index]
    return None


def _summarise(read, values, times, unit):
    """Pick the sample whose sign represents this read.

    ``flat_top`` takes the median of the samples at or above the threshold,
    which is the plateau a reference shot is read on. ``peak`` takes the
    sample of largest magnitude, which is the response a raw flux loop shows
    at the plasma-current peak. A read with no qualifying sample is an error,
    never a zero sign.
    """
    selector = read.get("selector", "flat_top")
    threshold = abs(float(read.get("threshold", 0.0) or 0.0))
    if not values:
        return {"ok": False, "sign": None, "error": "no finite samples returned"}

    if selector == "peak":
        chosen = max(values)
        magnitude = abs(chosen)
        if magnitude <= threshold:
            return {
                "ok": False,
                "sign": None,
                "error": "no sample above the %.6g magnitude threshold" % threshold,
            }
    elif selector == "mean":
        chosen = sum(values) / len(values)
        magnitude = abs(chosen)
        if magnitude <= threshold:
            return {
                "ok": False,
                "sign": None,
                "error": "mean magnitude is within the %.6g threshold" % threshold,
            }
    else:
        above = [value for value in values if abs(value) >= threshold]
        if not above:
            return {
                "ok": False,
                "sign": None,
                "error": "no sample at or above the %.6g magnitude threshold"
                % threshold,
            }
        ordered = sorted(above)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            chosen = ordered[middle]
        else:
            chosen = (ordered[middle - 1] + ordered[middle]) / 2.0
        magnitude = abs(chosen)

    if chosen == 0 or magnitude == 0:
        return {"ok": False, "sign": None, "error": "selected sample is zero"}

    return {
        "ok": True,
        "sign": 1 if chosen > 0 else -1,
        "value": chosen,
        "magnitude": magnitude,
        "samples": len(values),
        "selected_time": _selected_time(times, chosen, values),
        "unit": unit,
    }


def probe(config):
    """Run every read against one opened data source."""
    sys_path = config.get("sys_path") or []
    for entry in reversed(sys_path):
        if entry and entry not in sys.path:
            sys.path.insert(0, entry)

    templates = config.get("templates") or {}
    reads = config.get("reads") or []
    results = []

    namespace = {}
    setup_error = None
    try:
        if templates.get("imports"):
            exec(templates["imports"], namespace)  # noqa: S102
        if templates.get("connection"):
            first = (reads[0].get("arguments") or {}) if reads else {}
            exec(templates["connection"].format(**first), namespace)  # noqa: S102
    except Exception as exc:  # a failed open fails every read, not the script
        setup_error = "%s: %s" % (type(exc).__name__, exc)

    data_template = templates.get("data") or ""
    for read in reads:
        key = read.get("key")
        if setup_error is not None:
            results.append(
                {"key": key, "ok": False, "sign": None, "error": setup_error}
            )
            continue
        arguments = read.get("arguments") or {}
        try:
            local = dict(namespace)
            exec(data_template.format(**arguments), local)  # noqa: S102
        except Exception as exc:  # noqa: BLE001 - a read's failure is data
            results.append(
                {
                    "key": key,
                    "ok": False,
                    "sign": None,
                    "error": "%s: %s" % (type(exc).__name__, exc),
                }
            )
            continue

        data = local.get("data")
        if local.get("ok") is False or data is None:
            irc = local.get("irc")
            ntime = local.get("ntime")
            detail = "ok=False"
            if irc is not None:
                detail += ", irc=%s" % irc
            if ntime is not None:
                detail += ", ntime=%s" % ntime
            results.append({"key": key, "ok": False, "sign": None, "error": detail})
            continue

        values = list(_flatten(_as_list(data)))
        times = [
            stamp
            for stamp in _flatten(_as_list(local.get("time")))
            if stamp is not None
        ]
        window = read.get("time_window") or [None, None]
        values = _window(values, times, window[0], window[1])
        unit = local.get("unit")
        try:
            unit = "".join(_as_list(unit)) if unit is not None else None
        except TypeError:
            unit = str(unit)
        summary = _summarise(read, values, times, unit)
        summary["key"] = key
        results.append(summary)

    return {"reads": results}


def main():
    try:
        config = json.load(sys.stdin)
    except json.JSONDecodeError as exc:
        print(json.dumps({"error": "Invalid JSON input: %s" % exc, "reads": []}))
        sys.exit(0)
    print(json.dumps(probe(config), default=str))


if __name__ == "__main__":
    main()
