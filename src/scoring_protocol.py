"""Thresholds shared by evaluation, cached-result checks and reporting."""

CONF, IOU = 0.25, 0.5


def has_standard_operating_point(metrics: object) -> bool:
    if not isinstance(metrics, dict):
        return False
    point = metrics.get("operating_point")
    return (isinstance(point, dict) and point.get("confidence") == CONF and point.get("iou") == IOU
            and all(type(value) in (int, float) and 0 <= value <= 1
                    for value in (metrics.get(key) for key in ("precision", "recall", "f1"))))
