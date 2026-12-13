"""Public comparison protocol. Never derive a diagnosis from a patch or the answer key."""
from .open_sources import clean, relative


def _label(value, limit=512):
    return (isinstance(value, str) and 0 < len(value) <= limit and value.isprintable()
            and value == value.strip() and clean(value) == value)


def validate_localization(reply, packet, *, confirmed=None):
    """Validate a primary location and any explicit, independently scorable details.

    Older packets have only the combined locations list. A confirmed hypothesis
    supplies the primary location for a legacy repair turn that omits it.
    """
    if not isinstance(reply, dict):
        raise ValueError("Expected a comparison decision")
    locations = packet.get("locations")
    if not isinstance(locations, (list, tuple, dict)):
        raise ValueError("Missing comparison locations")
    location = reply.get("location", confirmed if "localization" not in reply else None)
    if not _label(location) or location not in locations:
        raise ValueError("Include an exact location from the comparison packet")
    if confirmed is not None and location != confirmed:
        raise ValueError("Keep the location of the confirmed hypothesis")
    if "localization" not in reply:
        return {"location": location}

    details = reply["localization"]
    if (not isinstance(details, dict) or not details or set(details) - {"stage", "file", "symbol"}
            or any(not _label(v, 256 if k == "symbol" else 512) for k, v in details.items())):
        raise ValueError("Use only nonempty stage, file or symbol strings in localization")
    for key in ("stage", "file"):
        if key not in details:
            continue
        choices = packet.get(key + "s")
        if choices is not None and not isinstance(choices, (list, tuple)):
            raise ValueError(f"Invalid localization {key} choices")
        if details[key] not in locations or (choices is not None and details[key] not in choices):
            raise ValueError(f"Unknown localization {key}")
        if choices is not None and location in choices and details[key] != location:
            raise ValueError(f"Localization {key} conflicts with location")
    if "file" in details:
        relative(details["file"])
    return {"location": location, "localization": dict(details)}
