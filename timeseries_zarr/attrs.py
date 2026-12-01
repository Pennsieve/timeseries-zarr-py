"""Build and parse the attributes of the bundle's zarr.json files.

docs/spec.md specifies the keys and their types. Every 1.0 builder
returns its object under the single tsz key. Each parser names its node in
its error messages. parse_version names the root group, and every other
parser takes a where string such as "channel 0 level 2". A parser reads only
the keys it names.
"""

import copy
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from timeseries_zarr.constants import (
    CHANNEL_KINDS,
    FORMAT_VERSION,
    MAJOR_VERSION,
    TIME_LIMIT_US,
    TSZ_KEY,
)
from timeseries_zarr.types import ChannelKind

_VERSION_PATTERN: re.Pattern[str] = re.compile(r"([0-9]+)\.[0-9]+")

_STRING = "a string"
_VERSION = "a string of the form major.minor"
_POSITIVE_NUMBER = "a finite number above 0"
_NONNEGATIVE_INTEGER = "an integer from 0 to 2^63 - 1"
_INT64_MAX = 2**63 - 1
_TIME = "an integer from -(2^53 - 1) to 2^53 - 1"
_NONNEGATIVE_TIME = "an integer from 0 to 2^53 - 1"
_POSITIVE_TIME = "an integer from 1 to 2^53 - 1"
_STRING_LIST = "a non-empty list of strings"
_OBJECT = "an object"
_OBJECT_LIST = "a non-empty list of objects"


@dataclass(frozen=True, slots=True)
class ContinuousAttrs:
    """Parsed tsz fields of a continuous channel group.

    Attributes:
        name: Channel name.
        id: Channel id, or None when the group omits it.
        unit: Unit of the samples.
        rate_hz: Sample rate in hertz.
        offset_us: Time of sample 0 in microseconds from the reference time.
            May be negative.
        provenance: Read-only provenance object, or None when the group omits
            it.
    """

    name: str
    id: str | None
    unit: str
    rate_hz: float
    offset_us: int
    provenance: Mapping[str, object] | None


@dataclass(frozen=True, slots=True)
class GroupChannelAttrs:
    """One channel object of a continuous group.

    Attributes:
        name: Channel name.
        id: Channel id, or None to omit it.
        unit: Unit of the samples of the channel.
        provenance: Provenance object, or None to omit it. A parsed value is
            read-only.
    """

    name: str
    id: str | None
    unit: str
    provenance: Mapping[str, object] | None


@dataclass(frozen=True, slots=True)
class ContinuousGroupAttrs:
    """Parsed tsz fields of a continuous group.

    Attributes:
        rate_hz: Sample rate of every channel in hertz.
        offset_us: Time of sample 0 in microseconds from the reference time.
            May be negative.
        channels: One object per column of raw, in column order.
    """

    rate_hz: float
    offset_us: int
    channels: tuple[GroupChannelAttrs, ...]


@dataclass(frozen=True, slots=True)
class EventAttrs:
    """Parsed tsz fields of an event channel group.

    Every field but name is None when the group omits its key.

    Attributes:
        name: Channel name.
        id: Channel id.
        unit: Unit of the channel.
        label_names: Label names, where label_names[j] names label value j.
        max_duration_us: Bound on every duration, in microseconds.
        provenance: Read-only provenance object.
    """

    name: str
    id: str | None
    unit: str | None
    label_names: tuple[str, ...] | None
    max_duration_us: int | None
    provenance: Mapping[str, object] | None


@dataclass(frozen=True, slots=True)
class CountLevelAttrs:
    """Parsed tsz fields of a count level group.

    Attributes:
        period_us: Bin width in microseconds, at least 1.
        offset_us: Time of bin 0 in microseconds from the reference time. A
            multiple of period_us, and may be negative.
    """

    period_us: int
    offset_us: int


@dataclass(frozen=True, slots=True)
class WaveformAttrs:
    """Parsed tsz fields of a waveforms or waveform_mean array.

    Attributes:
        period_us: Sample period within a snippet, in microseconds.
        event_sample: Snippet index recorded at the event time.
    """

    period_us: float
    event_sample: int


def _tsz(fields: dict[str, object]) -> dict[str, object]:
    """Return fields as the value of the tsz attribute key."""
    return {TSZ_KEY: fields}


def check_time_us(value: float, name: str) -> None:
    """Raise ValueError unless value lies in the open interval (-2^53, 2^53).

    Args:
        value: A time or a duration in microseconds.
        name: What value is, for the error message.

    Raises:
        ValueError: If value is outside the interval.
    """
    if not -TIME_LIMIT_US < value < TIME_LIMIT_US:
        raise ValueError(
            f"{name} must lie in (-2^53, 2^53) microseconds, got {value!r}"
        )


def check_provenance(provenance: object) -> None:
    """Raise ValueError unless provenance is None or a storable JSON object.

    A non-finite number would be written as a bare NaN or Infinity, which is
    not JSON, so one such value makes the root metadata unreadable.

    Args:
        provenance: The value to check.

    Raises:
        ValueError: If provenance is not a dict, or holds a value JSON cannot
            store or a non-finite number.
    """
    if provenance is None:
        return
    if not isinstance(provenance, dict):
        raise ValueError(
            "provenance must be a dict or None, "
            f"got {type(provenance).__name__}"
        )
    try:
        json.dumps(provenance, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"provenance must hold only JSON values with finite numbers: {error}"
        ) from error


def root_attrs() -> dict[str, object]:
    """Return the root group attributes: the format version under tsz."""
    return _tsz({"version": FORMAT_VERSION})


def continuous_channel_attrs(
    name: str,
    id: str,
    rate_hz: float,
    offset_us: int,
    unit: str,
    provenance: dict[str, object] | None,
) -> dict[str, object]:
    """Return the channel-group attributes for one continuous channel.

    Args:
        name: Channel name.
        id: Channel id.
        rate_hz: Sample rate in hertz.
        offset_us: Time of sample 0 in microseconds from the reference time.
            May be negative.
        unit: Unit of the samples.
        provenance: JSON object written under provenance, or None to omit it.

    Raises:
        ValueError: If rate_hz is not finite and above 0, offset_us is outside
            (-2^53, 2^53), or provenance is not a JSON object of finite
            values.
    """
    if not math.isfinite(rate_hz) or rate_hz <= 0:
        raise ValueError(
            f"rate_hz must be finite and positive, got {rate_hz!r}"
        )
    check_time_us(offset_us, "offset_us")
    check_provenance(provenance)
    fields: dict[str, object] = {
        "kind": "continuous",
        "name": name,
        "id": id,
        "rate_hz": rate_hz,
        "offset_us": offset_us,
        "unit": unit,
    }
    if provenance is not None:
        fields["provenance"] = provenance
    return _tsz(fields)


def continuous_group_attrs(
    rate_hz: float,
    offset_us: int,
    channels: Sequence[GroupChannelAttrs],
) -> dict[str, object]:
    """Return the group attributes for a continuous group.

    A channel object holds name and unit, plus id and provenance when set.

    Args:
        rate_hz: Sample rate of every channel in hertz.
        offset_us: Time of sample 0 in microseconds from the reference time.
            May be negative.
        channels: One object per column of raw, in column order.

    Raises:
        ValueError: If channels is empty, rate_hz is not finite and above 0,
            offset_us is outside (-2^53, 2^53), or a provenance is not a JSON
            object of finite values.
    """
    if not channels:
        raise ValueError("a continuous group needs at least one channel")
    if not math.isfinite(rate_hz) or rate_hz <= 0:
        raise ValueError(
            f"rate_hz must be finite and positive, got {rate_hz!r}"
        )
    check_time_us(offset_us, "offset_us")
    objects: list[dict[str, object]] = []
    for channel in channels:
        check_provenance(channel.provenance)
        fields: dict[str, object] = {
            "name": channel.name,
            "unit": channel.unit,
        }
        if channel.id is not None:
            fields["id"] = channel.id
        if channel.provenance is not None:
            fields["provenance"] = channel.provenance
        objects.append(fields)
    return _tsz(
        {
            "kind": "continuous",
            "rate_hz": rate_hz,
            "offset_us": offset_us,
            "channels": objects,
        }
    )


def label_count(num_names: int | None, largest_label: int | None) -> int:
    """Return the number of label categories of an event channel.

    The count is the number of label names when the channel has them. Without
    names it is one more than the largest label. Without names or labels it is
    1.

    Args:
        num_names: The length of label_names, or None when the channel has no
            label_names.
        largest_label: The largest value in labels, or None when the channel
            has no labels column or no events.

    Returns:
        The number of label categories.
    """
    if num_names is not None:
        return num_names
    if largest_label is not None:
        return largest_label + 1
    return 1


def event_channel_attrs(
    name: str,
    id: str | None,
    unit: str | None,
    label_names: list[str] | None,
    max_duration_us: int | None,
    provenance: dict[str, object] | None,
) -> dict[str, object]:
    """Return the channel-group attributes for one event channel.

    The kind and name keys are always present. Each other key is written only
    when its argument is not None.

    Args:
        name: Channel name.
        id: Channel id.
        unit: Unit of the channel.
        label_names: Label names, one per label value.
        max_duration_us: Bound on every duration, in microseconds.
        provenance: JSON object written under provenance.

    Raises:
        ValueError: If label_names is empty, max_duration_us is negative or
            at least 2^53, or provenance is not a JSON object of finite
            values.
    """
    if label_names is not None and not label_names:
        raise ValueError("label_names must name at least one category")
    if max_duration_us is not None:
        if max_duration_us < 0:
            raise ValueError(
                f"max_duration_us must be at least 0, got {max_duration_us!r}"
            )
        check_time_us(max_duration_us, "max_duration_us")
    check_provenance(provenance)
    fields: dict[str, object] = {"kind": "event", "name": name}
    optional: dict[str, object | None] = {
        "id": id,
        "unit": unit,
        "label_names": label_names,
        "max_duration_us": max_duration_us,
        "provenance": provenance,
    }
    fields.update(
        {key: value for key, value in optional.items() if value is not None}
    )
    return _tsz(fields)


def level_group_attrs(
    period_us: float, offset_us: int | None = None
) -> dict[str, object]:
    """Return the level-group attributes.

    Args:
        period_us: Microseconds one bin spans at this level. A count level
            takes an integer.
        offset_us: Time of bin 0 from the reference time, for a count level.
            Must be a multiple of period_us. A level of a continuous channel
            passes None.

    Raises:
        ValueError: If period_us is not finite and positive, a count level
            period_us is not an integer below 2^53, or offset_us is not a
            multiple of it or lies outside (-2^53, 2^53).
    """
    if not math.isfinite(period_us) or period_us <= 0:
        raise ValueError(
            f"period_us must be finite and positive, got {period_us!r}"
        )
    fields: dict[str, object] = {"period_us": period_us}
    if offset_us is not None:
        if isinstance(period_us, bool) or not isinstance(period_us, int):
            raise ValueError(
                f"period_us of a count level must be an integer, got "
                f"{period_us!r}"
            )
        check_time_us(period_us, "period_us")
        check_time_us(offset_us, "offset_us")
        if offset_us % period_us:
            raise ValueError(
                f"offset_us must be a multiple of period_us, got {offset_us!r}"
                f" and {period_us!r}"
            )
        fields["offset_us"] = offset_us
    return _tsz(fields)


def waveform_array_attrs(
    period_us: float,
    event_sample: int | None = None,
    samples: int | None = None,
) -> dict[str, object]:
    """Return the attributes of a waveforms or waveform_mean array.

    Args:
        period_us: Sample period within a snippet, in microseconds.
        event_sample: Snippet index recorded at the event time. Written only
            when given.
        samples: Number of samples in a snippet. When given, event_sample
            must be below it.

    Raises:
        ValueError: If period_us is not finite and positive, event_sample is
            negative, or event_sample is not below samples.
    """
    if not math.isfinite(period_us) or period_us <= 0:
        raise ValueError(
            f"period_us must be finite and positive, got {period_us!r}"
        )
    if event_sample is not None and event_sample < 0:
        raise ValueError(
            f"event_sample must be at least 0, got {event_sample!r}"
        )
    if (
        event_sample is not None
        and samples is not None
        and event_sample >= samples
    ):
        raise ValueError(
            f"event_sample must be below the {samples} samples of a snippet, "
            f"got {event_sample!r}"
        )
    fields: dict[str, object] = {"period_us": period_us}
    if event_sample is not None:
        fields["event_sample"] = event_sample
    return _tsz(fields)


def _invalid(
    where: str, key: str, expectation: str, value: object
) -> ValueError:
    """Return the error for a tsz key that holds a value it cannot hold."""
    return ValueError(
        f"{where}: {TSZ_KEY}.{key} must be {expectation}, got {value!r}"
    )


def _required(
    fields: Mapping[str, object], key: str, where: str, expectation: str
) -> object:
    """Return the value of a key the node must carry.

    Args:
        fields: The tsz object.
        key: Key to read.
        where: Node name for the error message.
        expectation: Description of the valid value, for the error message.

    Raises:
        ValueError: If the key is absent.
    """
    if key not in fields:
        raise ValueError(
            f"{where}: {TSZ_KEY}.{key} is missing; it must be {expectation}"
        )
    return fields[key]


def _as_finite_float(value: object) -> float | None:
    """Return value as a float if it is a finite number, else None.

    A bool is not a number here, although Python counts it as an int.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:  # an int beyond the float range
        return None
    return number if math.isfinite(number) else None


def _as_integer(value: object) -> int | None:
    """Return value as an int if it is an integer, else None.

    The reader accepts an integral float such as 500000.0 as an integer. A
    bool is not an integer.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _string(fields: Mapping[str, object], key: str, where: str) -> str:
    """Return the string a node must carry under key.

    Raises:
        ValueError: If the key is absent or its value is not a string.
    """
    value = _required(fields, key, where, _STRING)
    if not isinstance(value, str):
        raise _invalid(where, key, _STRING, value)
    return value


def _optional_string(
    fields: Mapping[str, object], key: str, where: str
) -> str | None:
    """Return the string under key, or None when the key is absent.

    Raises:
        ValueError: If the value is not a string.
    """
    if key not in fields:
        return None
    return _string(fields, key, where)


def _positive_number(
    fields: Mapping[str, object], key: str, where: str
) -> float:
    """Return the finite number above 0 a node must carry under key.

    Raises:
        ValueError: If the key is absent or its value is not such a number.
    """
    value = _required(fields, key, where, _POSITIVE_NUMBER)
    number = _as_finite_float(value)
    if number is None or number <= 0:
        raise _invalid(where, key, _POSITIVE_NUMBER, value)
    return number


def _optional_nonnegative_integer(
    fields: Mapping[str, object], key: str, where: str
) -> int | None:
    """Return the integer from 0 to 2^63 - 1 under key, or None when absent.

    Raises:
        ValueError: If the value is not such an integer.
    """
    if key not in fields:
        return None
    value = fields[key]
    integer = _as_integer(value)
    if integer is None or integer < 0 or integer > _INT64_MAX:
        raise _invalid(where, key, _NONNEGATIVE_INTEGER, value)
    return integer


def _optional_nonnegative_time(
    fields: Mapping[str, object], key: str, where: str
) -> int | None:
    """Return the integer from 0 to 2^53 - 1 under key, or None when absent.

    Raises:
        ValueError: If the value is not such an integer.
    """
    if key not in fields:
        return None
    value = fields[key]
    integer = _as_integer(value)
    if integer is None or not 0 <= integer < TIME_LIMIT_US:
        raise _invalid(where, key, _NONNEGATIVE_TIME, value)
    return integer


def _nonnegative_integer(
    fields: Mapping[str, object], key: str, where: str, default: int
) -> int:
    """Return the integer from 0 to 2^63 - 1 under key, or default if absent.

    Raises:
        ValueError: If the value is not such an integer.
    """
    integer = _optional_nonnegative_integer(fields, key, where)
    return default if integer is None else integer


def _time(
    fields: Mapping[str, object], key: str, where: str, default: int
) -> int:
    """Return the time under key, or default if absent.

    Raises:
        ValueError: If the value is not an integer in (-2^53, 2^53).
    """
    if key not in fields:
        return default
    value = fields[key]
    integer = _as_integer(value)
    if integer is None or not -TIME_LIMIT_US < integer < TIME_LIMIT_US:
        raise _invalid(where, key, _TIME, value)
    return integer


def _positive_time(fields: Mapping[str, object], key: str, where: str) -> int:
    """Return the integer from 1 to 2^53 - 1 a node must carry under key.

    Raises:
        ValueError: If the key is absent or its value is not such an integer.
    """
    value = _required(fields, key, where, _POSITIVE_TIME)
    integer = _as_integer(value)
    if integer is None or not 0 < integer < TIME_LIMIT_US:
        raise _invalid(where, key, _POSITIVE_TIME, value)
    return integer


def _optional_string_tuple(
    fields: Mapping[str, object], key: str, where: str
) -> tuple[str, ...] | None:
    """Return the list of strings under key as a tuple, or None when absent.

    Raises:
        ValueError: If the value is not a non-empty list of strings.
    """
    if key not in fields:
        return None
    value = fields[key]
    if (
        not isinstance(value, list | tuple)
        or not value
        or not all(isinstance(item, str) for item in value)
    ):
        raise _invalid(where, key, _STRING_LIST, value)
    return tuple(value)


def _optional_object(
    fields: Mapping[str, object], key: str, where: str
) -> Mapping[str, object] | None:
    """Return a read-only copy of the object under key, or None when absent.

    The copy is deep, and the objects and lists nested in it are plain dicts
    and lists.

    Raises:
        ValueError: If the value is not an object.
    """
    if key not in fields:
        return None
    value = fields[key]
    if not isinstance(value, Mapping):
        raise _invalid(where, key, _OBJECT, value)
    return MappingProxyType(copy.deepcopy(dict(value)))


def tsz_fields(
    attributes: Mapping[str, object], where: str
) -> Mapping[str, object]:
    """Return the tsz object of a node's attributes.

    Args:
        attributes: The zarr attributes of the node.
        where: Node name for the error message.

    Raises:
        ValueError: If tsz is absent or is not an object.
    """
    if TSZ_KEY not in attributes:
        raise ValueError(f"{where}: {TSZ_KEY} is missing; it must be {_OBJECT}")
    value = attributes[TSZ_KEY]
    if not isinstance(value, Mapping):
        raise ValueError(f"{where}: {TSZ_KEY} must be {_OBJECT}, got {value!r}")
    return value


def parse_version(attributes: Mapping[str, object]) -> str:
    """Return the tsz.version of a root group whose major version is known.

    Args:
        attributes: The zarr attributes of the root group.

    Raises:
        ValueError: Unless the version is a major.minor string of decimal
            digits whose major is MAJOR_VERSION.
    """
    where = "root group"
    fields = tsz_fields(attributes, where)
    value = _required(fields, "version", where, _VERSION)
    if not isinstance(value, str):
        raise _invalid(where, "version", _VERSION, value)
    match = _VERSION_PATTERN.fullmatch(value)
    if match is None:
        raise _invalid(where, "version", _VERSION, value)
    major = int(match.group(1))
    if major != MAJOR_VERSION:
        raise ValueError(
            f"bundle version {value!r} has major version {major}; "
            f"this package reads major version {MAJOR_VERSION}"
        )
    return value


def parse_channel_kind(
    attributes: Mapping[str, object], where: str
) -> ChannelKind | None:
    """Return the tsz.kind of a channel group, or None for an unknown kind.

    A kind is known when CHANNEL_KINDS lists it.

    Args:
        attributes: The zarr attributes of the channel group.
        where: Node name for the error message.

    Raises:
        ValueError: If kind is absent or is not a string.
    """
    kind = _string(tsz_fields(attributes, where), "kind", where)
    for known in CHANNEL_KINDS:
        if kind == known:
            # The constant, unlike kind, carries the ChannelKind literal type.
            return known
    return None


def parse_continuous_attrs(
    attributes: Mapping[str, object], where: str
) -> ContinuousAttrs:
    """Return the tsz fields of a continuous channel group.

    The offset_us field defaults to 0 and may be negative.

    Args:
        attributes: The zarr attributes of the channel group.
        where: Node name for the error message.

    Raises:
        ValueError: If name, unit, or rate_hz is absent, or if a key holds a
            value outside its type or range.
    """
    fields = tsz_fields(attributes, where)
    return ContinuousAttrs(
        name=_string(fields, "name", where),
        id=_optional_string(fields, "id", where),
        unit=_string(fields, "unit", where),
        rate_hz=_positive_number(fields, "rate_hz", where),
        offset_us=_time(fields, "offset_us", where, 0),
        provenance=_optional_object(fields, "provenance", where),
    )


def parse_continuous_group_attrs(
    attributes: Mapping[str, object], where: str
) -> ContinuousGroupAttrs:
    """Return the tsz fields of a continuous group.

    The offset_us field defaults to 0 and may be negative. An error about a
    channel object names its key as channels[k].key.

    Args:
        attributes: The zarr attributes of the group.
        where: Node name for the error message.

    Raises:
        ValueError: If rate_hz or channels is absent, channels is empty, or a
            key holds a value outside its type or range.
    """
    fields = tsz_fields(attributes, where)
    rate_hz = _positive_number(fields, "rate_hz", where)
    offset_us = _time(fields, "offset_us", where, 0)
    objects = _required(fields, "channels", where, _OBJECT_LIST)
    if not isinstance(objects, list | tuple) or not objects:
        raise _invalid(where, "channels", _OBJECT_LIST, objects)
    channels = tuple(
        _group_channel(item, k, where) for k, item in enumerate(objects)
    )
    return ContinuousGroupAttrs(rate_hz, offset_us, channels)


def _group_channel(item: object, k: int, where: str) -> GroupChannelAttrs:
    """Return the channel object at index k of a group's channels list.

    Raises:
        ValueError: If item is not an object, lacks name or unit, or holds a
            value outside the type of its key.
    """
    prefix = f"channels[{k}]"
    if not isinstance(item, Mapping):
        raise _invalid(where, prefix, _OBJECT, item)
    # The helpers name the key they read, so the keys carry the index.
    keyed = {f"{prefix}.{key}": value for key, value in item.items()}
    return GroupChannelAttrs(
        name=_string(keyed, f"{prefix}.name", where),
        id=_optional_string(keyed, f"{prefix}.id", where),
        unit=_string(keyed, f"{prefix}.unit", where),
        provenance=_optional_object(keyed, f"{prefix}.provenance", where),
    )


def parse_event_attrs(
    attributes: Mapping[str, object], where: str
) -> EventAttrs:
    """Return the tsz fields of an event channel group.

    Args:
        attributes: The zarr attributes of the channel group.
        where: Node name for the error message.

    Raises:
        ValueError: If name is absent, or if a key holds a value outside its
            type or range.
    """
    fields = tsz_fields(attributes, where)
    return EventAttrs(
        name=_string(fields, "name", where),
        id=_optional_string(fields, "id", where),
        unit=_optional_string(fields, "unit", where),
        label_names=_optional_string_tuple(fields, "label_names", where),
        max_duration_us=_optional_nonnegative_time(
            fields, "max_duration_us", where
        ),
        provenance=_optional_object(fields, "provenance", where),
    )


def parse_level_attrs(attributes: Mapping[str, object], where: str) -> float:
    """Return the bin width of a level group in microseconds.

    Args:
        attributes: The zarr attributes of the level group.
        where: Node name for the error message.

    Raises:
        ValueError: Unless tsz.period_us is a finite number above 0.
    """
    return _positive_number(tsz_fields(attributes, where), "period_us", where)


def parse_count_level_attrs(
    attributes: Mapping[str, object], where: str
) -> CountLevelAttrs:
    """Return the tsz fields of a count level group.

    The offset_us field defaults to 0. An integral float such as 64000.0 is
    accepted as an integer.

    Args:
        attributes: The zarr attributes of the level group.
        where: Node name for the error message.

    Raises:
        ValueError: Unless tsz.period_us is an integer from 1 to 2^53 - 1 and
            tsz.offset_us is an integer multiple of it in (-2^53, 2^53).
    """
    fields = tsz_fields(attributes, where)
    period_us = _positive_time(fields, "period_us", where)
    offset_us = _time(fields, "offset_us", where, 0)
    if offset_us % period_us:
        raise _invalid(
            where,
            "offset_us",
            f"a multiple of period_us {period_us!r}",
            offset_us,
        )
    return CountLevelAttrs(period_us=period_us, offset_us=offset_us)


def parse_waveform_attrs(
    attributes: Mapping[str, object], where: str
) -> WaveformAttrs:
    """Return the tsz fields of a waveforms or waveform_mean array.

    The event_sample field defaults to 0.

    Args:
        attributes: The zarr attributes of the array.
        where: Node name for the error message.

    Raises:
        ValueError: If period_us is absent, or if a key holds a value outside
            its type or range.
    """
    fields = tsz_fields(attributes, where)
    return WaveformAttrs(
        period_us=_positive_number(fields, "period_us", where),
        event_sample=_nonnegative_integer(fields, "event_sample", where, 0),
    )
