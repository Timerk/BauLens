"""Inspect ONNX protobufs without loading weights from external files."""

from collections.abc import Iterator
from typing import Any

from google.protobuf.descriptor import FieldDescriptor  # type: ignore[import-untyped]
from google.protobuf.message import Message  # type: ignore[import-untyped]
from onnx import ModelProto


def _messages(message: Message) -> Iterator[Message]:
    yield message
    for field, value in message.ListFields():
        if field.type == FieldDescriptor.TYPE_MESSAGE:
            for child in value if field.is_repeated else (value,):
                yield from _messages(child)


def strip_annotations(model: ModelProto) -> None:
    """Remove exporter annotations throughout the model, including in nested graphs."""
    for message in _messages(model):
        for field, _ in message.ListFields():
            if field.name in {"metadata_props", "doc_string"}:
                message.ClearField(field.name)


def iter_strings(model: ModelProto) -> Iterator[str]:
    """Yield protobuf strings and byte-encoded ONNX strings, excluding raw tensor data."""
    for message in _messages(model):
        fields: list[tuple[FieldDescriptor, Any]] = message.ListFields()
        for field, value in fields:
            if (
                field.type in {FieldDescriptor.TYPE_STRING, FieldDescriptor.TYPE_BYTES}
                and field.name != "raw_data"
            ):
                for item in value if field.is_repeated else (value,):
                    yield item.decode(errors="replace") if isinstance(item, bytes) else item
