"""Tests for OFT shared modules."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
from shared.protocol import build_packet, parse_packet, encode_payload, decode_symbols, text_to_symbols, symbols_to_text
from shared.constants import MODE_BUDGET, MODE_MID, MODE_HIGH, MODE_ULTRA


def test_roundtrip_text():
    text = "HELLO WORLD"
    symbols = text_to_symbols(text)
    recovered = symbols_to_text(symbols)
    assert recovered == text


def test_roundtrip_binary():
    data = bytes(range(256))
    symbols = encode_payload(data)
    recovered = decode_symbols(symbols)
    assert recovered == data


def test_packet_parse_ok():
    payload = b'PAYLOAD12345'
    packet = build_packet(MODE_MID, 5, 10, payload)
    parsed = parse_packet(packet)
    assert parsed is not None
    assert parsed['frame_id'] == 5
    assert parsed['total_frames'] == 10
    assert parsed['payload'] == payload
    assert parsed['crc_ok'] is True


def test_packet_bad_magic():
    payload = b'PAYLOAD'
    packet = build_packet(MODE_MID, 0, 1, payload)
    bad = b'BAD!' + packet[4:]
    assert parse_packet(bad) is None


def test_packet_truncated():
    assert parse_packet(b'AB') is None
