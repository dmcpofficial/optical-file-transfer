"""Binary packet protocol for OFT."""

import struct
import zlib
from shared.constants import HEADER_SIZE, CRC_SIZE, MAGIC, VERSION, MODE_BUDGET


def build_packet(
    mode: int,
    frame_id: int,
    total_frames: int,
    payload: bytes,
) -> bytes:
    """Build a complete OFT packet."""
    version = VERSION
    payload_len = len(payload)
    header = struct.pack(
        '>4sBBIIH',
        MAGIC,
        version,
        mode,
        frame_id,
        total_frames,
        payload_len,
    )
    packet = header + payload
    crc = zlib.crc32(packet) & 0xFFFFFFFF
    return packet + struct.pack('>I', crc)


def parse_packet(data: bytes):
    """Parse an OFT packet. Returns dict or None if invalid."""
    if len(data) < HEADER_SIZE + CRC_SIZE:
        return None
    magic = data[0:4]
    if magic != MAGIC:
        return None
    version, mode, frame_id, total_frames, payload_len = struct.unpack(
        '>BBIIH', data[4:16]
    )
    if len(data) < HEADER_SIZE + payload_len + CRC_SIZE:
        return None
    payload = data[HEADER_SIZE:HEADER_SIZE + payload_len]
    stored_crc = struct.unpack('>I', data[HEADER_SIZE + payload_len:HEADER_SIZE + payload_len + 4])[0]
    computed_crc = zlib.crc32(data[:HEADER_SIZE + payload_len]) & 0xFFFFFFFF
    if stored_crc != computed_crc:
        return None
    return {
        'version': version,
        'mode': mode,
        'frame_id': frame_id,
        'total_frames': total_frames,
        'payload': payload,
        'crc_ok': True,
    }


def encode_payload(data: bytes) -> list[int]:
    """Convert bytes to list of 3-bit symbols (0-7)."""
    symbols = []
    # Process full bytes
    for byte in data:
        symbols.append((byte >> 5) & 0x07)
        symbols.append((byte >> 2) & 0x07)
        symbols.append((byte << 1) & 0x07)
    return symbols


def decode_symbols(symbols: list[int]) -> bytes:
    """Convert list of 3-bit symbols back to bytes."""
    if len(symbols) % 3 != 0:
        symbols = symbols[:len(symbols) // 3 * 3]
    data = bytearray()
    for i in range(0, len(symbols), 3):
        byte = ((symbols[i] & 0x07) << 5) | ((symbols[i + 1] & 0x07) << 2) | ((symbols[i + 2] & 0x07) >> 1)
        data.append(byte)
    return bytes(data)


def text_to_symbols(text: str) -> list[int]:
    """Encode a text string into 3-bit symbols."""
    return encode_payload(text.encode('utf-8'))


def symbols_to_text(symbols: list[int]) -> str:
    """Decode 3-bit symbols back to text."""
    try:
        return decode_symbols(symbols).decode('utf-8', errors='replace')
    except Exception:
        return ''
