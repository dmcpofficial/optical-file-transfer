import struct
import zlib
import reedsolo

# Configure Reed-Solomon parameters
# We use standard GF(256) which supports block sizes up to 255 bytes.
# We will use blocks of 200 data bytes + 55 parity bytes (total 255 bytes).
# This allows correcting up to 27 bytes of errors per block.
BLOCK_DATA_SIZE = 200
BLOCK_PARITY_SIZE = 55
BLOCK_TOTAL_SIZE = BLOCK_DATA_SIZE + BLOCK_PARITY_SIZE

rs = reedsolo.RSCodec(BLOCK_PARITY_SIZE)

def rs_encode(data: bytes) -> bytes:
    """Encodes arbitrary length bytes using Reed-Solomon block-by-block."""
    encoded_blocks = []
    for i in range(0, len(data), BLOCK_DATA_SIZE):
        chunk = data[i:i+BLOCK_DATA_SIZE]
        # Pad chunk with zero bytes if it is the last block and shorter than BLOCK_DATA_SIZE
        # Actually, reedsolo can handle variable size block up to 255.
        # But to keep block sizes constant and simple, let's pad the chunk to BLOCK_DATA_SIZE,
        # or just encode the chunk of size <= BLOCK_DATA_SIZE.
        # reedsolo.RSCodec can encode a chunk of length L to length L + BLOCK_PARITY_SIZE.
        # This is extremely useful! We don't have to pad. Let's just encode directly!
        try:
            encoded_blocks.append(bytes(rs.encode(chunk)))
        except Exception as e:
            print(f"RS encode error: {e}")
            raise e
    return b"".join(encoded_blocks)

def rs_decode(data: bytes, original_len: int) -> tuple[bytes, bool]:
    """
    Decodes arbitrary length bytes encoded with rs_encode.
    Returns (decoded_bytes, success).
    """
    decoded_blocks = []
    success = True
    # Each encoded block corresponds to a chunk of original data.
    # The length of each encoded block is (chunk_len + BLOCK_PARITY_SIZE).
    # Since all chunks except possibly the last one have length BLOCK_DATA_SIZE,
    # their encoded length is BLOCK_TOTAL_SIZE.
    offset = 0
    bytes_decoded = 0
    while offset < len(data) and bytes_decoded < original_len:
        # Determine original chunk size for this block
        remaining_orig = original_len - bytes_decoded
        this_chunk_size = min(BLOCK_DATA_SIZE, remaining_orig)
        block_len = this_chunk_size + BLOCK_PARITY_SIZE
        
        block = data[offset:offset+block_len]
        if len(block) < BLOCK_PARITY_SIZE:
            # Not enough data left
            success = False
            break
        try:
            decoded = rs.decode(block)[0]
            decoded_blocks.append(bytes(decoded))
            bytes_decoded += len(decoded)
        except (reedsolo.ReedSolomonError, Exception) as e:
            # RS decoding failed, let's append what we have (or raw data without parity bytes as fallback)
            # The raw data of the block is the first 'block_len - BLOCK_PARITY_SIZE' bytes
            raw_chunk = block[:-BLOCK_PARITY_SIZE]
            decoded_blocks.append(raw_chunk)
            bytes_decoded += len(raw_chunk)
            success = False
        offset += block_len
    return b"".join(decoded_blocks), success


# Packet Structure:
# [4 bytes] MAGIC = b'OPFT'
# [1 byte ] VERSION = 1
# [1 byte ] MODE
# [4 bytes] FRAME_ID
# [4 bytes] TOTAL_FRAMES
# [2 bytes] PAYLOAD_LENGTH
# [N bytes] PAYLOAD
# [4 bytes] CRC32 (of above fields)
#
# Let's define packet header format: '>4sBBIIIH' -> 4+1+1+4+4+2 = 16 bytes.
HEADER_FORMAT = '>4sBBIIH'
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
MAGIC = b'OPFT'

def create_packet(mode: int, frame_id: int, total_frames: int, payload: bytes) -> bytes:
    """Creates a complete packet including header, payload, and CRC32."""
    payload_len = len(payload)
    # Pack initial header fields
    header = struct.pack(HEADER_FORMAT, MAGIC, 1, mode, frame_id, total_frames, payload_len)
    packet_without_crc = header + payload
    # Calculate CRC32 of everything
    crc = zlib.crc32(packet_without_crc) & 0xffffffff
    packet_with_crc = packet_without_crc + struct.pack('>I', crc)
    return packet_with_crc

def parse_packet(packet_bytes: bytes) -> tuple[dict, bool]:
    """
    Parses a packet, validates its CRC32.
    Returns (packet_info_dict, success).
    """
    if len(packet_bytes) < HEADER_SIZE + 4:
        return {}, False
    
    # Extract CRC32
    crc_bytes = packet_bytes[-4:]
    crc_val = struct.unpack('>I', crc_bytes)[0]
    
    packet_without_crc = packet_bytes[:-4]
    computed_crc = zlib.crc32(packet_without_crc) & 0xffffffff
    
    if crc_val != computed_crc:
        return {}, False
    
    # Unpack header
    header_bytes = packet_without_crc[:HEADER_SIZE]
    magic, version, mode, frame_id, total_frames, payload_len = struct.unpack(HEADER_FORMAT, header_bytes)
    
    if magic != MAGIC:
        return {}, False
    
    payload = packet_without_crc[HEADER_SIZE:HEADER_SIZE+payload_len]
    
    return {
        'version': version,
        'mode': mode,
        'frame_id': frame_id,
        'total_frames': total_frames,
        'payload_len': payload_len,
        'payload': payload
    }, True


def bytes_to_symbols(data: bytes) -> list[int]:
    """
    Converts binary data (bytes) to a list of 3-bit symbols (values 0-7).
    """
    symbols = []
    bit_buffer = 0
    bit_count = 0
    for byte in data:
        bit_buffer = (bit_buffer << 8) | byte
        bit_count += 8
        while bit_count >= 3:
            # Extract top 3 bits
            shift = bit_count - 3
            symbol = (bit_buffer >> shift) & 0x07
            symbols.append(symbol)
            bit_count -= 3
            # Keep only remaining bits
            bit_buffer &= (1 << bit_count) - 1
            
    if bit_count > 0:
        # Pad with zeros to complete the last 3-bit symbol
        symbol = (bit_buffer << (3 - bit_count)) & 0x07
        symbols.append(symbol)
        
    return symbols

def symbols_to_bytes(symbols: list[int], expected_num_bytes: int) -> bytes:
    """
    Converts a list of 3-bit symbols back to binary data (bytes).
    Truncates to expected_num_bytes to eliminate padding.
    """
    data = bytearray()
    bit_buffer = 0
    bit_count = 0
    for sym in symbols:
        bit_buffer = (bit_buffer << 3) | (sym & 0x07)
        bit_count += 3
        while bit_count >= 8:
            shift = bit_count - 8
            byte = (bit_buffer >> shift) & 0xff
            data.append(byte)
            bit_count -= 8
            bit_buffer &= (1 << bit_count) - 1
            if len(data) == expected_num_bytes:
                return bytes(data)
    return bytes(data)


# Full end-to-end frame processing with RS FEC:
def prepare_frame_symbols(mode: int, frame_id: int, total_frames: int, payload: bytes, max_symbols: int) -> tuple[list[int], int]:
    """
    1. Creates packet (with header and CRC).
    2. Applies Reed-Solomon FEC over the packet bytes.
    3. Converts resulting byte stream to 3-bit symbols.
    Returns (symbols, encoded_packet_len).
    """
    packet = create_packet(mode, frame_id, total_frames, payload)
    encoded_packet = rs_encode(packet)
    symbols = bytes_to_symbols(encoded_packet)
    
    # Check if symbol size fits the grid
    if len(symbols) > max_symbols:
        raise ValueError(f"Packet too large for frame: need {len(symbols)} symbols, grid only has {max_symbols}")
        
    # Pad symbols to max_symbols with 0 (Black)
    if len(symbols) < max_symbols:
        symbols += [0] * (max_symbols - len(symbols))
        
    return symbols, len(encoded_packet)

def decode_frame_symbols(symbols: list[int], encoded_packet_len: int) -> tuple[dict, bool]:
    """
    1. Converts 3-bit symbols back to encoded packets.
    2. Runs Reed-Solomon FEC error correction.
    3. Validates packet header and CRC32.
    Returns (packet_info_dict, success).
    """
    # Convert symbols back to the exact length of the RS-encoded packet
    encoded_packet = symbols_to_bytes(symbols, encoded_packet_len)
    
    # Run Reed-Solomon error correction
    corrected_packet, rs_ok = rs_decode(encoded_packet, encoded_packet_len - BLOCK_PARITY_SIZE * ((encoded_packet_len + BLOCK_TOTAL_SIZE - 1) // BLOCK_TOTAL_SIZE))
    
    # Parse and validate packet
    packet_info, parse_ok = parse_packet(corrected_packet)
    
    return packet_info, (rs_ok and parse_ok)


if __name__ == "__main__":
    # Test the protocol round-trip
    test_payload = b"Hello, Optical World! This is a test of the 8-color optical file transfer protocol."
    print("Original payload size:", len(test_payload))
    
    # Maximum symbols in a 100x60 grid is 6000
    symbols, enc_len = prepare_frame_symbols(mode=1, frame_id=42, total_frames=100, payload=test_payload, max_symbols=6000)
    print("Encoded packet length:", enc_len)
    print("Total symbols:", len(symbols))
    
    # Inject some errors to test Reed-Solomon error correction!
    # Convert some symbols back to bytes, corrupt some bytes, and check if it corrects
    encoded_packet_bytes = symbols_to_bytes(symbols, enc_len)
    corrupted_bytes = bytearray(encoded_packet_bytes)
    
    # Let's corrupt 10 bytes in the first block (should be easily correctable by RS with 55 parity bytes)
    for idx in range(10):
        corrupted_bytes[idx] ^= 0xAA
        
    # Re-convert corrupted bytes to symbols
    corrupted_symbols = bytes_to_symbols(bytes(corrupted_bytes))
    if len(corrupted_symbols) < 6000:
        corrupted_symbols += [0] * (6000 - len(corrupted_symbols))
        
    # Attempt to decode the corrupted symbols
    packet_info, decode_success = decode_frame_symbols(corrupted_symbols, enc_len)
    print("Decoding success (with 10 corrupted bytes):", decode_success)
    if decode_success:
        print("Decoded payload:", packet_info['payload'])
        assert packet_info['payload'] == test_payload, "Payload mismatch!"
        print("Success! Reed-Solomon corrected all errors!")
    else:
        print("Failed to decode corrupted packet!")
