"""Read one topic's protobuf messages from a real-robot episode .mcap (zstd chunks, via the zstd CLI), decoded with
the FileDescriptorSet embedded in its schema record. No mcap package needed."""
import struct
import subprocess

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


def _records(b, o=0):
    while o + 9 <= len(b):
        op, n = struct.unpack_from("<BQ", b, o)
        yield op, b[o + 9:o + 9 + n]
        o += 9 + n


def _str(b, o):
    n, = struct.unpack_from("<I", b, o)
    return b[o + 4:o + 4 + n], o + 4 + n


def read_topic(path, topic):
    """List of (log_time_ns, message) on `topic`, in file order."""
    b = open(path, "rb").read()
    assert b[:8] == b"\x89MCAP0\r\n"
    schemas, channels, out = {}, {}, []

    def visit(op, c):
        if op == 0x03:                                    # schema: id, name, encoding, FileDescriptorSet
            sid, = struct.unpack_from("<H", c)
            name, o = _str(c, 2)
            _, o = _str(c, o)
            data, _ = _str(c, o)
            schemas[sid] = (name.decode(), data)
        elif op == 0x04:                                  # channel: id, schema id, topic
            cid, sid = struct.unpack_from("<HH", c)
            t, _ = _str(c, 4)
            if t.decode() == topic:
                name, data = schemas[sid]
                pool = descriptor_pool.DescriptorPool()
                for fd in descriptor_pb2.FileDescriptorSet.FromString(data).file:
                    pool.Add(fd)
                channels[cid] = message_factory.GetMessageClass(pool.FindMessageTypeByName(name))
        elif op == 0x05:                                  # message: channel, sequence, log time, publish time, data
            cid, _, log_t, _ = struct.unpack_from("<HIQQ", c)
            if cid in channels:
                out.append((log_t, channels[cid].FromString(c[22:])))

    for op, c in _records(b, 8):
        if op == 0x06:                                    # chunk: start, end, size, crc, compression, records
            comp, o = _str(c, 28)
            n, = struct.unpack_from("<Q", c, o)
            data = c[o + 8:o + 8 + n]
            if comp == b"zstd":
                data = subprocess.run(["zstd", "-dc"], input=data, capture_output=True, check=True).stdout
            for r in _records(data):
                visit(*r)
        else:
            visit(op, c)
    return out
