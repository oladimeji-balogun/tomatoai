"""
Export validation (and training) scalar history from TensorBoard .tfevents
files to a single CSV, without needing tensorboard/tensorflow installed.

Parses the raw TFRecord + protobuf wire format directly.

USAGE:
    Place this script anywhere, then run it pointing at your outputs dir, e.g.:

    python export_training_history.py /home/eigen/Desktop/tomato/tomatoai/model/outputs

    It expects the structure:
        <outputs_dir>/<backbone>/logs/train/events.out.tfevents...
        <outputs_dir>/<backbone>/logs/validation/events.out.tfevents...

    Produces: training_history_export.csv in the current directory, with
    columns: backbone, split, tag, step, value
"""
import struct
import sys
import os
import csv
import glob


def read_varint(buf, pos):
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7f) << shift
        if not (b & 0x80):
            break
        shift += 7
    return result, pos


def parse_fields(data):
    pos = 0
    n = len(data)
    fields = []
    while pos < n:
        try:
            tag, pos = read_varint(data, pos)
        except IndexError:
            break
        field_number = tag >> 3
        wire_type = tag & 0x7
        try:
            if wire_type == 0:
                val, pos = read_varint(data, pos)
            elif wire_type == 1:
                val = data[pos:pos + 8]
                pos += 8
            elif wire_type == 2:
                length, pos = read_varint(data, pos)
                val = data[pos:pos + length]
                pos += length
            elif wire_type == 5:
                val = data[pos:pos + 4]
                pos += 4
            else:
                break
        except (IndexError, struct.error):
            break
        fields.append((field_number, wire_type, val))
    return fields


def read_tfrecords(path):
    with open(path, 'rb') as f:
        data = f.read()
    pos = 0
    n = len(data)
    records = []
    while pos < n:
        if pos + 12 > n:
            break
        length = struct.unpack('<Q', data[pos:pos + 8])[0]
        pos += 12  # 8 length + 4 length-crc
        if pos + length + 4 > n:
            break
        record = data[pos:pos + length]
        pos += length + 4  # data + data-crc
        records.append(record)
    return records


def extract_scalars(path):
    """Returns list of (tag, step, value). step is 0 if the field was
    omitted (protobuf default-value omission for step=0)."""
    out = []
    for rec in read_tfrecords(path):
        fields = parse_fields(rec)
        step = 0
        summary_bytes = None
        for fn, wt, val in fields:
            if fn == 2 and wt == 0:
                step = val
            if fn == 5 and wt == 2:
                summary_bytes = val
        if summary_bytes is None:
            continue
        for fn, wt, val in parse_fields(summary_bytes):
            if fn != 1 or wt != 2:
                continue
            vfields = parse_fields(val)
            tag_name = None
            simple_value = None
            tensor_bytes = None
            for vfn, vwt, vval in vfields:
                if vfn == 1 and vwt == 2:
                    tag_name = vval.decode('utf-8', errors='replace')
                if vfn == 2 and vwt == 5:
                    simple_value = struct.unpack('<f', vval)[0]
                if vfn == 8 and vwt == 2:
                    tensor_bytes = vval
            value = simple_value
            if value is None and tensor_bytes:
                tcontent = None
                floatvals = []
                for tfn, twt, tval in parse_fields(tensor_bytes):
                    if tfn == 4 and twt == 2:
                        tcontent = tval
                    if tfn == 5:
                        if twt == 5:
                            floatvals.append(struct.unpack('<f', tval)[0])
                        elif twt == 2:
                            for i in range(0, len(tval) - 3, 4):
                                floatvals.append(struct.unpack('<f', tval[i:i + 4])[0])
                if tcontent and len(tcontent) == 4:
                    value = struct.unpack('<f', tcontent)[0]
                elif tcontent and len(tcontent) == 8:
                    value = struct.unpack('<d', tcontent)[0]
                elif floatvals:
                    value = floatvals[0]
            if tag_name is not None and value is not None:
                out.append((tag_name, step, value))
    return out


def main():
    if len(sys.argv) < 2:
        print("Usage: python export_training_history.py <path_to_outputs_dir>")
        sys.exit(1)

    outputs_dir = sys.argv[1]
    backbones = [d for d in os.listdir(outputs_dir)
                 if os.path.isdir(os.path.join(outputs_dir, d))]

    rows = []
    for backbone in sorted(backbones):
        for split in ["train", "validation"]:
            logdir = os.path.join(outputs_dir, backbone, "logs", split)
            if not os.path.isdir(logdir):
                print(f"  (skip) no dir: {logdir}")
                continue
            event_files = sorted(glob.glob(os.path.join(logdir, "events.out.tfevents*")))
            if not event_files:
                print(f"  (skip) no event files in: {logdir}")
                continue
            for ef in event_files:
                scalars = extract_scalars(ef)
                print(f"  {backbone}/{split}: {os.path.basename(ef)} -> {len(scalars)} scalar records")
                for tag, step, value in scalars:
                    rows.append([backbone, split, tag, step, value])

    out_csv = "training_history_export.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["backbone", "split", "tag", "step", "value"])
        w.writerows(rows)

    print(f"\nDone -> {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()