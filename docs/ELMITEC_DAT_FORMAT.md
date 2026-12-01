# Elmitec / UView DAT Format Notes

This note summarizes the layout used by `pyathina.elmitec`. It was checked
against:

- Elmitec, `FileFormats 2017.pdf`, last updated 26 May 2023
- `ConvertDATtoASCIIDlg.cpp`
- the additional file-header version 9 rule supplied with this project
- the four reference DAT files distributed with py4uview 0.0.6

## File Layout

For file-header version 7 and newer:

1. File header: 104 bytes
2. Optional recipe block: 128 bytes
3. For every image:
   - image header: 288 bytes
   - optional markup block
   - optional extended LEEM metadata block
   - image pixels: `width * height * 2` bytes

All numeric fields and pixels are little-endian.

## File Header

| Offset | Size | Field |
| ---: | ---: | --- |
| 0 | 20 | Identifier, normally `UKSOFT2001` |
| 20 | 2 | Header size, normally 104 |
| 22 | 2 | File-header version |
| 24 | 2 | Bits per pixel in file, documented as 16 |
| 26 | 2 | Camera bits per pixel for version 8+ |
| 28 | 2 | MCP diameter in unbinned camera pixels for version 8+ |
| 30 | 1 | Horizontal binning for version 8+ |
| 31 | 1 | Vertical binning for version 8+ |
| 32 | 8 | Spare |
| 40 | 2 | Image width |
| 42 | 2 | Image height |
| 44 | 2 | Number of images |
| 46 | 2 | Used recipe bytes for version 7+ |
| 48 | 56 | Spare, or embedded sequence recipe in version 6 |

For version 7+, a nonzero field at offset 46 means a fixed 128-byte recipe
block follows the file header. Version 6 stores its 56-byte sequence recipe
inside the file header. The reader also recognizes the external version-6
recipe layout assumed by the supplied converter and reports a warning.

## Image Header

Image-header versions 5 through 7 use the modern 288-byte layout:

| Offset | Size | Field |
| ---: | ---: | --- |
| 0 | 2 | Header size, normally 288 |
| 2 | 2 | Image-header version |
| 4 | 2 | Color scale low |
| 6 | 2 | Color scale high |
| 8 | 8 | Windows FILETIME |
| 16 | 2 | Mask X shift |
| 18 | 2 | Mask Y shift |
| 20 | 2 | Rotate/mask flags |
| 22 | 2 | Used markup bytes |
| 24 | 2 | Spin |
| 26 | 2 | LEEM data version, or extended block byte count |
| 28 | 240/256 | Embedded LEEM metadata |
| 268 | 1 | Applied processing, version 6+ |
| 269 | 1 | Gray-adjust zone, version 6+ |
| 270 | 2 | Background value, version 6+ |
| 272 | 1 | Desired rendering, version 6+ |
| 273 | 1 | Rotation fraction, version 7+ |
| 274 | 2 | Rendering short argument |
| 276 | 4 | Rendering float argument |
| 280 | 2 | Desired rotation |
| 282 | 2 | Rotation offset |

Version 5 uses 256 embedded LEEM bytes plus four filler bytes. Version 6+
uses 240 embedded LEEM bytes followed by the rendering and processing fields.

Image-header version 4 is also 288 bytes, but uses the obsolete layout:
timestamp at offset 8, spin at offset 24, and 256 LEEM bytes at offset 28.
It has no markup-size or extended-LEEM-size fields.

## Optional Blocks

If the image-header markup field is nonzero, its allocated size is:

```text
128 * ((used_bytes / 128) + 1)
```

using integer division.

If the LEEM data field is greater than 2, it is the byte count of an extended
LEEM block stored after markup. Otherwise metadata is read from the embedded
LEEM array.

## LEEM Metadata

The metadata stream consists of one-byte source tags and source-specific
payloads. The high tag bit means that the parameter was acquired but hidden
from the image overlay.

- Sources 0-99: zero-terminated name and unit code, followed by float32
- Source 100: two micrometer float32 values
- Sources 101-116: documented special fields
- Sources 120-127: additional pressure gauges
- `0xFF`: skip/padding marker

Unit codes `0-9` come from the PDF. Codes `A-D` for mm, um, nm, and kV come
from the newer supplied C++ converter.

Unknown variable-length sources are not guessed. The reader keeps the
remaining raw bytes and records a warning.

## Version 9

File-header version 9 uses the same header parsing rules, but the first image
pixel array begins at absolute file offset 16384 bytes. `pyathina.elmitec`
seeks to that offset after processing the first image header and optional
metadata blocks.

## Image Orientation

UView DAT pixels are vertically flipped after reading, matching py4uview and
the four official py4uview reference samples.
