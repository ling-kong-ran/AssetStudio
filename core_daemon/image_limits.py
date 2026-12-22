"""How large a picture file on this computer may be, for everything that reads one.

The app archives generated pictures at the size they were drawn (flow_media.references.GENERATED). Whatever it archives
must be accepted again as a reference, a texture or a component sheet, so writer and readers share these numbers.
Pictures that arrive inside a request keep their own, smaller limit.
"""

MAX_SIDE = 8192
MAX_PIXELS = MAX_SIDE * MAX_SIDE
# The archive holds PNG files. This is the largest one with MAX_PIXELS, of noise that does not compress.
MAX_FILE_BYTES = 4 * MAX_PIXELS + 1024 * 1024
